#!/usr/bin/env python3
"""Image-only routing export from a verified public-encoder pretraining checkpoint."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import h5py
import numpy as np
import openslide
import pandas as pd
import torch

import train_foldlocal_jbhi_models as core
import finalize_foldlocal_jbhi_evidence as evidence

ROOT = core.ROOT
OUT = ROOT / 'results/jbhi_resubmission/public_wsi_routing'
RAW = Path('/home/datasets/public_datasets/CRC_public_dataset/multimodal/CPTAC_COAD_WSI_RNA/WSI_SVS')
SLIDES = {'01CO001': '01CO001-760f15d2-444c-4deb-b133-62f3ca.svs',
          '05CO003': '05CO003-7cc7f69f-99f5-4b23-a9e0-ba0dc8.svs'}
PATHWAYS = ['HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION', 'HALLMARK_INTERFERON_GAMMA_RESPONSE', 'HALLMARK_HYPOXIA']
EXPECTED_CHECKPOINT = '5ecf455fb36439615420073c9ffc76edb669f289f96fd486766113a274ddb1f8'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    path = ROOT / 'results/jbhi_resubmission/r2p_foldlocal/pretraining/fold0.pt'
    if core.sha256(path) != EXPECTED_CHECKPOINT:
        raise ValueError('Unexpected selected pretraining checkpoint')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    manifest = evidence.cptac.build_case_manifest(pd.read_csv(evidence.LABELS / 'cptac_coad_wsi_task_manifest.csv'))
    labels = pd.read_csv(evidence.LABELS / 'cptac_coad_patient_labels.csv').set_index('patient_id')
    cache = core.regional.RegionFeatureCache(manifest, 'uni2h', 0, 20260715, resample_each_epoch=False)
    pathway_names = payload['rna_preprocessing_manifest']['pathway_names']
    selected = [pathway_names.index(name) for name in PATHWAYS]
    for case, name in SLIDES.items():
        raw = RAW / case / name
        if not raw.is_file():
            raise FileNotFoundError(raw)
        matches = [index for index, feature in enumerate(cache.paths[case]) if Path(name).stem in Path(feature).stem]
        if len(matches) != 1:
            raise ValueError(f'WSI/feature identity not unique: {case}/{name}: {cache.paths[case]}')
        with h5py.File(cache.paths[case][matches[0]], 'r') as handle:
            print(json.dumps({'patient': case, 'feature': cache.paths[case][matches[0]],
                              'shape': list(handle['features'].shape), 'coordinate_attributes':
                              {key: str(value) for key, value in handle['coords'].attrs.items()}}, indent=2), flush=True)
        with openslide.OpenSlide(str(raw)) as slide:
            print(f'{case}: WSI {slide.dimensions}, MPP={slide.properties.get(openslide.PROPERTY_NAME_MPP_X)}', flush=True)
    if args.preflight:
        print('PUBLIC ROUTING PREFLIGHT PASSED', flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = core.r2p_config(argparse.Namespace(seed=20260715, r2p_variant='full'))
    model, _, _ = core.regional.build(cfg, 1536, 20, 1024, torch.device('cpu'))
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval()
    records = []
    for case, name in SLIDES.items():
        print(f'EXPORT BEGIN {case}', flush=True)
        x, ids, count, centers, region_slide, local, coords, _ = core.regional.prepare_case_region(
            cache, case, 3584.0, torch.device('cpu'), resample=False)
        with torch.inference_mode():
            result = model(x, ids, count, centers, region_slide, local, want_heatmap=True)
        per_patch_slide = region_slide[ids].numpy()
        selected_slide = next(index for index, feature in enumerate(cache.paths[case]) if Path(name).stem in Path(feature).stem)
        take = per_patch_slide == selected_slide
        raw_weights = result['patch_pathway'].numpy()
        if not np.allclose(raw_weights.sum(axis=0), 1, atol=2e-5):
            raise ValueError('Pathway attention is not normalized over the full patient bag')
        scores = np.log((raw_weights[:, selected] + 1e-8) / (raw_weights.mean(axis=1, keepdims=True) + 1e-8))
        raw = RAW / case / name
        with openslide.OpenSlide(str(raw)) as slide:
            dimensions = slide.dimensions
            mpp = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
            thumbnail = slide.get_thumbnail((2200, 2200)).convert('RGB')
            thumbnail.save(OUT / f'{case}_he.png')
        np.savez_compressed(OUT / f'{case}_routing.npz', coords=coords[take], log_ratio=scores[take],
                            raw_weights=raw_weights[take], pathway_names=np.asarray(PATHWAYS),
                            pathway_readout=result['pathway'].numpy(), slide_dimensions=np.asarray(dimensions),
                            thumbnail_dimensions=np.asarray(thumbnail.size), mpp=np.asarray(float(mpp) if mpp else np.nan),
                            nominal_patch_size_level0=np.asarray(448.0))
        feature = Path(cache.paths[case][selected_slide])
        records.append({'patient': case, 'slide': name, 'raw_wsi': str(raw), 'raw_wsi_size': raw.stat().st_size,
                        'feature_h5': str(feature), 'feature_sha256': core.sha256(feature),
                        'selected_slide_index': selected_slide, 'n_patient_patches': int(len(coords)),
                        'n_displayed_patches': int(take.sum()), 'slide_dimensions': dimensions,
                        'mpp': float(mpp) if mpp else None,
                        'msi_label': float(labels.loc[case, 'msi_status_label']),
                        'npz_sha256': core.sha256(OUT / f'{case}_routing.npz'),
                        'thumbnail_sha256': core.sha256(OUT / f'{case}_he.png')})
        cache._cache.clear()
        cache._region_cache.clear()
        print(f'EXPORT COMPLETE {case}: {int(take.sum())} displayed patch weights', flush=True)
    core.write_json({'status': 'completed', 'model': 'R2P-MIL with frozen public UNI2-h',
                     'checkpoint': str(path), 'checkpoint_sha256': EXPECTED_CHECKPOINT, 'source_fold': 0,
                     'checkpoint_stage': 'molecular pretraining before downstream fine-tuning',
                     'pathway_selection': 'same prespecified EMT, interferon-gamma response and hypoxia in both illustrative cases',
                     'pathways': PATHWAYS, 'target_rna_used': False, 'records': records,
                     'routing_score': 'log(pathway patch weight / patchwise mean over 20 pathways)'}, OUT / 'protocol.json')
    print('PUBLIC ROUTING EXPORT COMPLETE', flush=True)


if __name__ == '__main__':
    main()
