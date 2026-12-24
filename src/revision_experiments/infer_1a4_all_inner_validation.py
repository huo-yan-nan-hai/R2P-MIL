#!/usr/bin/env python3
"""Forward source inner-validation patients only, using official frozen models."""
import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REV = ROOT / "results/jbhi_major_revision_20261214"
BASE = ROOT / "results/jbhi_resubmission"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
sys.path[:0] = [str(REV / "scripts"), str(PROJECT / "scripts"),
                str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT),
                str(PROJECT / "external_baselines/TANGLE_official_266a756")]
import train_foldlocal_jbhi_models as trainer
import run_no_region_final_protocol as flat
import run_1b1_paip_zero_shot as paip
from gpu4_resource_gate import assert_gpu4_admission

OUT = REV / "wave1_local_stats/1A_4_all_inner_validation_20261216_attempt1"
FOLD_SHA = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
METHODS = {"R2P-MIL": ("r2p_foldlocal", "full"),
           "w/o Pathway": ("ablations/no_pathway", "no_pathway"),
           "w/o Global": ("ablations/no_global", "no_global"),
           "w/o Region": ("ablations/no_region", "no_region"),
           "Shuffled RNA": ("ablations/shuffled_rna", "full"),
           "TANGLE": ("tangle_official_foldlocal", "tangle"),
           "ABMIL": ("abmil", "abmil"), "WSI-only": ("wsi_only_matched", "wsi")}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
    gate = assert_gpu4_admission("GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a", 500, 1)
    assert gate["utilization_percent_before_run"] == 0
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    fold_file = STEP / "paired_5fold.csv"
    assert sha(fold_file) == FOLD_SHA
    folds = pd.read_csv(fold_file).set_index("case_id").fold.to_dict()
    manifest = pd.read_csv(STEP / "paired_wsi_rna_case_manifest.csv")
    assert set(manifest.case_id) == set(folds)
    features = trainer.PatientFeatures(manifest)
    features.region_cache = trainer.regional.RegionFeatureCache(manifest, "uni2h", 0, 20260715,
                                                                 resample_each_epoch=False)
    OUT.mkdir(parents=True)
    hashes, rows = {str(fold_file): FOLD_SHA}, []
    for fold in range(5):
        for name, (relative, kind) in METHODS.items():
            paths = paip.model_paths(relative, fold)
            uses_pre = kind not in ("abmil", "wsi")
            protocol, task, pre, assets = paip.load_task_and_pretrain(paths, fold, uses_pre)
            assert protocol["outer_fold_sha256"] == FOLD_SHA
            hashes.update(assets)
            val = set(map(str, task["validation_cases"]))
            train = set(map(str, task["train_cases"]))
            test = {case for case, f in folds.items() if f == fold}
            assert val and not (val & train or val & test or train & test)
            if kind == "tangle":
                model = trainer.OfficialTaskModel(task["config"], pre["state_dict"])
            elif kind == "abmil":
                model = trainer.baselines.make_model(
                    SimpleNamespace(hidden_dim=512, embed_dim=256, dropout=0.25), "abmil", 1536, device)
            else:
                original = trainer.regional.build
                try:
                    if kind == "no_region":
                        trainer.regional.build = flat.build_no_region
                    if kind == "wsi":
                        template = BASE / "r2p_foldlocal/pretraining" / f"fold{fold}.pt"
                        hashes[str(template)] = sha(template)
                        pre = torch.load(template,
                                         map_location="cpu", weights_only=False)
                    variant = kind if kind in ("no_global", "no_pathway") else "full"
                    model = trainer.R2PTaskModel(SimpleNamespace(r2p_variant=variant, seed=20260715),
                                                 pre, device)
                finally:
                    trainer.regional.build = original
            model.load_state_dict(task["state_dict"], strict=True)
            model.to(device).eval()
            original_prepare = trainer.regional.prepare_case_region
            if kind == "no_region":
                trainer.regional.prepare_case_region = flat.prepare_case_flat
            with torch.inference_mode():
                for case in sorted(val):
                    logit = float(trainer.forward_patient(model, features, case, device).detach().cpu())
                    assert np.isfinite(logit)
                    rows.append(dict(method=name, source_fold=fold, case_id=case,
                                     patient_outer_fold=folds[case], raw_logit=logit,
                                     raw_probability=float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)))))
            trainer.regional.prepare_case_region = original_prepare
            del model, task, pre
            print(name, fold, len(val), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "inner_validation_logits.csv", index=False)
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["method", "source_fold", "case_id"]).any()
    assert (frame.source_fold != frame.patient_outer_fold).all()
    (OUT / "protocol.json").write_text(json.dumps(dict(status="PASS", input_sha256=hashes,
        n_rows=len(frame), gpu=gate, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        output_sha256=sha(OUT / "inner_validation_logits.csv"),
        rule="Only stored source inner-validation rosters; no outer-test labels or target data."), indent=2) + "\n")


if __name__ == "__main__":
    main()
