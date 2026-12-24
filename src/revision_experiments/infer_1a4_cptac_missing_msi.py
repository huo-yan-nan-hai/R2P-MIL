#!/usr/bin/env python3
"""Frozen CPTAC MSI inference for the two ablations absent from the comparator file."""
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

from infer_1a4_all_inner_validation import ROOT, REV, BASE, PROJECT, sha
import train_foldlocal_jbhi_models as trainer
import run_1b1_paip_zero_shot as paip
import run_w3_1_external_inference as external
from gpu4_resource_gate import assert_gpu4_admission

OUT = REV / "wave1_zero_shot/1A_4_cptac_missing_msi_20261216_attempt1"
METHODS = {"w/o Pathway": ("ablations/no_pathway", "no_pathway"),
           "Shuffled RNA": ("ablations/shuffled_rna", "full")}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
    gate = assert_gpu4_admission("GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a", 500, 1)
    assert gate["utilization_percent_before_run"] == 0
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    cases, cache, manifest, feature_hashes, _ = external.build_external_cache("CPTAC-COAD", 20260715)
    thresholds, sources, rows = {}, {}, []
    for method, (relative, variant) in METHODS.items():
        thresholds[method], _ = paip.source_threshold(relative)
        for fold in range(5):
            paths = paip.model_paths(relative, fold)
            protocol, task, pre, assets = paip.load_task_and_pretrain(paths, fold, True)
            sources.update(assets)
            model = trainer.R2PTaskModel(SimpleNamespace(r2p_variant=variant, seed=20260715), pre, device)
            model.load_state_dict(task["state_dict"], strict=True)
            model.to(device).eval()
            with torch.inference_mode():
                for case in cases:
                    x, ids, n, centers, slides, local, _, _ = trainer.regional.prepare_case_region(
                        cache, case, 3584.0, device, resample=False)
                    result = model.trunk(x, ids, n, centers, slides, local, want_heatmap=False)
                    logit = float(model.head(result["embedding"]).reshape(()).cpu())
                    rows.append(dict(method=method, fold=fold, case_id=case,
                                     probability=float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64))),
                                     source_threshold=thresholds[method]))
            del model, task, pre
            print(method, fold, len(cases), flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == 2 * 5 * 106 and not frame.duplicated(["method", "fold", "case_id"]).any()
    averaged = frame.groupby(["method", "case_id"], as_index=False).agg(
        probability=("probability", "mean"), source_threshold=("source_threshold", "first"),
        n_folds=("fold", "nunique"))
    assert averaged.n_folds.eq(5).all()
    OUT.mkdir(parents=True)
    frame.to_csv(OUT / "fold_predictions.csv", index=False)
    averaged.to_csv(OUT / "predictions.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps(dict(status="PASS", target_labels_read=False,
        target_fitting=False, gpu=gate, source_sha256=sources, feature_sha256=feature_hashes,
        output_sha256={p.name: sha(p) for p in OUT.glob("*.csv")}), indent=2) + "\n")


if __name__ == "__main__":
    main()
