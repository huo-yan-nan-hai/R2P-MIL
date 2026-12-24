#!/usr/bin/env python3
"""Matched frozen-model inference benchmark and epoch-time accounting."""
import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REV = ROOT / "results/jbhi_major_revision_20261214"
BASE = ROOT / "results/jbhi_resubmission"
SCRIPTS = REV / "scripts"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
sys.path[:0] = [str(SCRIPTS), str(PROJECT / "scripts"),
                str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT),
                str(PROJECT / "external_baselines/TANGLE_official_266a756")]
import run_1b1_paip_zero_shot as paip
import train_foldlocal_jbhi_models as trainer
from run_w3_4_full_label import TransMILTaskModel
from gpu4_resource_gate import assert_gpu4_admission

UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
OUT = REV / "wave4/compute_benchmark_20261216_attempt1"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def training_costs():
    rows, hashes = [], {}
    for name, (relative, kind) in paip.GROUPS.items():
        root = BASE / relative
        pre = sorted((root / "pretraining").glob("fold*_history.csv"))
        fine = [root / "fold_outputs" / f"{task}_fold{fold}_history.csv"
                for fold in range(5) for task in ("msi_mantis", "tmb_continuous")]
        # Some original pretraining runs did not retain epoch histories.
        assert len(pre) in (0, 5), (name, pre)
        for paths in (pre, fine):
            for path in paths:
                hashes[str(path)] = sha(path)
        def elapsed(paths):
            return sum(float(pd.read_csv(p).elapsed_seconds.sum()) for p in paths) / 3600
        pre_hours = elapsed(pre) if pre else (0.0 if kind in {"abmil", "wsi"} else None)
        rows.append(dict(method=name, pretrain_epoch_hours=pre_hours,
                         finetune_epoch_hours=elapsed(fine), scope="seed 20260715, 5 folds, MSI + TMB",
                         peak_gpu_allocated_gib=None))
    return rows, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--out-root", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_root
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    if not args.cpu_only:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
            raise RuntimeError("GPU benchmark requires CUDA_VISIBLE_DEVICES=4")
        gate = assert_gpu4_admission(UUID, max_used_mib=500, max_project_python=1)
        if gate["utilization_percent_before_run"] != 0:
            raise RuntimeError("Wait for GPU 4 to become idle for a fair benchmark")
        torch.cuda.set_device(0)
    device = torch.device("cpu" if args.cpu_only else "cuda:0")
    template = torch.load(BASE / "r2p_foldlocal/pretraining/fold0.pt",
                          map_location="cpu", weights_only=False)
    models, source = paip.load_fold_models(0, trainer, device, template)
    models["TransMIL"] = (TransMILTaskModel().to(device).eval(), "transmil")
    ckpt = REV / "wave3/W3_5/transmil_tcga_20261215_attempt2/fold_checkpoints/msi_mantis_fold0.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    models["TransMIL"][0].load_state_dict(payload["state_dict"], strict=True)
    costs, hashes = training_costs()
    hashes[str(ckpt)] = sha(ckpt)
    params = {name: sum(p.numel() for p in model.parameters())
              for name, (model, _) in models.items()}
    times = []
    if not args.cpu_only:
        paths = {p.name.removesuffix("_20x.h5"): p for p in sorted(paip.FEATURE_DIR.glob("*_20x.h5"))}
        assert len(paths) == 47
        cache = paip.PAIPFeatureCache(paths, trainer.regional)
        # Keep only one case on the GPU at a time.
        prepared = []
        for case in sorted(paths):
            x, ids, n, centers, slides, local, _, _ = trainer.regional.prepare_case_region(
                cache, case, paip.GRID_SIZE, torch.device("cpu"), resample=False)
            prepared.append((case, x, ids, n, centers, slides, local))
            cache.drop(case)
        with torch.inference_mode():
            for idx, item in enumerate(prepared):
                case, *values = item
                values = [v.to(device) if isinstance(v, torch.Tensor) else v for v in values]
                x, ids, n, centers, slides, local = values
                for name, (model, kind) in models.items():
                    def forward():
                        if kind in {"tangle", "abmil"}:
                            return model(x)
                        if kind == "transmil":
                            return model.forward_bag(x)
                        out = model.trunk(x, ids, n, centers, slides, local, want_heatmap=False)
                        return model.head(out["embedding"])
                    if idx == 0:
                        for _ in range(3):
                            forward()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    forward()
                    torch.cuda.synchronize()
                    times.append(dict(method=name, case_id=case,
                                      seconds=time.perf_counter() - start))
    out.mkdir(parents=True)
    for row in costs:
        row["inference_parameters_fold0"] = params[row["method"]]
        runs = sorted((REV / "wave4/W4_1").glob("seed_*"))
        aliases = {"R2P-MIL": "r2p_mil", "w/o Pathway": "w_o_pathway", "TANGLE": "tangle",
                   "ABMIL": "abmil", "WSI-only": "wsi_only"}
        alias = aliases.get(row["method"])
        matches = [p / "compute_costs.csv" for p in runs if alias and
                   p.name.startswith("seed_20260717_" + alias + "_attempt") and (p / "compute_costs.csv").exists()]
        if len(matches) == 1:
            frame = pd.read_csv(matches[0])
            assert len(frame) == 5 and frame.fold_status.eq("completed").all()
            row["peak_gpu_allocated_gib"] = frame.peak_gpu_allocated_bytes.max() / 2**30
            row["peak_scope"] = "seed 20260717, 5 folds, combined training"
            row["combined_training_slot_hours"] = frame.elapsed_seconds.sum() / 3600
            hashes[str(matches[0])] = sha(matches[0])
    pd.DataFrame(costs).to_csv(out / "training_costs.csv", index=False)
    if times:
        frame = pd.DataFrame(times)
        frame.to_csv(out / "inference_per_case.csv", index=False)
        frame.groupby("method").seconds.agg(["count", "mean", "median", "std"]).to_csv(out / "inference_summary.csv")
    (out / "protocol.json").write_text(json.dumps({
        "status": "PASS", "cpu_only": args.cpu_only, "fold": 0,
        "inference_scope": "47 PAIP single-slide cases, 3 warmups per method, synchronized forward only; excludes encoder, IO, region prep and H2D",
        "training_scope": "Epoch wall-time sums for seed 20260715, 5 folds; missing pretraining histories are null. Combined slot hours are seed 20260717 wall times including overhead and concurrency, not exclusive device time.",
        "peak_scope": "seed 20260717 PyTorch allocated peak, not device-wide memory",
        "parameters": params, "source_models": source, "input_sha256": hashes,
        "benchmark_script_sha256": sha(Path(__file__))
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
