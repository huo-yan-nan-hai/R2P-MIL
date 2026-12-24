#!/usr/bin/env python3
"""Fold-local Hallmark ridge probes for frozen WSI representations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
RESULTS = ROOT / "results/jbhi_resubmission"
OFFICIAL_TANGLE = PROJECT / "external_baselines/TANGLE_official_266a756"
os.environ["TCGA_CRC_STEP2_DIR"] = str(STEP2)
os.environ["TCGA_CRC_EXPECTED_HALLMARK_N"] = "20"
for item in (ROOT, PROJECT / "scripts", OFFICIAL_TANGLE):
    sys.path.insert(0, str(item))

import train_molecular_guided_repr as molecular
import train_region_molecular_guided as regional
try:
    from core.models.mmssl import MMSSL
except ImportError:
    MMSSL = None

R2P_ROOT = RESULTS / "r2p_foldlocal"
WSI_ROOT = RESULTS / "wsi_only_matched"
TANGLE_ROOT = RESULTS / "tangle_official_foldlocal"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
RIDGE_ALPHAS = np.logspace(-5, 5, 21)


def load_torch(path: Path):
    # Some checkpoints were serialized with NumPy 2.x but this environment has NumPy 1.x.
    if hasattr(np, "core"):
        sys.modules.setdefault("numpy._core", np.core)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    return torch.load(path, map_location="cpu")


def extract_region_outputs(checkpoint: dict, cases: list[str], manifest: pd.DataFrame,
                           device: torch.device, use_task_trunk: bool = False):
    config = checkpoint["config"]
    args = SimpleNamespace(**config)
    model, _, _ = regional.build(args, 1536, 20, 1024, device)
    state = checkpoint["state_dict"]
    if use_task_trunk:
        state = {key[len("trunk."):]: value for key, value in state.items()
                 if key.startswith("trunk.")}
    model.load_state_dict(state, strict=True)
    model.eval()
    cache = regional.RegionFeatureCache(
        manifest.reset_index(), "uni2h", max_patches=0, seed=20260715,
        resample_each_epoch=False,
    )
    output = {}
    with torch.no_grad():
        for i, case in enumerate(cases, start=1):
            x, region_id, count, centers, slide_id, local, _, _ = regional.prepare_case_region(
                cache, case, float(config["grid_size"]), device, resample=False
            )
            result = model(x, region_id, count, centers, slide_id, local)
            output[case] = {
                "embedding": result["embedding"].detach().cpu().numpy().astype(np.float32),
                "pathway": result["pathway"].detach().cpu().numpy().astype(np.float32),
            }
            cache._cache.pop(case, None)
            cache._region_cache.pop((case, float(config["grid_size"])), None)
            if i % 25 == 0:
                print(f"regional representations: {i}/{len(cases)}", flush=True)
    return output


def patient_patch_sample(manifest: pd.DataFrame, case: str, n_tokens: int, seed: int):
    paths = [p for p in str(manifest.loc[case, "uni2h_feature_h5s"]).split(";") if p]
    lengths = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            lengths.append(int(handle["features"].shape[0]))
    total = sum(lengths)
    if total <= 0:
        raise ValueError(f"No patches for {case}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(total, size=n_tokens, replace=total < n_tokens)
    pieces = []
    offset = 0
    for path, length in zip(paths, lengths):
        local = chosen[(chosen >= offset) & (chosen < offset + length)] - offset
        offset += length
        if not len(local):
            continue
        unique, inverse = np.unique(local, return_inverse=True)
        with h5py.File(path, "r") as handle:
            values = np.asarray(handle["features"][unique], dtype=np.float32)
        pieces.append(values[inverse])
    return np.concatenate(pieces, axis=0)


def stable_seed(case: str) -> int:
    return int(hashlib.sha256(case.encode("utf-8")).hexdigest()[:8], 16)


def extract_tangle_outputs(checkpoint: dict, cases: list[str], manifest: pd.DataFrame,
                           device: torch.device):
    config = checkpoint["config"]
    model = MMSSL(config, n_tokens_rna=1024).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    output = {}
    with torch.no_grad():
        for i, case in enumerate(cases, start=1):
            seed = 20261009 + stable_seed(case)
            tokens = torch.from_numpy(
                patient_patch_sample(manifest, case, int(config["n_tokens"]), seed)
            ).unsqueeze(0).to(device)
            embedding = model.get_features(tokens).reshape(-1)
            output[case] = {"embedding": embedding.detach().cpu().numpy().astype(np.float32)}
            if i % 25 == 0:
                print(f"TANGLE representations: {i}/{len(cases)}", flush=True)
    return output


def fold_ridge_metrics(features: dict[str, np.ndarray], targets: pd.DataFrame,
                       train_cases: list[str], test_cases: list[str], fold: int,
                       method: str, output_dir: Path):
    x_train = np.stack([features[case] for case in train_cases])
    x_test = np.stack([features[case] for case in test_cases])
    y_train_raw = targets.loc[train_cases].to_numpy(dtype=np.float64)
    y_test = targets.loc[test_cases].to_numpy(dtype=np.float64)
    center = y_train_raw.mean(axis=0)
    scale = y_train_raw.std(axis=0)
    scale[scale < 1e-8] = 1.0
    y_train = (y_train_raw - center) / scale
    inner = KFold(n_splits=3, shuffle=True, random_state=20261009 + fold)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": RIDGE_ALPHAS}, cv=inner, scoring="neg_mean_squared_error",
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    prediction = search.predict(x_test) * scale + center
    metric_rows, prediction_rows = [], []
    for j, pathway in enumerate(targets.columns):
        r = float(pearsonr(y_test[:, j], prediction[:, j])[0])
        metric_rows.append({"fold": fold, "method": method, "pathway": pathway,
                            "pearson": r, "alpha": float(search.best_params_["ridge__alpha"]),
                            "n_test": len(test_cases)})
        prediction_rows.extend({"fold": fold, "method": method, "case_id": case,
                                "pathway": pathway, "y_true": float(y_test[i, j]),
                                "prediction": float(prediction[i, j])}
                               for i, case in enumerate(test_cases))
    pd.DataFrame(prediction_rows).to_csv(output_dir / f"{method}_fold{fold}_predictions.csv", index=False)
    return metric_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    step2 = Path(os.environ["TCGA_CRC_STEP2_DIR"])
    fold_path = step2 / "paired_5fold.csv"
    if hashlib.sha256(fold_path.read_bytes()).hexdigest() != FOLD_SHA256:
        raise ValueError("The patient fold file does not match the locked JBHI fold hash")
    folds = pd.read_csv(fold_path)
    all_cases = folds["case_id"].astype(str).tolist()
    if len(all_cases) != 344 or len(set(all_cases)) != 344:
        raise ValueError(f"Expected 344 unique paired cases, got {len(all_cases)}")
    targets = molecular.load_pathway_targets(all_cases)
    manifest = pd.read_csv(step2 / "paired_wsi_rna_case_manifest.csv").set_index("case_id")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    metric_rows = []
    native_rows = []
    for fold in args.folds:
        train_cases = folds.loc[folds.fold != fold, "case_id"].astype(str).tolist()
        test_cases = folds.loc[folds.fold == fold, "case_id"].astype(str).tolist()
        r2p_ckpt = load_torch(R2P_ROOT / "pretraining" / f"fold{fold}.pt")
        if int(r2p_ckpt["fold"]) != fold or set(r2p_ckpt["train_cases"]) & set(test_cases):
            raise ValueError(f"R2P checkpoint fold {fold} does not match the locked test fold")
        r2p = extract_region_outputs(r2p_ckpt, all_cases, manifest, device)
        r2p_features = {case: r2p[case]["embedding"] for case in all_cases}
        metric_rows.extend(fold_ridge_metrics(r2p_features, targets, train_cases, test_cases,
                                              fold, "R2P-global-ridge", out))
        y = targets.loc[test_cases].to_numpy(dtype=np.float64)
        p = np.stack([r2p[case]["pathway"] for case in test_cases]).astype(np.float64)
        for j, pathway in enumerate(targets.columns):
            native_rows.append({"fold": fold, "method": "R2P-native-region-readout",
                                "pathway": pathway,
                                "pearson": float(pearsonr(y[:, j], p[:, j])[0]),
                                "n_test": len(test_cases)})
        del r2p, r2p_features
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        wsi_ckpt = load_torch(WSI_ROOT / "fold_checkpoints" / f"msi_mantis_fold{fold}.pt")
        if int(wsi_ckpt["fold"]) != fold or not set(wsi_ckpt["test_cases"]).issubset(test_cases):
            raise ValueError(f"WSI-only checkpoint fold {fold} does not match the locked test fold")
        wsi = extract_region_outputs(wsi_ckpt, all_cases, manifest, device, use_task_trunk=True)
        wsi_features = {case: wsi[case]["embedding"] for case in all_cases}
        metric_rows.extend(fold_ridge_metrics(wsi_features, targets, train_cases, test_cases,
                                              fold, "WSI-only-MSI-trunk-ridge", out))
        del wsi, wsi_features, wsi_ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tangle_ckpt = load_torch(TANGLE_ROOT / "pretraining" / f"fold{fold}.pt")
        if int(tangle_ckpt["fold"]) != fold or set(tangle_ckpt["train_cases"]) & set(test_cases):
            raise ValueError(f"TANGLE checkpoint fold {fold} violates the locked test fold")
        tangle = extract_tangle_outputs(tangle_ckpt, all_cases, manifest, device)
        tangle_features = {case: tangle[case]["embedding"] for case in all_cases}
        metric_rows.extend(fold_ridge_metrics(tangle_features, targets, train_cases, test_cases,
                                              fold, "TANGLE-global-ridge", out))
        del tangle, tangle_features, tangle_ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"fold {fold} complete: train={len(train_cases)} test={len(test_cases)}", flush=True)

    metric_frame = pd.DataFrame(metric_rows + native_rows)
    metric_frame.to_csv(out / "hallmark_probe_fold_metrics.csv", index=False)
    summary = (metric_frame.groupby("method")["pearson"].agg(["count", "mean", "std"])
               .reset_index().rename(columns={"mean": "fold_mean", "std": "fold_sd"}))
    summary.to_csv(out / "hallmark_probe_summary.csv", index=False)
    (out / "protocol.json").write_text(json.dumps({
        "purpose": "Exploratory matched-fold Hallmark recovery controls",
        "fold_sha256": FOLD_SHA256,
        "sampling_unit": "patient",
        "outer_folds": args.folds,
        "hallmark_targets": "20 fold-local TCGA paired bulk-RNA targets; ridge target scaling fit on outer-train only",
        "ridge_selection": "3-fold shuffled inner CV on outer-train; StandardScaler and Ridge fit within each inner split",
        "R2P_native": "native pathway-conditioned region readout from fold-specific pretraining checkpoint",
        "R2P_global_probe": "ridge on the same fold-specific R2P global slide embedding",
        "WSI_only_probe": "ridge on frozen global embedding from fold-specific WSI-only MSI-finetuned trunk; task-specific representation is explicit",
        "TANGLE_probe": "ridge on frozen global embedding from fold-specific official-code TANGLE pretraining checkpoint",
        "comparison_caveat": "Native regional R2P readout and global ridge probes differ in readout level and capacity; interpret as complementary controls, not a strictly matched head ablation.",
        "checkpoint_roots": {"R2P": str(R2P_ROOT), "WSI-only": str(WSI_ROOT), "TANGLE": str(TANGLE_ROOT)},
        "seed": 20261009,
    }, indent=2))
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
