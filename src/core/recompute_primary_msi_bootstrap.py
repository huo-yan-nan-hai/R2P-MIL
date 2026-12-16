#!/usr/bin/env python3
"""Recompute paired MSI intervals for the reduced three-comparator family."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence/foldlocal_verified/verified_comparisons"
OUT = ROOT / "evidence/primary_endpoint_20261009"
METHOD_FILES = {
    "R2P-MIL": "binary_predictions_r2p_mil.csv",
    "WSI-only": "binary_predictions_wsi_only.csv",
    "ABMIL": "binary_predictions_abmil.csv",
    "TANGLE": "binary_predictions_tangle.csv",
}
COMPARATORS = ["WSI-only", "ABMIL", "TANGLE"]
N_BOOT = 10000
SEED = 20261009


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    frames = {}
    for method, filename in METHOD_FILES.items():
        frame = pd.read_csv(SOURCE / filename)
        frame = frame.loc[frame.task == "msi_mantis", ["fold", "case_id", "y_true", "score"]]
        frames[method] = frame.sort_values(["fold", "case_id"]).reset_index(drop=True)
    ref = frames["R2P-MIL"]
    for method, frame in frames.items():
        if not ref[["fold", "case_id", "y_true"]].equals(frame[["fold", "case_id", "y_true"]]):
            raise ValueError(f"Patient, fold, or label mismatch for {method}")

    y = ref.y_true.to_numpy(dtype=int)
    fold = ref.fold.to_numpy(dtype=int)
    scores = {method: frame.score.to_numpy(dtype=float) for method, frame in frames.items()}
    strata = [np.flatnonzero((fold == f) & (y == label)) for f in range(5) for label in (0, 1)]
    if any(not len(group) for group in strata):
        raise ValueError("A fold/label stratum is empty")

    rng = np.random.default_rng(SEED)
    draws = {method: np.empty(N_BOOT, dtype=float) for method in COMPARATORS}
    for b in range(N_BOOT):
        sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        fold_deltas = {method: [] for method in COMPARATORS}
        for f in range(5):
            idx = sample[fold[sample] == f]
            auc_r2p = roc_auc_score(y[idx], scores["R2P-MIL"][idx])
            for method in COMPARATORS:
                fold_deltas[method].append(auc_r2p - roc_auc_score(y[idx], scores[method][idx]))
        for method in COMPARATORS:
            draws[method][b] = np.mean(fold_deltas[method])

    rows = []
    alpha = 0.05 / len(COMPARATORS)
    for method in COMPARATORS:
        delta = np.mean([
            roc_auc_score(y[fold == f], scores["R2P-MIL"][fold == f])
            - roc_auc_score(y[fold == f], scores[method][fold == f])
            for f in range(5)
        ])
        rows.append({
            "task": "msi_mantis",
            "comparator": method,
            "n_patients": len(ref),
            "mean_fold_auc_difference": float(delta),
            "paired_ci95_low": float(np.quantile(draws[method], 0.025)),
            "paired_ci95_high": float(np.quantile(draws[method], 0.975)),
            "familywise_ci95_low": float(np.quantile(draws[method], alpha / 2)),
            "familywise_ci95_high": float(np.quantile(draws[method], 1 - alpha / 2)),
            "familywise_comparisons": len(COMPARATORS),
            "bootstrap_replicates": N_BOOT,
            "seed": SEED,
            "sampling": "paired patient resampling within fixed outer fold and MSI label",
        })
    pd.DataFrame(rows).to_csv(OUT / "msi_paired_bootstrap_3comparators.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
