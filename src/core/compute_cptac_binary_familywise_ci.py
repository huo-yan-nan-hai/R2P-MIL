"""Compute familywise paired-bootstrap intervals for frozen CPTAC classifiers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "cptac_binary_comparator_eval_20261013"
PREDICTIONS = EVIDENCE / "predictions_patient_average.csv"
OUT = EVIDENCE / "paired_familywise_ci_20261014"
METHODS = ["R2P-MIL", "TANGLE", "ABMIL", "WSI-only"]
COMPARATORS = METHODS[1:]
N_BOOTSTRAP = 50_000
SEED = 20261014
BATCH_SIZE = 256
FAMILY_SIZE = 21


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def auc_from_samples(scores: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    difference = scores[positive][:, :, None] - scores[negative][:, None, :]
    wins = (difference > 0).astype(np.float32) + 0.5 * (difference == 0)
    return wins.mean(axis=(1, 2))


def main() -> None:
    frame = pd.read_csv(PREDICTIONS)
    expected_methods = set(METHODS)
    rows: list[dict[str, object]] = []
    endpoint_names = list(frame["endpoint"].drop_duplicates())
    if len(endpoint_names) != 7:
        raise ValueError(f"Expected 7 binary endpoints, found {len(endpoint_names)}")

    for endpoint_index, endpoint in enumerate(endpoint_names):
        subset = frame.loc[frame["endpoint"] == endpoint]
        labels = subset[["patient_id", "y_true"]].drop_duplicates().set_index("patient_id")
        scores = subset.pivot(index="patient_id", columns="method", values="probability")
        if set(scores.columns) != expected_methods or scores.isna().any().any():
            raise ValueError(f"Incomplete method predictions for {endpoint}")
        if labels.index.has_duplicates or set(labels.index) != set(scores.index):
            raise ValueError(f"Patient crosswalk mismatch for {endpoint}")
        labels = labels.loc[scores.index, "y_true"].to_numpy(dtype=int)
        score_matrix = scores[METHODS].to_numpy(dtype=float)
        if not np.isfinite(score_matrix).all() or set(np.unique(labels)) != {0, 1}:
            raise ValueError(f"Invalid values/classes for {endpoint}")

        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
        observed_auc = np.asarray([
            auc_from_samples(score_matrix[:, method_index], positive[None, :], negative[None, :])[0]
            for method_index in range(len(METHODS))
        ])
        deltas = np.empty((N_BOOTSTRAP, len(COMPARATORS)), dtype=float)
        rng = np.random.default_rng(SEED + endpoint_index)

        for start in range(0, N_BOOTSTRAP, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, N_BOOTSTRAP)
            batch_size = stop - start
            sampled_positive = rng.choice(positive, size=(batch_size, len(positive)), replace=True)
            sampled_negative = rng.choice(negative, size=(batch_size, len(negative)), replace=True)
            sampled_aucs = np.empty((batch_size, len(METHODS)), dtype=float)
            for method_index in range(len(METHODS)):
                method_scores = score_matrix[:, method_index]
                sampled_aucs[:, method_index] = auc_from_samples(
                    method_scores, sampled_positive, sampled_negative
                )
            deltas[start:stop] = sampled_aucs[:, [0]] - sampled_aucs[:, 1:]

        tail = 0.05 / (2 * FAMILY_SIZE)
        for comparator_index, comparator in enumerate(COMPARATORS):
            delta_draws = deltas[:, comparator_index]
            low, high = np.quantile(delta_draws, [0.025, 0.975])
            adjusted_low, adjusted_high = np.quantile(delta_draws, [tail, 1 - tail])
            rows.append({
                "endpoint": endpoint,
                "comparator": comparator,
                "n_patients": len(labels),
                "n_positive": len(positive),
                "delta_auc_r2p_minus_comparator": observed_auc[0] - observed_auc[comparator_index + 1],
                "paired_ci95_low": low,
                "paired_ci95_high": high,
                "familywise_ci95_low": adjusted_low,
                "familywise_ci95_high": adjusted_high,
                "familywise_comparisons": FAMILY_SIZE,
                "n_bootstrap": N_BOOTSTRAP,
                "seed": SEED + endpoint_index,
            })

    OUT.mkdir(parents=True, exist_ok=False)
    result_path = OUT / "paired_auc_differences_familywise.csv"
    pd.DataFrame(rows).to_csv(result_path, index=False, float_format="%.12g")
    protocol = {
        "analysis": "CPTAC binary paired AUC contrasts with familywise percentile bootstrap intervals",
        "source_predictions": str(PREDICTIONS),
        "source_predictions_sha256": sha256(PREDICTIONS),
        "methods": METHODS,
        "estimand": "patient-level AUC difference, R2P-MIL minus comparator",
        "bootstrap_unit": "patient",
        "bootstrap_stratification": "within endpoint, resample positive and negative patients separately; share each resample across methods",
        "bootstrap_replicates_per_endpoint": N_BOOTSTRAP,
        "seed_base": SEED,
        "familywise_contrasts": FAMILY_SIZE,
        "interval": "two-sided percentile 95% Bonferroni interval; per-contrast tail probability 0.05/(2*21)",
        "target_training_or_adaptation": False,
        "script_sha256": sha256(Path(__file__)),
        "output_sha256": sha256(result_path),
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} paired contrasts across {len(endpoint_names)} endpoints")
    print(f"Adjusted intervals excluding zero: {sum(row['familywise_ci95_low'] * row['familywise_ci95_high'] > 0 for row in rows)}")
    print(f"Output: {result_path}")


if __name__ == "__main__":
    main()
