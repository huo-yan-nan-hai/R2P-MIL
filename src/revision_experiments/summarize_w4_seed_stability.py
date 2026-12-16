#!/usr/bin/env python3
"""Aggregate the locked seed runs without treating folds as independent repeats."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC/results")
REV = ROOT / "jbhi_major_revision_20261214"
BASE = ROOT / "jbhi_resubmission"
OUT = REV / "wave4/seed_summary_20261216_attempt1"
FOLD_SHA = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
ORIGINAL = {
    "r2p_mil": "r2p_foldlocal",
    "w_o_pathway": "ablations/no_pathway",
    "tangle": "tangle_official_foldlocal",
    "abmil": "abmil",
    "wsi_only": "wsi_only_matched",
}
NEW = {
    20260716: ["r2p_mil_attempt2", "w_o_pathway_attempt1", "tangle_attempt1",
               "abmil_attempt1", "wsi_only_attempt1"],
    20260717: ["r2p_mil_attempt1", "w_o_pathway_attempt1", "tangle_attempt1",
               "abmil_attempt1", "wsi_only_attempt1"],
}
KEYS = [("msi_mantis", "auc"), ("tmb_continuous", "pearson"),
        ("tmb_continuous", "spearman"), ("tmb_continuous", "rmse")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    hashes = {}
    rows = []
    for method, rel in ORIGINAL.items():
        root = BASE / rel
        for fold in range(5):
            protocol = root / f"protocol_fold{fold}.json"
            if not protocol.exists():
                protocol = BASE / "r2p_foldlocal" / f"protocol_fold{fold}.json"
            config = json.loads(protocol.read_text())
            assert config["seed"] == 20260715 and config["outer_fold_sha256"] == FOLD_SHA
            hashes[str(protocol)] = digest(protocol)
            for task in ("msi_mantis", "tmb_continuous"):
                path = root / "fold_outputs" / f"{task}_fold{fold}_metrics.csv"
                hashes[str(path)] = digest(path)
                frame = pd.read_csv(path)
                for t, metric in KEYS:
                    if t == task:
                        found = frame[(frame.task == t) & (frame.metric == metric) & (frame.fold == fold)]
                        assert len(found) == 1, str(path)
                        rows.append(dict(method=method, seed=20260715, fold=fold,
                                         task=t, metric=metric, value=float(found.iloc[0].value)))
    for seed, suffixes in NEW.items():
        for method, suffix in zip(ORIGINAL, suffixes):
            root = REV / "wave4/W4_1" / f"seed_{seed}_{suffix}"
            for name in ("protocol.json", "run_status.json", "metrics.csv"):
                path = root / name
                hashes[str(path)] = digest(path)
            protocol = json.loads((root / "protocol.json").read_text())
            status = json.loads((root / "run_status.json").read_text())
            assert protocol["method"] == method and protocol["seed"] == seed
            assert protocol["outer_fold_sha256"] == FOLD_SHA and status["status"] == "completed"
            frame = pd.read_csv(root / "metrics.csv")
            for task, metric in KEYS:
                part = frame[(frame.task == task) & (frame.metric == metric)]
                assert sorted(part.fold.tolist()) == list(range(5))
                for row in part.itertuples():
                    rows.append(dict(method=method, seed=seed, fold=row.fold,
                                     task=task, metric=metric, value=row.value))
    data = pd.DataFrame(rows)
    assert len(data) == 5 * 3 * 5 * 4 and not data.duplicated(
        ["method", "seed", "fold", "task", "metric"]).any()
    assert data.value.notna().all()
    per_seed = data.groupby(["method", "seed", "task", "metric"], as_index=False).agg(
        fold_mean=("value", "mean"), fold_sd=("value", "std"), n_folds=("value", "size"))
    overall = per_seed.groupby(["method", "task", "metric"], as_index=False).agg(
        mean_of_seed_means=("fold_mean", "mean"), sd_of_seed_means=("fold_mean", "std"),
        min_seed_mean=("fold_mean", "min"), max_seed_mean=("fold_mean", "max"))
    ref = data[data.method == "r2p_mil"].drop(columns="method").rename(columns={"value": "r2p"})
    paired = data[data.method != "r2p_mil"].merge(
        ref, on=["seed", "fold", "task", "metric"], validate="many_to_one")
    paired["delta_r2p_minus_comparator"] = paired.r2p - paired.value
    deltas = paired.groupby(["method", "seed", "task", "metric"], as_index=False).agg(
        mean_paired_delta=("delta_r2p_minus_comparator", "mean"))
    ranges = deltas.groupby(["method", "task", "metric"], as_index=False).agg(
        mean_delta=("mean_paired_delta", "mean"), min_delta=("mean_paired_delta", "min"),
        max_delta=("mean_paired_delta", "max"))
    OUT.mkdir(parents=True)
    for name, frame in [("fold_metrics", data), ("per_seed", per_seed), ("across_seed", overall),
                        ("paired_fold_deltas", paired), ("paired_seed_deltas", deltas),
                        ("paired_delta_ranges", ranges)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps({
        "status": "PASS", "fold_sha256": FOLD_SHA, "seeds": [20260715, 20260716, 20260717],
        "sd": "sample SD of three unweighted five-fold means; not 15 independent folds",
        "delta": "R2P minus comparator; negative RMSE delta favors R2P",
        "input_sha256": hashes}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
