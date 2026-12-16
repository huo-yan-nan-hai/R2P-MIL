#!/usr/bin/env python3
"""Collect only independently audited W4-2 configurations."""
import hashlib
import json
from pathlib import Path

import pandas as pd

REV = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214")
ROOT = REV / "wave4/W4_2"
OUT = REV / "wave4/sensitivity_summary_20261216_attempt1"
RUNS = ["grid1792_20261216_attempt2", "grid3584_20261216_attempt1",
        "grid7168_20261216_attempt1", "hallmark50_20261216_attempt1",
        "pathway_weight_005_20261216_attempt1", "pathway_weight_030_20261216_attempt1",
        "without_region_relpos_20261216_attempt1"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    rows, hashes = [], {}
    for name in RUNS:
        root = ROOT / name
        audit = ROOT / "independent_audits" / f"independent_audit_{name}.json"
        # Audit filenames encode the configuration rather than the run suffix.
        if not audit.exists():
            matches = list((ROOT / "independent_audits").glob(f"*{name.split('_20261216')[0]}*json"))
            assert len(matches) == 1, (name, matches)
            audit = matches[0]
        record = json.loads(audit.read_text())
        assert record["status"] == "PASS_W4_2_INDEPENDENT_AUDIT", name
        assert record["summary_sha256"] == sha(root / "summary.json"), name
        for path in (audit, root / "summary.json", root / "batch_4/metrics.csv"):
            hashes[str(path)] = sha(path)
        frame = pd.read_csv(root / "batch_4/metrics.csv")
        for (task, metric), part in frame.groupby(["task", "metric"]):
            assert sorted(part.fold.tolist()) == list(range(5)), (name, task, metric)
            rows.append(dict(config=name.split("_20261216")[0], task=task, metric=metric,
                             mean=part.value.mean(), sd=part.value.std(ddof=1)))
        path = root / "batch_4/pathway_oof_metrics_by_fold.csv"
        hashes[str(path)] = sha(path)
        frame = pd.read_csv(path)
        # Preserve pathway-level results rather than averaging fold-level correlations as raw observations.
        for metric in ("pearson", "spearman", "rmse"):
            if metric in frame:
                fold_means = frame.groupby("fold")[metric].mean()
                assert len(fold_means) == 5
                rows.append(dict(config=name.split("_20261216")[0], task="hallmark_macro",
                                 metric=metric, mean=fold_means.mean(), sd=fold_means.std(ddof=1)))
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps({
        "status": "PASS", "scope": "Exploratory sensitivity; unweighted five-fold mean and sample SD",
        "input_sha256": hashes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
