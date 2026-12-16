#!/usr/bin/env python3
"""Independent local coverage, calibration and aggregate integrity checks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

REV = Path(__file__).resolve().parents[1]
OUT = REV / "final_audit_20261216_attempt1.json"
SHA = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert sha(REV.parent / "evidence/patient_reference/paired_5fold.csv") == SHA
    cal = REV / "wave1_local_stats/1A_4_all_calibration_20261216_attempt1"
    pred = pd.read_csv(cal / "predictions.csv")
    assert len(pred) == 8 * 3 * 328 and not pred.duplicated(
        ["method", "calibrator", "case_id"]).any()
    metrics = pd.read_csv(cal / "pooled_metrics.csv").set_index(["method", "calibrator", "metric"])
    for (method, name), part in pred.groupby(["method", "calibrator"]):
        assert len(part) == 328 and part.fold.nunique() == 5
        y = part.y_true.to_numpy(int)
        p = np.clip(part.probability.to_numpy(float), 1e-7, 1 - 1e-7)
        values = {"AUROC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
                  "Log_loss": log_loss(y, p, labels=[0, 1])}
        for key, value in values.items():
            assert abs(metrics.loc[(method, name, key), "value"] - value) < 1e-10
    titan = REV / "wave1_local_stats/1A_4_titan_calibration_20261216_attempt1"
    tp = json.loads((titan / "protocol.json").read_text())
    assert tp["status"] == "PASS" and max(x["max_abs_reproduction_error"] for x in tp["checks"]) < 1e-3
    for name, digest in tp["output_sha256"].items():
        assert sha(titan / name) == digest
    seed = REV / "wave4/seed_summary_20261216_attempt1"
    folds = pd.read_csv(seed / "fold_metrics.csv")
    assert len(folds) == 300 and not folds.duplicated(["method", "seed", "fold", "task", "metric"]).any()
    means = folds.groupby(["method", "seed", "task", "metric"]).value.mean().reset_index()
    result = means.groupby(["method", "task", "metric"]).value.agg(["mean", "std"])
    saved = pd.read_csv(seed / "across_seed.csv").set_index(["method", "task", "metric"])
    assert np.allclose(result["mean"], saved.loc[result.index, "mean_of_seed_means"], atol=1e-12)
    assert np.allclose(result["std"], saved.loc[result.index, "sd_of_seed_means"], atol=1e-12)
    bench = REV / "wave4/compute_benchmark_20261216_attempt1"
    times = pd.read_csv(bench / "inference_per_case.csv")
    assert len(times) == 7 * 47 and not times.duplicated(["method", "case_id"]).any()
    assert (times.seconds > 0).all()
    for path in (cal / "pooled_metrics.csv", seed / "across_seed.csv", bench / "inference_per_case.csv",
                 REV / "wave4/sensitivity_summary_20261216_attempt1/metrics.csv"):
        assert path.is_file()
    paths = [cal / "pooled_metrics.csv", titan / "protocol.json", seed / "across_seed.csv",
             bench / "inference_per_case.csv", REV / "wave4/sensitivity_summary_20261216_attempt1/metrics.csv"]
    audit = dict(status="PASS", fold_sha256=SHA, calibrated_oof_rows=len(pred),
                 seed_fold_metric_rows=len(folds), inference_rows=len(times),
                 sha256={str(p.relative_to(REV)): sha(p) for p in paths})
    OUT.write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
