#!/usr/bin/env python3
"""Check the final external operating points and previously audited artifacts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REV = Path(__file__).resolve().parents[1]
OUT = REV / "final_audit_20261216_attempt2.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    base = REV / "wave1_local_stats/1A_4_cptac_all_workpoints_20261216_attempt1"
    points = pd.read_csv(base / "workpoints.csv")
    assert len(points) == 12 and points.method.nunique() == 6
    for row in points.itertuples():
        assert row.tp + row.fn == row.positive == 24
        assert row.tp + row.fp + row.tn + row.fn == row.n == 105
        assert np.isclose(row.sensitivity, row.tp / (row.tp + row.fn))
        assert np.isclose(row.specificity, row.tn / (row.tn + row.fp))
        if row.tn + row.fn:
            assert np.isclose(row.npv, row.tn / (row.tn + row.fn))
        else:
            assert pd.isna(row.npv)
        if row.workpoint == "cohort_descriptive_95sens":
            assert row.sensitivity >= .95 and row.tp == 23
    for name, group in points.groupby("method"):
        assert set(group.workpoint) == {"fixed_source", "cohort_descriptive_95sens"}
        assert group.auroc.nunique() == 1
    cal = REV / "wave1_local_stats/1A_4_all_calibration_20261216_attempt1"
    pred = pd.read_csv(cal / "predictions.csv")
    saved = pd.read_csv(cal / "pooled_metrics.csv").set_index(["method", "calibrator", "metric"])
    for (method, calibrator), group in pred.groupby(["method", "calibrator"]):
        assert len(group) == 328 and group.fold.nunique() == 5
        probability = np.clip(group.probability.to_numpy(), 1e-7, 1 - 1e-7)
        assert np.isclose(roc_auc_score(group.y_true, probability),
                          saved.loc[(method, calibrator, "AUROC"), "value"])
    old = json.loads((REV / "final_audit_20261216_attempt1.json").read_text())
    assert old["status"] == "PASS"
    for name, digest in old["sha256"].items():
        assert sha(REV / name) == digest, name
    paths = [base / "workpoints.csv", base / "protocol.json",
             REV / "final_audit_20261216_attempt1.json"]
    result = {"status": "PASS", "cptac_methods": 6, "workpoint_rows": len(points),
              "calibration_rows": len(pred),
              "sha256": {str(p.relative_to(REV)): sha(p) for p in paths}}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
