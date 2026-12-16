#!/usr/bin/env python3
"""Evaluate source-inner calibration on untouched outer folds for all methods."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from evaluate_1a4_inner_validation_calibration import metrics
from infer_1a4_all_inner_validation import BASE, REV, ROOT, OUT, METHODS, STEP, FOLD_SHA, sha

DEST = REV / "wave1_local_stats/1A_4_all_calibration_20261216_attempt1"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert protocol["status"] == "PASS"
    assert sha(OUT / "inner_validation_logits.csv") == protocol["output_sha256"]
    assert sha(STEP / "paired_5fold.csv") == FOLD_SHA
    folds = pd.read_csv(STEP / "paired_5fold.csv").set_index("case_id").fold
    labels = pd.read_csv(ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv")
    labels = labels.set_index("case_id").msi_mantis_label
    val = pd.read_csv(OUT / "inner_validation_logits.csv")
    assert len(val) == 8 * 5 * 39 and not val.duplicated(["method", "source_fold", "case_id"]).any()
    assert (val.source_fold != val.case_id.map(folds)).all()
    val["y"] = val.case_id.map(labels)
    assert val.y.notna().all()
    preds, fold_metrics, hashes = [], [], {}
    for method, (relative, _) in METHODS.items():
        for fold in range(5):
            v = val[(val.method == method) & (val.source_fold == fold)]
            assert set(v.y) == {0, 1}
            platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
            platt.fit(v[["raw_logit"]].to_numpy(), v.y.astype(int))
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso.fit(v.raw_probability, v.y)
            path = BASE / relative / "fold_outputs" / f"msi_mantis_fold{fold}_predictions.csv"
            hashes[str(path)] = sha(path)
            test = pd.read_csv(path)
            assert set(test.case_id).isdisjoint(v.case_id)
            assert (test.case_id.map(folds) == fold).all()
            assert np.array_equal(test.y_true.to_numpy(), test.case_id.map(labels).to_numpy())
            p = np.clip(test.score.to_numpy(float), 1e-7, 1 - 1e-7)
            logits = np.log(p / (1 - p))
            scores = {"Raw": p, "Platt": platt.predict_proba(logits[:, None])[:, 1],
                      "Isotonic": iso.transform(p)}
            for calibration, values in scores.items():
                for case, truth, prob in zip(test.case_id, test.y_true, values):
                    preds.append(dict(method=method, fold=fold, case_id=case, y_true=truth,
                                      calibrator=calibration, probability=prob))
                fold_metrics.extend(dict(method=method, fold=fold, calibrator=calibration, metric=k, value=x)
                                    for k, x in metrics(test.y_true.to_numpy(int), values).items())
    predictions = pd.DataFrame(preds)
    assert len(predictions) == 8 * 3 * 328
    pooled = []
    for (method, calibration), part in predictions.groupby(["method", "calibrator"]):
        assert part.case_id.nunique() == 328
        pooled.extend(dict(method=method, calibrator=calibration, metric=k, value=x)
                      for k, x in metrics(part.y_true.to_numpy(int), part.probability.to_numpy()).items())
    fold_frame = pd.DataFrame(fold_metrics)
    summary = fold_frame.groupby(["method", "calibrator", "metric"], as_index=False).agg(
        mean=("value", "mean"), sd=("value", "std"))
    DEST.mkdir(parents=True)
    for name, frame in [("predictions", predictions), ("fold_metrics", fold_frame),
                        ("fold_summary", summary), ("pooled_metrics", pd.DataFrame(pooled))]:
        frame.to_csv(DEST / f"{name}.csv", index=False)
    (DEST / "protocol.json").write_text(json.dumps(dict(status="PASS", input_sha256=hashes,
        validation_sha256=protocol["output_sha256"], fold_sha256=FOLD_SHA,
        rule="Fit on each checkpoint's own inner validation only; apply to its outer test fold.",
        caveat="Validation patients also selected checkpoint epoch; possible selection optimism."), indent=2) + "\n")


if __name__ == "__main__":
    main()
