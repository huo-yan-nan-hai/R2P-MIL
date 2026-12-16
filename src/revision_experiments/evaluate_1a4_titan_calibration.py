#!/usr/bin/env python3
"""TITAN nested probe calibration using inner out-of-fold source predictions."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evaluate_1a4_inner_validation_calibration import metrics

REV = Path(__file__).resolve().parents[1]
DRAFT = REV.parent
TITAN = DRAFT / "evidence/titan_public"
SNAP = DRAFT / "evidence/uni2h_snapshot/data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
OUT = REV / "wave1_local_stats/1A_4_titan_calibration_20261216_attempt1"
FOLD_SHA = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert sha(SNAP / "paired_5fold.csv") == FOLD_SHA
    assert sha(TITAN / "TCGA_TITAN_features.pkl") == "af92e22a324cf164d4d1a57d1df27b2046fd57be64e1fc4788182d87bcfe6256"
    spec = importlib.util.spec_from_file_location("titan_reference", TITAN / "evaluate_titan_tcga.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    vectors, _, _, _ = mod.load_titan_case_features(
        pd.read_csv(SNAP / "paired_wsi_rna_case_manifest.csv"), pd.read_csv(SNAP / "paired_5fold.csv"))
    oof_path = TITAN / "evaluation_20261009/titan_oof_predictions.csv"
    oof = pd.read_csv(oof_path).query("task == 'msi_mantis'")
    assert oof.case_id.nunique() == len(oof) == 328
    rows, fold_metrics, inner_rows, checks = [], [], [], []
    for fold in range(5):
        train = oof[oof.fold != fold].sort_values("case_id")
        test = oof[oof.fold == fold].sort_values("case_id")
        x = np.stack([vectors[c] for c in train.case_id])
        y = train.y_true.to_numpy(int)
        xt = np.stack([vectors[c] for c in test.case_id])
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
        search = GridSearchCV(model, {"logisticregression__C": np.logspace(-3, 3, 7)},
                              scoring="roc_auc", cv=inner, error_score="raise")
        search.fit(x, y)
        logits = search.best_estimator_.decision_function(xt)
        difference = float(np.max(np.abs(logits - test.score.to_numpy())))
        assert difference < 1e-3, (fold, difference)
        inner_logits = cross_val_predict(search.best_estimator_, x, y, cv=inner, method="decision_function")
        platt = LogisticRegression(C=1e6, max_iter=2000).fit(inner_logits[:, None], y)
        iso = IsotonicRegression(out_of_bounds="clip").fit(expit(inner_logits), y)
        inner_rows.extend(dict(source_fold=fold, case_id=c, y_true=int(t), logit=float(p))
                          for c, t, p in zip(train.case_id, y, inner_logits))
        checks.append(dict(fold=fold, selected_C=search.best_params_["logisticregression__C"],
                           max_abs_reproduction_error=difference))
        for name, prob in {"Raw": expit(test.score.to_numpy()), "Platt": platt.predict_proba(logits[:, None])[:, 1],
                           "Isotonic": iso.transform(expit(logits))}.items():
            rows.extend(dict(fold=fold, case_id=c, y_true=int(t), calibrator=name, probability=float(p))
                        for c, t, p in zip(test.case_id, test.y_true, prob))
            fold_metrics.extend(dict(fold=fold, calibrator=name, metric=k, value=v)
                                for k, v in metrics(test.y_true.to_numpy(int), prob).items())
    pred = pd.DataFrame(rows)
    pooled = []
    for name, part in pred.groupby("calibrator"):
        pooled.extend(dict(calibrator=name, metric=k, value=v)
                      for k, v in metrics(part.y_true.to_numpy(int), part.probability.to_numpy()).items())
    OUT.mkdir(parents=True)
    for name, frame in [("predictions", pred), ("fold_metrics", pd.DataFrame(fold_metrics)),
                        ("inner_oof", pd.DataFrame(inner_rows)), ("pooled_metrics", pd.DataFrame(pooled))]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps(dict(status="PASS", checks=checks,
        source_oof_sha256=sha(oof_path), feature_sha256=sha(TITAN / "TCGA_TITAN_features.pkl"),
        rule="Inner OOF logits at outer-training-selected C fit calibrators; no outer-test labels used. C selection may cause optimism.",
        output_sha256={p.name: sha(p) for p in OUT.glob("*.csv")}), indent=2) + "\n")


if __name__ == "__main__":
    main()
