#!/usr/bin/env python3
"""Audit W3-1 fold coverage, recomputed metrics, summaries, and artifact hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_w3_1_crossed_arch_schedule as training


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    status = json.loads((out / "run_status.json").read_text())
    protocol = json.loads((out / "protocol.json").read_text())
    if status.get("status") != "completed" or status.get("folds_completed") != list(range(5)):
        raise RuntimeError("Five-fold run is not complete")
    folds, _, _, _, _, master = training.load_fold_inputs(0)
    pred = pd.read_csv(out / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(out / "metrics.csv")
    summary = pd.read_csv(out / "summary.csv")
    if pred.duplicated(["task", "case_id"]).any():
        raise RuntimeError("Duplicate OOF task/case predictions")
    if len(pred) != 656 or status.get("n_prediction_rows") != len(pred):
        raise RuntimeError(f"Unexpected OOF row count: {len(pred)}")
    if set(pred.task) != {"msi_mantis", "tmb_continuous"}:
        raise RuntimeError("Unexpected task set in predictions")
    checks = []
    recomputed = []
    for task in ("msi_mantis", "tmb_continuous"):
        if task == "msi_mantis":
            truth = pd.to_numeric(master[training.base.strict_eval.BINARY_TASKS[task]], errors="coerce")
        else:
            raw = pd.to_numeric(master[training.base.continuous.TARGET_COL], errors="coerce")
            truth = np.log1p(raw)
            truth = pd.Series(truth.to_numpy(), index=master.index)
        observed_task = pred.loc[pred.task == task]
        expected_all = []
        metric_name = "auc" if task == "msi_mantis" else None
        for fold in range(5):
            expected = [case for case in folds.loc[folds.fold == fold, "case_id"] if pd.notna(truth.loc[case])]
            observed = observed_task.loc[observed_task.fold == fold]
            if set(observed.case_id) != set(expected) or len(observed) != len(expected):
                raise RuntimeError(f"Held-out case mismatch: {task}/fold{fold}")
            expected_all.extend(expected)
            y = truth.loc[expected].to_numpy(float)
            if task == "msi_mantis":
                if not np.array_equal(observed.set_index("case_id").loc[expected, "y_true"].to_numpy(int), y.astype(int)):
                    raise RuntimeError(f"MSI labels differ from locked patient table: fold {fold}")
                score = observed.set_index("case_id").loc[expected, "score"].to_numpy(float)
                values = {"auc": float(roc_auc_score(y, score))}
            else:
                if not np.allclose(observed.set_index("case_id").loc[expected, "y_true_log1p"].to_numpy(float),
                                   y, rtol=0, atol=1e-10):
                    raise RuntimeError(f"Continuous TMB labels differ from patient table: fold {fold}")
                score = observed.set_index("case_id").loc[expected, "pred_log1p"].to_numpy(float)
                values = {"pearson": float(pearsonr(y, score)[0]),
                          "spearman": float(spearmanr(y, score)[0]),
                          "rmse": float(np.sqrt(np.mean((y - score) ** 2)))}
            for name, value in values.items():
                row = metrics.loc[(metrics.task == task) & (metrics.fold == fold) & (metrics.metric == name)]
                if len(row) != 1 or not np.isclose(float(row.iloc[0].value), value, rtol=1e-8, atol=1e-10):
                    raise RuntimeError(f"Metric mismatch: {task}/fold{fold}/{name}")
                recomputed.append({"task": task, "fold": fold, "metric": name, "value": value})
            checks.append({"task": task, "fold": fold, "n_test": len(expected), "coverage": "exact"})
        if len(expected_all) != 328 or len(set(expected_all)) != 328:
            raise RuntimeError(f"Unexpected OOF population for {task}: {len(set(expected_all))}")
    for (task, name), group in metrics.groupby(["task", "metric"]):
        vals = group.sort_values("fold").value.to_numpy(float)
        row = summary.loc[(summary.task == task) & (summary.metric == name)]
        if len(vals) != 5 or len(row) != 1:
            raise RuntimeError(f"Invalid fold summary rows: {task}/{name}")
        if not np.isclose(float(row.iloc[0].fold_mean), vals.mean(), rtol=1e-8, atol=1e-10):
            raise RuntimeError(f"Fold mean mismatch: {task}/{name}")
        if not np.isclose(float(row.iloc[0].fold_sd), vals.std(ddof=1), rtol=1e-8, atol=1e-10):
            raise RuntimeError(f"Fold SD mismatch: {task}/{name}")
    for fold in range(5):
        completion = json.loads((out / "pretraining" / f"fold{fold}_completion.json").read_text())
        ckpt = out / "pretraining" / f"fold{fold}.pt"
        if completion.get("checkpoint_sha256") != sha256(ckpt):
            raise RuntimeError(f"Pretraining checkpoint hash mismatch: fold{fold}")
    hashes = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "integrity_audit.json" and not path.name.endswith(".tmp"):
            hashes[str(path.relative_to(out)).replace("\\", "/")] = sha256(path)
    audit = {
        "status": "W3_1_OUTPUT_AUDIT_PASS", "arm": status["arm"],
        "protocol_id": status["protocol_id"], "n_prediction_rows": len(pred),
        "n_metrics_rows": len(metrics), "exact_oof_coverage_by_fold": checks,
        "metrics_recomputed_from_predictions": recomputed,
        "summary_fold_mean_and_sample_sd": "pass", "pretraining_checkpoint_hashes": "pass",
        "artifact_sha256": hashes,
    }
    (out / "integrity_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(json.dumps({"status": audit["status"], "arm": audit["arm"],
                      "n_prediction_rows": len(pred), "n_metrics_rows": len(metrics),
                      "n_artifacts_hashed": len(hashes)}, indent=2))


if __name__ == "__main__":
    main()
