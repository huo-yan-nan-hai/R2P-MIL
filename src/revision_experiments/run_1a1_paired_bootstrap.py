#!/usr/bin/env python
"""Audited paired patient bootstrap for the locked TCGA OOF ablation predictions."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_1_paired_bootstrap"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
N_BOOTSTRAP = 10_000
RANDOM_SEED = 20261214
ALPHA = 0.05

METHODS = {
    "r2p_mil": "R2P-MIL",
    "wo_pathway_guidance": "w/o Pathway",
    "wo_global_guidance": "w/o Global",
    "wo_region_hierarchy": "w/o Region",
    "shuffled_rna": "Shuffled RNA",
    "wsi_only": "WSI-only",
}
COMPARATORS = [v for k, v in METHODS.items() if k != "r2p_mil"]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_prediction_set(task: str, tag: str) -> pd.DataFrame:
    if task == "msi_mantis":
        path = EVIDENCE_DIR / "extension_verified" / "verified_extension" / "ablation_predictions" / f"msi_mantis_{tag}.csv"
        df = pd.read_csv(path)
        required = {"case_id", "fold", "y_true", "score"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
        out = df[["case_id", "fold", "y_true", "score"]].copy()
        out = out.rename(columns={"y_true": "truth", "score": "prediction"})
    elif task == "tmb_continuous":
        path = EVIDENCE_DIR / "extension_verified" / "verified_extension" / "ablation_predictions" / f"tmb_continuous_{tag}.csv"
        df = pd.read_csv(path)
        required = {"case_id", "fold", "y_true_log1p", "pred_log1p"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
        out = df[["case_id", "fold", "y_true_log1p", "pred_log1p"]].copy()
        out = out.rename(columns={"y_true_log1p": "truth", "pred_log1p": "prediction"})
    else:
        raise ValueError(f"Unsupported task: {task}")

    out["case_id"] = out["case_id"].astype(str).str.strip()
    out["method"] = METHODS[tag]
    out["task"] = task
    out["fold"] = pd.to_numeric(out["fold"], errors="raise").astype(int)
    out["truth"] = pd.to_numeric(out["truth"], errors="raise")
    out["prediction"] = pd.to_numeric(out["prediction"], errors="raise")
    if out["case_id"].duplicated().any():
        examples = out.loc[out["case_id"].duplicated(keep=False), "case_id"].head().tolist()
        raise ValueError(f"{path}: duplicate patient predictions, examples={examples}")
    if not np.isfinite(out[["truth", "prediction"]].to_numpy()).all():
        raise ValueError(f"{path}: non-finite truth or prediction")
    return out


def validate_locked_folds(predictions: pd.DataFrame, fold_reference: pd.DataFrame, task: str) -> None:
    ref = fold_reference[["case_id", "fold"]].copy()
    ref["case_id"] = ref["case_id"].astype(str).str.strip()
    ref["fold"] = pd.to_numeric(ref["fold"], errors="raise").astype(int)
    joined = predictions.merge(ref, on="case_id", how="left", suffixes=("", "_locked"), validate="many_to_one")
    if joined["fold_locked"].isna().any():
        missing = joined.loc[joined["fold_locked"].isna(), "case_id"].head().tolist()
        raise ValueError(f"{task}: patients absent from locked paired_5fold.csv: {missing}")
    mismatch = joined["fold"] != joined["fold_locked"]
    if mismatch.any():
        sample = joined.loc[mismatch, ["case_id", "fold", "fold_locked"]].head().to_dict("records")
        raise ValueError(f"{task}: outer-fold mismatch with locked split: {sample}")


def metric_values(task: str, truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if task == "msi_mantis":
        return {"AUROC": float(roc_auc_score(truth, prediction))}
    if task == "tmb_continuous":
        pearson = float(np.corrcoef(truth, prediction)[0, 1])
        rho = float(spearmanr(truth, prediction).statistic)
        rmse = float(mean_squared_error(truth, prediction) ** 0.5)
        return {"Pearson_r": pearson, "Spearman_rho": rho, "RMSE_log1p": rmse}
    raise ValueError(task)


def bootstrap_indices(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pieces = []
    for level in pd.unique(strata):
        idx = np.flatnonzero(strata == level)
        pieces.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(pieces)


def run_task(
    task: str,
    frames: dict[str, pd.DataFrame],
    strata_by_case: pd.Series,
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    summaries: list[dict] = []
    replicate_rows: list[dict] = []
    prediction_rows: list[dict] = []
    task_info: dict = {"comparisons": {}}
    ref = frames["R2P-MIL"]

    for comparator in COMPARATORS:
        comp = frames[comparator]
        joined = ref[["case_id", "fold", "truth", "prediction"]].merge(
            comp[["case_id", "fold", "truth", "prediction"]],
            on="case_id",
            how="inner",
            suffixes=("_r2p", "_comp"),
            validate="one_to_one",
        )
        if joined.empty:
            raise ValueError(f"{task}: no matched patients for R2P-MIL vs {comparator}")
        if not np.array_equal(joined["fold_r2p"].to_numpy(), joined["fold_comp"].to_numpy()):
            raise ValueError(f"{task}: fold assignments differ for matched patients vs {comparator}")
        if not np.allclose(joined["truth_r2p"], joined["truth_comp"], rtol=0, atol=1e-10):
            raise ValueError(f"{task}: ground truth differs for matched patients vs {comparator}")
        strata = joined["case_id"].map(strata_by_case)
        if strata.isna().any():
            raise ValueError(f"{task}: cannot assign MSI strata for all matched patients vs {comparator}")
        strata_values = strata.astype(str).to_numpy()
        y = joined["truth_r2p"].to_numpy(dtype=float)
        pred_r2p = joined["prediction_r2p"].to_numpy(dtype=float)
        pred_comp = joined["prediction_comp"].to_numpy(dtype=float)
        n = len(joined)

        point_r2p = metric_values(task, y, pred_r2p)
        point_comp = metric_values(task, y, pred_comp)
        metric_names = list(point_r2p)
        bootstrap = {name: {"r2p": [], "comparator": [], "delta": []} for name in metric_names}

        for b in range(N_BOOTSTRAP):
            idx = bootstrap_indices(strata_values, rng)
            try:
                m_r2p = metric_values(task, y[idx], pred_r2p[idx])
                m_comp = metric_values(task, y[idx], pred_comp[idx])
            except (ValueError, FloatingPointError, ZeroDivisionError):
                continue
            for name in metric_names:
                a, c = m_r2p[name], m_comp[name]
                if np.isfinite(a) and np.isfinite(c):
                    bootstrap[name]["r2p"].append(a)
                    bootstrap[name]["comparator"].append(c)
                    bootstrap[name]["delta"].append(a - c)
                    replicate_rows.append(
                        {
                            "task": task,
                            "comparison": f"R2P-MIL vs {comparator}",
                            "metric": name,
                            "replicate": b,
                            "r2p": a,
                            "comparator": c,
                            "delta_r2p_minus_comparator": a - c,
                        }
                    )

        strata_counts = pd.Series(strata_values).value_counts().sort_index().to_dict()
        task_info["comparisons"][comparator] = {
            "n_matched": n,
            "fold_counts": {str(k): int(v) for k, v in joined["fold_r2p"].value_counts().sort_index().items()},
            "stratum_counts": {str(k): int(v) for k, v in strata_counts.items()},
        }

        for name in metric_names:
            values = bootstrap[name]
            valid = len(values["delta"])
            if valid < int(N_BOOTSTRAP * 0.99):
                raise ValueError(f"{task}/{comparator}/{name}: only {valid}/{N_BOOTSTRAP} valid bootstrap draws")

            def ci(xs: list[float]) -> tuple[float, float]:
                lo, hi = np.quantile(np.asarray(xs), [ALPHA / 2, 1 - ALPHA / 2])
                return float(lo), float(hi)

            r_ci = ci(values["r2p"])
            c_ci = ci(values["comparator"])
            d_ci = ci(values["delta"])
            delta = point_r2p[name] - point_comp[name]
            summaries.append(
                {
                    "task": task,
                    "comparison": f"R2P-MIL vs {comparator}",
                    "metric": name,
                    "scale": "log1p(TMB)" if task == "tmb_continuous" else "probability",
                    "n_matched": n,
                    "r2p_estimate": point_r2p[name],
                    "r2p_ci95_low": r_ci[0],
                    "r2p_ci95_high": r_ci[1],
                    "comparator_estimate": point_comp[name],
                    "comparator_ci95_low": c_ci[0],
                    "comparator_ci95_high": c_ci[1],
                    "delta_r2p_minus_comparator": delta,
                    "delta_ci95_low": d_ci[0],
                    "delta_ci95_high": d_ci[1],
                    "valid_bootstrap_replicates": valid,
                }
            )

        for method, pred_col in [("R2P-MIL", "prediction_r2p"), (comparator, "prediction_comp")]:
            temp = joined[["case_id", "fold_r2p", "truth_r2p", pred_col]].copy()
            temp.columns = ["case_id", "fold", "truth", "prediction"]
            temp["comparison"] = f"R2P-MIL vs {comparator}"
            temp["method"] = method
            temp["task"] = task
            temp["msi_stratum"] = temp["case_id"].map(strata_by_case).astype(str)
            prediction_rows.extend(temp.to_dict("records"))

    return summaries, replicate_rows, prediction_rows, task_info


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_status_path = OUTPUT_DIR / "run_status.json"
    protocol_path = OUTPUT_DIR / "protocol.json"
    fold_path = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
    msi_fold_path = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
    inputs = [fold_path]
    for task_prefix in ("msi_mantis", "tmb_continuous"):
        for tag in METHODS:
            inputs.append(EVIDENCE_DIR / "extension_verified" / "verified_extension" / "ablation_predictions" / f"{task_prefix}_{tag}.csv")
    protocol = {
        "experiment": "Wave 1A.1 paired patient bootstrap ablation contrasts",
        "created_utc": now_utc(),
        "data_scope": "TCGA patient-level locked outer-fold OOF predictions only",
        "fold_manifest": str(fold_path),
        "expected_fold_manifest_sha256": EXPECTED_FOLD_SHA256,
        "bootstrap": {
            "replicates": N_BOOTSTRAP,
            "seed": RANDOM_SEED,
            "confidence_interval": "percentile 95%",
            "sampling": "paired patient bootstrap, stratified by locked MSI status; fold and labels remain paired",
        },
        "tasks": {
            "msi_mantis": "AUROC from patient-level OOF probability",
            "tmb_continuous": "Pearson r, Spearman rho, and RMSE on log1p(TMB) OOF scale",
        },
        "comparisons": [f"R2P-MIL vs {c}" for c in COMPARATORS],
        "input_sha256": {str(p): sha256(p) for p in inputs},
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "manuscript_tex_modified": False,
        "gpu_used": False,
    }
    write_json(protocol_path, protocol)
    write_json(run_status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})

    try:
        current_hash = sha256(fold_path)
        if current_hash.lower() != EXPECTED_FOLD_SHA256:
            raise ValueError(f"Locked fold hash mismatch: {current_hash}")
        fold_ref = pd.read_csv(fold_path)
        required_fold = {"case_id", "fold", "msi_mantis_label"}
        if not required_fold.issubset(fold_ref.columns):
            raise ValueError(f"paired_5fold.csv missing {sorted(required_fold - set(fold_ref.columns))}")
        fold_ref["case_id"] = fold_ref["case_id"].astype(str).str.strip()
        fold_ref["fold"] = pd.to_numeric(fold_ref["fold"], errors="raise").astype(int)
        fold_ref["msi_mantis_label"] = pd.to_numeric(fold_ref["msi_mantis_label"], errors="coerce")
        if fold_ref["case_id"].duplicated().any():
            raise ValueError("paired_5fold.csv contains duplicate case_id")
        msi_strata = fold_ref.set_index("case_id")["msi_mantis_label"].map({0.0: "MSS", 1.0: "MSI-H"})
        # Preserve missing MSI labels as a separate resampling stratum for continuous TMB.
        msi_strata = msi_strata.fillna("MSI-status-missing")

        all_metrics: list[dict] = []
        all_replicates: list[dict] = []
        all_predictions: list[dict] = []
        task_summaries: dict = {}
        rng = np.random.default_rng(RANDOM_SEED)

        for task in ("msi_mantis", "tmb_continuous"):
            frames = {METHODS[tag]: read_prediction_set(task, tag) for tag in METHODS}
            combined = pd.concat(frames.values(), ignore_index=True)
            validate_locked_folds(combined, fold_ref, task)
            if task == "msi_mantis":
                for method, frame in frames.items():
                    if not set(frame["truth"].unique()).issubset({0.0, 1.0}):
                        raise ValueError(f"{method}: MSI labels must be binary")
                    ref_truth = fold_ref.set_index("case_id")["msi_mantis_label"]
                    expected = frame["case_id"].map(ref_truth).to_numpy(dtype=float)
                    if not np.allclose(frame["truth"].to_numpy(dtype=float), expected, rtol=0, atol=1e-10, equal_nan=False):
                        raise ValueError(f"{method}: MSI OOF truth differs from locked label manifest")
            info = {"method_counts": {method: int(len(frame)) for method, frame in frames.items()}}
            summaries, replicates, preds, compare_info = run_task(task, frames, msi_strata, rng)
            all_metrics.extend(summaries)
            all_replicates.extend(replicates)
            all_predictions.extend(preds)
            info.update(compare_info)
            task_summaries[task] = info

        metrics = pd.DataFrame(all_metrics)
        predictions = pd.DataFrame(all_predictions)
        bootstrap_samples = pd.DataFrame(all_replicates)
        metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.10g")
        predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.10g")
        bootstrap_samples.to_csv(OUTPUT_DIR / "bootstrap_replicates.csv", index=False, float_format="%.10g")
        summary = {
            "experiment": protocol["experiment"],
            "completed_utc": now_utc(),
            "fold_manifest_sha256_verified": current_hash,
            "n_bootstrap": N_BOOTSTRAP,
            "seed": RANDOM_SEED,
            "task_summaries": task_summaries,
            "metrics_rows": int(len(metrics)),
            "paired_prediction_rows": int(len(predictions)),
            "bootstrap_replicate_rows": int(len(bootstrap_samples)),
            "interpretation": "Delta is R2P-MIL minus comparator. For AUROC and correlations, positive favors R2P-MIL; for RMSE, negative favors R2P-MIL. Percentile intervals describe paired patient resampling uncertainty and are not a substitute for external validation.",
        }
        write_json(OUTPUT_DIR / "summary.json", summary)
        write_json(run_status_path, {
            "status": "completed",
            "started_utc": json.loads(run_status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": ["protocol.json", "run_status.json", "metrics.csv", "predictions.csv", "bootstrap_replicates.csv", "summary.json"],
            "error": None,
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(run_status_path, {
            "status": "failed",
            "failed_utc": now_utc(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
