#!/usr/bin/env python3
"""Fold-averaged paired patient bootstrap, matching the submitted JBHI estimator."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION = SCRIPT_DIR.parent
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
PREDICTION_DIR = EVIDENCE / "extension_verified" / "verified_extension" / "ablation_predictions"
FOLD_FILE = EVIDENCE / "patient_reference" / "paired_5fold.csv"
LABEL_FILE = EVIDENCE / "patient_reference" / "tcga_patient_labels_and_folds.csv"
OUT_DIR = REVISION / "wave1_local_stats" / "1A_1_paired_bootstrap_fold_averaged"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
N_BOOTSTRAP = 10_000
SEED = 20261215
ALPHA = 0.05
METHODS = {
    "r2p_mil": "R2P-MIL",
    "wo_pathway_guidance": "w/o Pathway",
    "wo_global_guidance": "w/o Global",
    "wo_region_hierarchy": "w/o Region",
    "shuffled_rna": "Shuffled RNA",
    "wsi_only": "WSI-only",
}
COMPARATORS = [value for key, value in METHODS.items() if key != "r2p_mil"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_prediction(task: str, tag: str) -> pd.DataFrame:
    path = PREDICTION_DIR / f"{task}_{tag}.csv"
    frame = pd.read_csv(path, dtype={"case_id": str})
    if task == "msi_mantis":
        needed = {"case_id", "fold", "y_true", "score"}
        if not needed.issubset(frame.columns):
            raise ValueError(f"{path} lacks required MSI columns")
        frame = frame[["case_id", "fold", "y_true", "score"]].rename(columns={"y_true": "truth", "score": "prediction"})
    else:
        needed = {"case_id", "fold", "y_true_log1p", "pred_log1p"}
        if not needed.issubset(frame.columns):
            raise ValueError(f"{path} lacks required continuous-TMB columns")
        frame = frame[["case_id", "fold", "y_true_log1p", "pred_log1p"]].rename(
            columns={"y_true_log1p": "truth", "pred_log1p": "prediction"})
    frame["case_id"] = frame["case_id"].astype(str).str.strip()
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["truth"] = pd.to_numeric(frame["truth"], errors="raise")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="raise")
    frame["method"] = METHODS[tag]
    frame["task"] = task
    if frame["case_id"].duplicated().any() or not np.isfinite(frame[["truth", "prediction"]].to_numpy()).all():
        raise ValueError(f"Duplicate or nonfinite predictions in {path}")
    return frame


def metrics(task: str, truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if task == "msi_mantis":
        return {"AUROC": float(roc_auc_score(truth, prediction))}
    pearson = float(np.corrcoef(truth, prediction)[0, 1]) if np.std(truth) and np.std(prediction) else float("nan")
    return {"Pearson_r": pearson,
            "Spearman_rho": float(spearmanr(truth, prediction).statistic),
            "RMSE_log1p": float(mean_squared_error(truth, prediction) ** 0.5)}


def sampling_blocks(joined: pd.DataFrame, task: str) -> dict[int, list[np.ndarray]]:
    blocks: dict[int, list[np.ndarray]] = {}
    for fold, group in joined.groupby("fold", sort=True):
        positions = group.index.to_numpy()
        if task == "msi_mantis":
            fold_blocks = [positions[group["truth"].to_numpy() == value] for value in (0, 1)]
            if any(len(block) == 0 for block in fold_blocks):
                raise ValueError(f"MSI fold {fold} lacks one endpoint class")
            blocks[int(fold)] = fold_blocks
        else:
            blocks[int(fold)] = [positions]
    if set(blocks) != set(range(5)):
        raise ValueError("Paired OOF predictions do not cover all five folds")
    return blocks


def paired_task(task: str, frames: dict[str, pd.DataFrame], rng: np.random.Generator,
                fold_reference: pd.DataFrame) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    summary_rows, fold_rows, draw_arrays = [], [], {}
    r2p = frames["R2P-MIL"]
    for comparator in COMPARATORS:
        comp = frames[comparator]
        joined = r2p[["case_id", "fold", "truth", "prediction"]].merge(
            comp[["case_id", "fold", "truth", "prediction"]], on="case_id", how="inner",
            suffixes=("_r2p", "_comp"), validate="one_to_one")
        if len(joined) != 328 or set(joined["case_id"]) != set(r2p["case_id"]):
            raise ValueError(f"{task}: incomplete patient pairing for {comparator}")
        if not np.array_equal(joined["fold_r2p"], joined["fold_comp"]):
            raise ValueError(f"{task}: fold assignments differ for {comparator}")
        if not np.allclose(joined["truth_r2p"], joined["truth_comp"], rtol=0, atol=1e-10):
            raise ValueError(f"{task}: outcome labels differ for {comparator}")
        locked = joined[["case_id", "fold_r2p"]].merge(fold_reference, on="case_id", validate="one_to_one")
        if not np.array_equal(locked["fold_r2p"].to_numpy(dtype=int), locked["fold"].to_numpy(dtype=int)):
            raise ValueError(f"{task}: predictions differ from locked fold assignment")
        joined = joined.reset_index(drop=True).rename(columns={"fold_r2p": "fold", "truth_r2p": "truth"})
        joined["r2p_prediction"] = joined.pop("prediction_r2p")
        joined["comp_prediction"] = joined.pop("prediction_comp")
        blocks = sampling_blocks(joined, task)
        metric_names = list(metrics(task, joined["truth"].to_numpy(float), joined["r2p_prediction"].to_numpy(float)))

        fold_point = {}
        for fold, group in joined.groupby("fold", sort=True):
            r_metrics = metrics(task, group["truth"].to_numpy(float), group["r2p_prediction"].to_numpy(float))
            c_metrics = metrics(task, group["truth"].to_numpy(float), group["comp_prediction"].to_numpy(float))
            fold_point[int(fold)] = (r_metrics, c_metrics)
            for method, values in (("R2P-MIL", r_metrics), (comparator, c_metrics)):
                fold_rows.extend({"task": task, "method": method, "comparator": comparator,
                                  "fold": int(fold), "n_test": len(group), "metric": metric, "value": value}
                                 for metric, value in values.items())

        draws = {name: {"foldavg": [], "pooled": []} for name in metric_names}
        for _ in range(N_BOOTSTRAP):
            sampled = []
            sampled_by_fold = {}
            for fold, fold_blocks in blocks.items():
                fold_draw = np.concatenate([rng.choice(block, size=len(block), replace=True) for block in fold_blocks])
                sampled_by_fold[fold] = fold_draw
                sampled.append(fold_draw)
            pooled_idx = np.concatenate(sampled)
            for metric in metric_names:
                fold_deltas = []
                valid = True
                for fold in range(5):
                    part = joined.loc[sampled_by_fold[fold]]
                    mr = metrics(task, part["truth"].to_numpy(float), part["r2p_prediction"].to_numpy(float))[metric]
                    mc = metrics(task, part["truth"].to_numpy(float), part["comp_prediction"].to_numpy(float))[metric]
                    if not np.isfinite(mr) or not np.isfinite(mc):
                        valid = False
                        break
                    fold_deltas.append(mr - mc)
                if valid:
                    draws[metric]["foldavg"].append(float(np.mean(fold_deltas)))
                pooled = joined.loc[pooled_idx]
                mr_pool = metrics(task, pooled["truth"].to_numpy(float), pooled["r2p_prediction"].to_numpy(float))[metric]
                mc_pool = metrics(task, pooled["truth"].to_numpy(float), pooled["comp_prediction"].to_numpy(float))[metric]
                if np.isfinite(mr_pool) and np.isfinite(mc_pool):
                    draws[metric]["pooled"].append(float(mr_pool - mc_pool))

        point_fold_r = {m: np.mean([fold_point[f][0][m] for f in range(5)]) for m in metric_names}
        point_fold_c = {m: np.mean([fold_point[f][1][m] for f in range(5)]) for m in metric_names}
        y = joined["truth"].to_numpy(float)
        point_pool_r = metrics(task, y, joined["r2p_prediction"].to_numpy(float))
        point_pool_c = metrics(task, y, joined["comp_prediction"].to_numpy(float))
        for metric in metric_names:
            result = {"task": task, "comparator": comparator, "metric": metric,
                      "n_patients": len(joined), "n_folds": 5, "bootstrap_replicates": N_BOOTSTRAP,
                      "foldavg_r2p": float(point_fold_r[metric]),
                      "foldavg_comparator": float(point_fold_c[metric]),
                      "foldavg_delta": float(point_fold_r[metric] - point_fold_c[metric]),
                      "pooled_oof_r2p": float(point_pool_r[metric]),
                      "pooled_oof_comparator": float(point_pool_c[metric]),
                      "pooled_oof_delta": float(point_pool_r[metric] - point_pool_c[metric])}
            for estimator in ("foldavg", "pooled"):
                values = np.asarray(draws[metric][estimator], dtype=np.float64)
                if len(values) < int(N_BOOTSTRAP * 0.99):
                    raise ValueError(f"{task}/{comparator}/{metric}/{estimator}: only {len(values)} valid bootstrap draws")
                low, high = np.quantile(values, [ALPHA / 2, 1 - ALPHA / 2])
                result[f"{estimator}_delta_ci95_low"] = float(low)
                result[f"{estimator}_delta_ci95_high"] = float(high)
                result[f"{estimator}_valid_replicates"] = int(len(values))
                key = f"{task}__{comparator.replace('/', '_').replace(' ', '_')}__{metric}__{estimator}"
                draw_arrays[key] = values
            summary_rows.append(result)
    return summary_rows, fold_rows, draw_arrays


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite paired-bootstrap results: {OUT_DIR}")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked five-fold manifest SHA-256 mismatch")
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    labels = pd.read_csv(LABEL_FILE, dtype={"case_id": str})
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels["msi_mantis"] = pd.to_numeric(labels["msi_mantis"], errors="coerce")
    labels["tmb_continuous"] = pd.to_numeric(labels["tmb_continuous"], errors="coerce")
    input_paths = [FOLD_FILE, LABEL_FILE]
    input_paths += [PREDICTION_DIR / f"{task}_{tag}.csv" for task in ("msi_mantis", "tmb_continuous") for tag in METHODS]
    if any(not path.is_file() for path in input_paths):
        raise FileNotFoundError("A locked fold, outcome, or ablation prediction input is missing")
    protocol = {
        "status": "LOCKED_FOLD_AVERAGED_PAIRED_BOOTSTRAP",
        "experiment": "Wave 1A.1 corrected paired patient bootstrap",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "outer_fold_sha256": FOLD_SHA256, "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
        "primary_estimator": "Within each bootstrap draw, compute paired metric differences separately in each locked fold, then take the unweighted mean of the five fold-specific differences.",
        "secondary_estimator": "Raw pooled OOF metric difference on the same fold-stratified bootstrap draw.",
        "resampling": {"MSI": "stratified within each outer fold by endpoint class", "continuous_TMB": "stratified within each outer fold"},
        "metrics": {"MSI": ["AUROC"], "continuous_TMB": ["Pearson_r", "Spearman_rho", "RMSE_log1p"]},
        "comparisons": [f"R2P-MIL vs {name}" for name in COMPARATORS],
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "gpu_used": False, "manuscript_tex_modified": False,
        "interpretation": "Fold-averaged paired bootstrap is primary and matches the submitted manuscript estimator; pooled OOF is shown only as a secondary estimand.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(OUT_DIR / "protocol.json", protocol)
    write_json(OUT_DIR / "run_status.json", {"status": "RUNNING", "started_at_utc": protocol["locked_at_utc"]})
    try:
        frames_by_task = {}
        for task in ("msi_mantis", "tmb_continuous"):
            frames = {METHODS[tag]: read_prediction(task, tag) for tag in METHODS}
            for method, frame in frames.items():
                if len(frame) != 328 or set(frame["case_id"]) != set(folds.loc[folds["case_id"].isin(frame["case_id"]), "case_id"]):
                    raise ValueError(f"Unexpected patient coverage for {task}/{method}")
                fold_check = frame.merge(folds, on="case_id", suffixes=("", "_locked"), validate="one_to_one")
                if not np.array_equal(fold_check["fold"], fold_check["fold_locked"]):
                    raise ValueError(f"Locked fold mismatch for {task}/{method}")
                if task == "msi_mantis" and set(frame["truth"].astype(int).unique()) != {0, 1}:
                    raise ValueError(f"Invalid MSI classes for {method}")
                truth_column = "msi_mantis" if task == "msi_mantis" else "tmb_continuous"
                label_values = frame["case_id"].map(labels.set_index("case_id")[truth_column])
                if label_values.isna().any() or not np.allclose(frame["truth"], label_values, rtol=0, atol=1e-6):
                    raise ValueError(f"Prediction truth differs from the patient reference for {task}/{method}")
            frames_by_task[task] = frames

        rng = np.random.default_rng(SEED)
        all_summaries, all_fold_rows, all_draws = [], [], {}
        for task, frames in frames_by_task.items():
            summaries, fold_rows, draw_arrays = paired_task(task, frames, rng, folds[["case_id", "fold"]])
            all_summaries.extend(summaries)
            all_fold_rows.extend(fold_rows)
            all_draws.update(draw_arrays)
        pd.DataFrame(all_summaries).to_csv(OUT_DIR / "paired_bootstrap_summary.csv", index=False, float_format="%.10g")
        pd.DataFrame(all_fold_rows).to_csv(OUT_DIR / "fold_metrics.csv", index=False, float_format="%.10g")
        np.savez_compressed(OUT_DIR / "paired_delta_bootstrap_draws.npz", **all_draws)
        prediction_rows = []
        for task, frames in frames_by_task.items():
            for method, frame in frames.items():
                prediction_rows.extend(frame.to_dict("records"))
        pd.DataFrame(prediction_rows).to_csv(OUT_DIR / "paired_predictions.csv", index=False, float_format="%.12g")
        outputs = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                   if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "FOLD_AVERAGED_PAIRED_BOOTSTRAP_COMPLETE",
                   "n_patients_per_task": 328, "n_comparators": len(COMPARATORS),
                   "n_summary_rows": len(all_summaries), "n_fold_metric_rows": len(all_fold_rows),
                   "primary_estimator": "foldavg", "secondary_estimator": "pooled_oof",
                   "outputs_sha256": outputs}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {"status": summary["status"],
                   "completed_at_utc": datetime.now(timezone.utc).isoformat(), **summary})
        print(pd.DataFrame(all_summaries).to_string(index=False))
    except Exception as exc:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED_FOLD_AVERAGED_PAIRED_BOOTSTRAP",
                   "failed_at_utc": datetime.now(timezone.utc).isoformat(), "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
