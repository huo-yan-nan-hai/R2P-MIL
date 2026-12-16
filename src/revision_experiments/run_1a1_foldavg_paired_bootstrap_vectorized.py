#!/usr/bin/env python3
"""Vectorized fold-averaged paired bootstrap matching the submitted estimator."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import mean_squared_error, roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION = SCRIPT_DIR.parent
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
PREDICTION_DIR = EVIDENCE / "extension_verified" / "verified_extension" / "ablation_predictions"
FOLD_FILE = EVIDENCE / "patient_reference" / "paired_5fold.csv"
LABEL_FILE = EVIDENCE / "patient_reference" / "tcga_patient_labels_and_folds.csv"
OUT_DIR = REVISION / "wave1_local_stats" / "1A_1_paired_bootstrap_fold_averaged_vectorized"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
N_BOOTSTRAP = 10_000
SEED = 20261215
ALPHA = 0.05
METHODS = {
    "r2p_mil": "R2P-MIL", "wo_pathway_guidance": "w/o Pathway",
    "wo_global_guidance": "w/o Global", "wo_region_hierarchy": "w/o Region",
    "shuffled_rna": "Shuffled RNA", "wsi_only": "WSI-only",
}
COMPARATORS = [value for key, value in METHODS.items() if key != "r2p_mil"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
            raise ValueError(f"{path} lacks required TMB columns")
        frame = frame[["case_id", "fold", "y_true_log1p", "pred_log1p"]].rename(
            columns={"y_true_log1p": "truth", "pred_log1p": "prediction"})
    frame["case_id"] = frame["case_id"].astype(str).str.strip()
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["truth"] = pd.to_numeric(frame["truth"], errors="raise")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="raise")
    frame["method"] = METHODS[tag]
    if frame["case_id"].duplicated().any() or not np.isfinite(frame[["truth", "prediction"]].to_numpy()).all():
        raise ValueError(f"Duplicate or nonfinite predictions in {path}")
    return frame


def scalar_metrics(task: str, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if task == "msi_mantis":
        return {"AUROC": float(roc_auc_score(y, p))}
    return {"Pearson_r": float(np.corrcoef(y, p)[0, 1]),
            "Spearman_rho": float(spearmanr(y, p).statistic),
            "RMSE_log1p": float(mean_squared_error(y, p) ** 0.5)}


def batch_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
    return np.divide(np.sum(ac * bc, axis=1), denom, out=np.full(len(a), np.nan), where=denom > 0)


def batch_metrics(task: str, y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    if task == "msi_mantis":
        ranks = rankdata(p, axis=1, method="average")
        n_pos = int(y[0].sum())
        n_neg = int(y.shape[1] - n_pos)
        auc = (np.sum(ranks * y, axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        return {"AUROC": auc}
    y_rank = rankdata(y, axis=1, method="average")
    p_rank = rankdata(p, axis=1, method="average")
    return {"Pearson_r": batch_corr(y, p), "Spearman_rho": batch_corr(y_rank, p_rank),
            "RMSE_log1p": np.sqrt(np.mean((y - p) ** 2, axis=1))}


def make_fold_draws(joined: pd.DataFrame, task: str, rng: np.random.Generator) -> dict[int, np.ndarray]:
    truth = joined["truth"].to_numpy(dtype=float)
    draws = {}
    for fold, group in joined.groupby("fold", sort=True):
        positions = group.index.to_numpy(dtype=int)
        if task == "msi_mantis":
            pos = positions[truth[positions] == 1]
            neg = positions[truth[positions] == 0]
            if not len(pos) or not len(neg):
                raise ValueError(f"MSI fold {fold} lacks one class")
            pos_draws = rng.choice(pos, size=(N_BOOTSTRAP, len(pos)), replace=True)
            neg_draws = rng.choice(neg, size=(N_BOOTSTRAP, len(neg)), replace=True)
            draws[int(fold)] = np.concatenate([pos_draws, neg_draws], axis=1)
        else:
            draws[int(fold)] = rng.choice(positions, size=(N_BOOTSTRAP, len(positions)), replace=True)
    if set(draws) != set(range(5)):
        raise ValueError("Paired OOF predictions do not cover five folds")
    return draws


def validate_pair(task: str, r2p: pd.DataFrame, comp: pd.DataFrame, folds: pd.DataFrame,
                  labels: pd.DataFrame) -> pd.DataFrame:
    joined = r2p[["case_id", "fold", "truth", "prediction"]].merge(
        comp[["case_id", "fold", "truth", "prediction"]], on="case_id", how="inner",
        suffixes=("_r2p", "_comp"), validate="one_to_one")
    if len(joined) != 328 or set(joined["case_id"]) != set(r2p["case_id"]):
        raise ValueError(f"{task}: incomplete patient pairing for {comp['method'].iloc[0]}")
    if not np.array_equal(joined["fold_r2p"], joined["fold_comp"]):
        raise ValueError(f"{task}: folds differ between paired methods")
    if not np.allclose(joined["truth_r2p"], joined["truth_comp"], rtol=0, atol=1e-10):
        raise ValueError(f"{task}: paired truth labels differ")
    ref = joined[["case_id", "fold_r2p"]].merge(folds, on="case_id", validate="one_to_one")
    if not np.array_equal(ref["fold_r2p"].to_numpy(dtype=int), ref["fold"].to_numpy(dtype=int)):
        raise ValueError(f"{task}: predictions differ from the locked folds")
    label_column = "msi_mantis" if task == "msi_mantis" else "tmb_continuous"
    label_map = labels.set_index("case_id")[label_column]
    ref_truth = joined["case_id"].map(label_map)
    if ref_truth.isna().any() or not np.allclose(joined["truth_r2p"], ref_truth, rtol=0, atol=1e-6):
        raise ValueError(f"{task}: prediction truth differs from patient reference")
    joined = joined.reset_index(drop=True).rename(columns={"fold_r2p": "fold", "truth_r2p": "truth"})
    joined["r2p_prediction"] = joined.pop("prediction_r2p")
    joined["comp_prediction"] = joined.pop("prediction_comp")
    return joined


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite vectorized bootstrap output: {OUT_DIR}")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked fold manifest SHA-256 mismatch")
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    labels = pd.read_csv(LABEL_FILE, dtype={"case_id": str})
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    for col in ("msi_mantis", "tmb_continuous"):
        labels[col] = pd.to_numeric(labels[col], errors="coerce")
    paths = [FOLD_FILE, LABEL_FILE] + [PREDICTION_DIR / f"{task}_{tag}.csv"
                                      for task in ("msi_mantis", "tmb_continuous") for tag in METHODS]
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("Locked fold, label or ablation prediction input is missing")
    protocol = {"status": "LOCKED_FOLD_AVERAGED_PAIRED_BOOTSTRAP_VECTORIZED",
                "experiment": "Wave 1A.1 corrected paired patient bootstrap",
                "locked_at_utc": datetime.now(timezone.utc).isoformat(),
                "outer_fold_sha256": FOLD_SHA256, "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
                "primary_estimator": "Within every bootstrap draw, calculate paired metric differences separately in each locked fold, then take the unweighted mean of five fold-specific differences.",
                "secondary_estimator": "Raw pooled OOF metric difference on the same fold-stratified patient draw.",
                "resampling": {"MSI": "patient bootstrap stratified within each outer fold by endpoint class", "continuous_TMB": "patient bootstrap stratified within each outer fold"},
                "metrics": {"MSI": ["AUROC"], "continuous_TMB": ["Pearson_r", "Spearman_rho", "RMSE_log1p"]},
                "comparisons": [f"R2P-MIL vs {name}" for name in COMPARATORS],
                "input_sha256": {str(p): sha256(p) for p in paths}, "gpu_used": False,
                "implementation": "Vectorized patient-index bootstrap; same locked estimator, bootstrap count and seed as the interrupted direct-loop attempt.",
                "manuscript_tex_modified": False}
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": protocol["locked_at_utc"]})
    try:
        frame_by_task = {task: {METHODS[tag]: read_prediction(task, tag) for tag in METHODS}
                         for task in ("msi_mantis", "tmb_continuous")}
        rng = np.random.default_rng(SEED)
        summary_rows, fold_rows, draw_arrays, prediction_rows = [], [], {}, []
        for task, frames in frame_by_task.items():
            r2p = frames["R2P-MIL"]
            # Use one shared draw bank per task so every paired comparator sees the same resampled patients.
            reference_pair = validate_pair(task, r2p, frames[COMPARATORS[0]], folds, labels)
            fold_draws = make_fold_draws(reference_pair[["case_id", "fold", "truth"]], task, rng)
            joined_by_comparator = {comp: validate_pair(task, r2p, frames[comp], folds, labels) for comp in COMPARATORS}
            pooled_draw = np.concatenate([fold_draws[f] for f in range(5)], axis=1)
            for comparator, joined in joined_by_comparator.items():
                y_all = joined["truth"].to_numpy(dtype=float)
                r_all = joined["r2p_prediction"].to_numpy(dtype=float)
                c_all = joined["comp_prediction"].to_numpy(dtype=float)
                metric_names = list(scalar_metrics(task, y_all, r_all))
                fold_point_r, fold_point_c = {}, {}
                fold_delta_arrays = {metric: [] for metric in metric_names}
                pooled_r_parts, pooled_c_parts, pooled_y_parts = [], [], []
                for fold in range(5):
                    part = joined.loc[joined["fold"].eq(fold)]
                    y = part["truth"].to_numpy(float)
                    r = part["r2p_prediction"].to_numpy(float)
                    c = part["comp_prediction"].to_numpy(float)
                    mr, mc = scalar_metrics(task, y, r), scalar_metrics(task, y, c)
                    fold_point_r[fold], fold_point_c[fold] = mr, mc
                    fold_rows.extend({"task": task, "method": method, "comparator": comparator, "fold": fold,
                                      "n_test": len(y), "metric": metric, "value": value}
                                     for method, values in (("R2P-MIL", mr), (comparator, mc))
                                     for metric, value in values.items())
                    idx = fold_draws[fold]
                    yb, rb, cb = y_all[idx], r_all[idx], c_all[idx]
                    br, bc = batch_metrics(task, yb, rb), batch_metrics(task, yb, cb)
                    for metric in metric_names:
                        fold_delta_arrays[metric].append(br[metric] - bc[metric])
                    pooled_y_parts.append(yb)
                    pooled_r_parts.append(rb)
                    pooled_c_parts.append(cb)
                foldavg_draws = {metric: np.mean(np.stack(parts, axis=1), axis=1)
                                 for metric, parts in fold_delta_arrays.items()}
                yp = np.concatenate(pooled_y_parts, axis=1)
                rp = np.concatenate(pooled_r_parts, axis=1)
                cp = np.concatenate(pooled_c_parts, axis=1)
                pooled_r_metrics, pooled_c_metrics = batch_metrics(task, yp, rp), batch_metrics(task, yp, cp)
                pooled_deltas = {metric: pooled_r_metrics[metric] - pooled_c_metrics[metric] for metric in metric_names}
                point_fold_r = {m: float(np.mean([fold_point_r[f][m] for f in range(5)])) for m in metric_names}
                point_fold_c = {m: float(np.mean([fold_point_c[f][m] for f in range(5)])) for m in metric_names}
                point_pool_r, point_pool_c = scalar_metrics(task, y_all, r_all), scalar_metrics(task, y_all, c_all)
                for metric in metric_names:
                    fd = foldavg_draws[metric]
                    pdlt = pooled_deltas[metric]
                    if not np.isfinite(fd).all() or not np.isfinite(pdlt).all():
                        raise ValueError(f"Nonfinite bootstrap values: {task}/{comparator}/{metric}")
                    f_low, f_high = np.quantile(fd, [ALPHA / 2, 1 - ALPHA / 2])
                    p_low, p_high = np.quantile(pdlt, [ALPHA / 2, 1 - ALPHA / 2])
                    summary_rows.append({"task": task, "comparator": comparator, "metric": metric,
                                         "n_patients": len(joined), "n_folds": 5, "bootstrap_replicates": N_BOOTSTRAP,
                                         "foldavg_r2p": point_fold_r[metric], "foldavg_comparator": point_fold_c[metric],
                                         "foldavg_delta": point_fold_r[metric] - point_fold_c[metric],
                                         "foldavg_delta_ci95_low": float(f_low), "foldavg_delta_ci95_high": float(f_high),
                                         "foldavg_valid_replicates": int(N_BOOTSTRAP),
                                         "pooled_oof_r2p": point_pool_r[metric], "pooled_oof_comparator": point_pool_c[metric],
                                         "pooled_oof_delta": point_pool_r[metric] - point_pool_c[metric],
                                         "pooled_delta_ci95_low": float(p_low), "pooled_delta_ci95_high": float(p_high),
                                         "pooled_valid_replicates": int(N_BOOTSTRAP)})
                    key_base = f"{task}__{comparator.replace('/', '_').replace(' ', '_')}__{metric}"
                    draw_arrays[key_base + "__foldavg"] = fd
                    draw_arrays[key_base + "__pooled"] = pdlt
                for method, frame in (("R2P-MIL", frames["R2P-MIL"]), (comparator, frames[comparator])):
                    prediction_rows.extend({**row, "method": method, "task": task}
                                           for row in frame[["case_id", "fold", "truth", "prediction"]].to_dict("records"))

        pd.DataFrame(summary_rows).to_csv(OUT_DIR / "paired_bootstrap_summary.csv", index=False, float_format="%.10g")
        pd.DataFrame(fold_rows).drop_duplicates().to_csv(OUT_DIR / "fold_metrics.csv", index=False, float_format="%.10g")
        np.savez_compressed(OUT_DIR / "paired_delta_bootstrap_draws.npz", **draw_arrays)
        pd.DataFrame(prediction_rows).drop_duplicates(["task", "method", "case_id"]).to_csv(
            OUT_DIR / "paired_predictions.csv", index=False, float_format="%.12g")
        summary = {"status": "FOLD_AVERAGED_PAIRED_BOOTSTRAP_COMPLETE",
                   "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "n_summary_rows": len(summary_rows), "n_fold_metric_rows": len(pd.DataFrame(fold_rows).drop_duplicates()),
                   "n_bootstrap_draw_arrays": len(draw_arrays), "n_bootstrap": N_BOOTSTRAP,
                   "primary_estimator": protocol["primary_estimator"], "pooled_oof_is_secondary": True,
                   "output_sha256": {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                                     if p.is_file() and p.name not in {"summary.json", "run_status.json"}}}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "started_at_utc": protocol["locked_at_utc"],
                                 "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
        print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED_VECTORISED_FOLD_AVERAGED_BOOTSTRAP",
                                 "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                                 "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
