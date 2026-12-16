#!/usr/bin/env python
"""TCGA/CPTAC continuous-TMB subgroup, sensitivity, calibration, and plotting audit."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.stats import spearmanr, t as student_t


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_2_tmb_diagnostics"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
N_BOOTSTRAP = 5000
RANDOM_SEED = 20261215
ALPHA = 0.05
TCGA_METHODS = ["R2P-MIL", "TANGLE", "ABMIL", "WSI-only", "TITAN"]
CPTAC_METHODS = ["R2P-MIL", "TANGLE", "ABMIL", "WSI-only"]
COLORS = {"MSS": "#2878B5", "MSI-H": "#D55E00", "MSI-status-missing": "#777777"}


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


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if len(y) < 3:
        return {"Pearson_r": float("nan"), "Spearman_rho": float("nan"), "RMSE_log1p": float("nan"), "MAE_log1p": float("nan")}
    pearson = float(np.corrcoef(y, pred)[0, 1]) if np.std(y) and np.std(pred) else float("nan")
    rho = float(spearmanr(y, pred).statistic)
    return {
        "Pearson_r": pearson,
        "Spearman_rho": rho,
        "RMSE_log1p": float(np.sqrt(np.mean((pred - y) ** 2))),
        "MAE_log1p": float(np.mean(np.abs(pred - y))),
    }


def canonical_tcga_frame(method: str, path: Path, *, task_name: str | None = None, wsi: bool = False, titan: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    if titan:
        df = df.loc[df["task"].eq("continuous_tmb_log1p")].copy()
        out = df[["case_id", "fold", "y_true", "prediction"]].rename(columns={"y_true": "y_true_log1p", "prediction": "pred_log1p"})
    elif wsi:
        if {"y_true_log1p", "pred_log1p"}.issubset(df.columns):
            out = df[["case_id", "fold", "y_true_log1p", "pred_log1p"]].copy()
        else:
            out = df[["case_id", "fold", "y_true_log1p_tmb", "y_pred_log1p_tmb"]].rename(columns={"y_true_log1p_tmb": "y_true_log1p", "y_pred_log1p_tmb": "pred_log1p"})
    elif method == "R2P-MIL":
        out = df[["case_id", "fold", "y_true_log1p", "pred_log1p"]].copy()
    else:
        if task_name is not None and "task" in df.columns:
            df = df.loc[df["task"].eq(task_name)].copy()
        out = df[["case_id", "fold", "y_true_log1p", "pred_log1p"]].copy()
    out["case_id"] = out["case_id"].astype(str).str.strip()
    out["fold"] = pd.to_numeric(out["fold"], errors="raise").astype(int)
    out["y_true_log1p"] = pd.to_numeric(out["y_true_log1p"], errors="raise")
    out["pred_log1p"] = pd.to_numeric(out["pred_log1p"], errors="raise")
    out["method"] = method
    if out["case_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate patient OOF rows for {method}")
    if not np.isfinite(out[["y_true_log1p", "pred_log1p"]].to_numpy()).all():
        raise ValueError(f"{path}: non-finite values for {method}")
    return out


def load_tcga(inputs: dict[str, Path]) -> pd.DataFrame:
    frames = {
        "R2P-MIL": canonical_tcga_frame("R2P-MIL", inputs["tcga_r2p"]),
        "TANGLE": canonical_tcga_frame("TANGLE", inputs["tcga_tangle"], task_name="tmb_continuous_log1p"),
        "ABMIL": canonical_tcga_frame("ABMIL", inputs["tcga_abmil"], task_name="tmb_continuous_log1p"),
        "WSI-only": canonical_tcga_frame("WSI-only", inputs["tcga_wsi"], wsi=True),
        "TITAN": canonical_tcga_frame("TITAN", inputs["tcga_titan"], titan=True),
    }
    common_ids = set.intersection(*(set(frame["case_id"]) for frame in frames.values()))
    if not common_ids:
        raise ValueError("No common TCGA patients across the five methods")
    labels = pd.read_csv(inputs["tcga_labels"])
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels = labels[["case_id", "fold", "msi_mantis", "tmb_raw", "tmb_continuous"]].copy()
    labels = labels.rename(columns={"fold": "fold_label"})
    labels["fold_label"] = pd.to_numeric(labels["fold_label"], errors="raise").astype(int)
    for col in ["msi_mantis", "tmb_raw", "tmb_continuous"]:
        labels[col] = pd.to_numeric(labels[col], errors="coerce")
    if labels["case_id"].duplicated().any():
        raise ValueError("TCGA label table has duplicate case_id")
    fold_manifest = pd.read_csv(inputs["fold_manifest"])
    if sha256(inputs["fold_manifest"]).lower() != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked fold manifest SHA-256 mismatch")
    fold_manifest["case_id"] = fold_manifest["case_id"].astype(str).str.strip()
    fold_lookup = fold_manifest.set_index("case_id")["fold"]

    merged = None
    for method, frame in frames.items():
        frame = frame.loc[frame["case_id"].isin(common_ids)].copy()
        if not frame["case_id"].isin(fold_lookup.index).all():
            raise ValueError(f"{method}: OOF case absent from locked fold manifest")
        locked = frame["case_id"].map(fold_lookup).astype(int).to_numpy()
        if not np.array_equal(frame["fold"].to_numpy(), locked):
            raise ValueError(f"{method}: fold assignment differs from locked manifest")
        frame = frame.merge(labels, on="case_id", how="left", validate="one_to_one")
        if not np.array_equal(frame["fold"].to_numpy(), frame["fold_label"].to_numpy()):
            raise ValueError(f"{method}: fold assignment differs from patient label table")
        if frame["tmb_raw"].isna().any() or frame["tmb_continuous"].isna().any():
            raise ValueError(f"{method}: OOF patient lacks TCGA TMB labels")
        if not np.allclose(frame["y_true_log1p"], frame["tmb_continuous"], atol=1e-6, rtol=0):
            raise ValueError(f"{method}: OOF continuous-TMB truth does not match patient label table")
        if merged is None:
            merged = frame.rename(columns={"pred_log1p": method})
        else:
            merged = merged.merge(
                frame[["case_id", "fold", "pred_log1p"]].rename(columns={"fold": f"fold_{method}", "pred_log1p": method}),
                on="case_id",
                how="inner",
                validate="one_to_one",
            )
            if not np.array_equal(merged["fold"].to_numpy(), merged[f"fold_{method}"].to_numpy()):
                raise ValueError(f"TCGA fold mismatch after common-patient join: {method}")
    if merged is None:
        raise RuntimeError("TCGA data join produced no rows")
    merged = merged.drop(columns=[f"fold_{m}" for m in TCGA_METHODS[1:]])
    merged["cohort"] = "TCGA"
    merged["msi_status"] = merged["msi_mantis"].map({0.0: "MSS", 1.0: "MSI-H"}).fillna("MSI-status-missing")
    merged["y_true_log1p"] = merged["tmb_continuous"]
    return merged


def load_cptac(inputs: dict[str, Path]) -> pd.DataFrame:
    labels = pd.read_csv(inputs["cptac_labels"])
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels["tmb_raw"] = pd.to_numeric(labels["tmb_raw"], errors="raise")
    labels["tmb_continuous"] = pd.to_numeric(labels["tmb_continuous"], errors="raise")
    if not np.allclose(labels["tmb_continuous"], np.log1p(labels["tmb_raw"]), atol=1e-6, rtol=0):
        raise ValueError("CPTAC continuous-TMB labels do not equal log1p(raw TMB)")

    by_fold = pd.read_csv(inputs["cptac_tmb_predictions"])
    by_fold["patient_id"] = by_fold["patient_id"].astype(str).str.strip()
    by_fold["method"] = by_fold["method"].replace({"TANGLE-style": "TANGLE"})
    by_fold["fold"] = pd.to_numeric(by_fold["fold"], errors="raise").astype(int)
    by_fold["y_true_log1p"] = pd.to_numeric(by_fold["y_true_log1p"], errors="raise")
    by_fold["prediction_log1p"] = pd.to_numeric(by_fold["prediction_log1p"], errors="raise")
    rows = []
    for (method, patient_id), group in by_fold.groupby(["method", "patient_id"], sort=False):
        if len(group) != 5 or group["fold"].nunique() != 5:
            raise ValueError(f"CPTAC source ensemble expected five distinct folds for {method}/{patient_id}")
        if group["y_true_log1p"].max() - group["y_true_log1p"].min() > 1e-8:
            raise ValueError(f"CPTAC source-fold labels disagree for {method}/{patient_id}")
        rows.append({
            "case_id": patient_id,
            "method": method,
            "fold_count": 5,
            "y_true_log1p_prediction_file": float(group["y_true_log1p"].mean()),
            "pred_log1p": float(group["prediction_log1p"].mean()),
        })
    avg = pd.DataFrame(rows)
    if set(avg["method"].unique()) != set(CPTAC_METHODS):
        raise ValueError(f"Unexpected CPTAC method set: {sorted(avg['method'].unique())}")
    wide = avg.pivot(index="case_id", columns="method", values="pred_log1p").reset_index()
    truth = avg.groupby("case_id", as_index=False)["y_true_log1p_prediction_file"].first()
    wide = wide.merge(truth, on="case_id", validate="one_to_one")
    wide = wide.merge(labels, on="case_id", how="outer", validate="one_to_one", indicator=True)
    if not wide["_merge"].eq("both").all():
        raise ValueError(f"CPTAC prediction/label patient mismatch: {wide['_merge'].value_counts().to_dict()}")
    if not np.allclose(wide["y_true_log1p_prediction_file"], wide["tmb_continuous"], atol=1e-6, rtol=0):
        raise ValueError("CPTAC source-model prediction truth differs from patient label table")

    msi = pd.read_csv(inputs["cptac_msi_labels"])
    msi = msi.loc[msi["task"].eq("msi_mantis")].copy()
    msi["patient_id"] = msi["patient_id"].astype(str).str.strip()
    msi["y_true"] = pd.to_numeric(msi["y_true"], errors="raise")
    msi_counts = msi.groupby("patient_id")["y_true"].nunique()
    if (msi_counts > 1).any():
        raise ValueError("CPTAC MSI labels disagree across methods")
    msi_labels = msi.groupby("patient_id", as_index=False)["y_true"].first().rename(columns={"patient_id": "case_id", "y_true": "msi_mantis"})
    if msi_labels["case_id"].duplicated().any() or not set(msi_labels["case_id"]).issubset(set(wide["case_id"])):
        raise ValueError("CPTAC MSI label patients do not map uniquely to TMB cohort")
    wide = wide.merge(msi_labels, on="case_id", how="left", validate="one_to_one")
    wide["msi_status"] = wide["msi_mantis"].map({0.0: "MSS", 1.0: "MSI-H"}).fillna("MSI-status-missing")
    wide["y_true_log1p"] = wide["tmb_continuous"]
    wide["cohort"] = "CPTAC-COAD"
    wide["fold_count"] = 5
    wide = wide.drop(columns=["_merge"])
    return wide


def group_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "ALL": np.ones(len(df), dtype=bool),
        "MSS": df["msi_status"].eq("MSS").to_numpy(),
        "TMB<10": (df["tmb_raw"] < 10).to_numpy(),
        "MSI-H": df["msi_status"].eq("MSI-H").to_numpy(),
    }


def bootstrap_draws(strata: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    chunks = []
    for level in pd.unique(strata):
        idx = np.flatnonzero(strata == level)
        chunks.append(rng.choice(idx, size=(n_bootstrap, len(idx)), replace=True))
    return np.concatenate(chunks, axis=1)


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, draws: np.ndarray) -> dict[str, tuple[float, float, int]]:
    names = ["Pearson_r", "Spearman_rho", "RMSE_log1p", "MAE_log1p"]
    values = {name: [] for name in names}
    for idx in draws:
        m = metrics(y[idx], pred[idx])
        for name in names:
            if np.isfinite(m[name]):
                values[name].append(m[name])
    result = {}
    for name, xs in values.items():
        if len(xs) < int(N_BOOTSTRAP * 0.99):
            raise ValueError(f"Only {len(xs)}/{N_BOOTSTRAP} valid bootstrap replicates for {name}")
        lo, hi = np.quantile(np.asarray(xs), [ALPHA / 2, 1 - ALPHA / 2])
        result[name] = (float(lo), float(hi), len(xs))
    return result


def calc_group_metrics(df: pd.DataFrame, methods: list[str], rng: np.random.Generator) -> list[dict]:
    rows = []
    y_all = df["y_true_log1p"].to_numpy(dtype=float)
    for subgroup, mask in group_masks(df).items():
        sub = df.loc[mask].reset_index(drop=True)
        if len(sub) < 10:
            for method in methods:
                rows.append({"cohort": df["cohort"].iloc[0], "method": method, "subgroup": subgroup, "n": len(sub), "status": "insufficient_n"})
            continue
        y = sub["y_true_log1p"].to_numpy(dtype=float)
        strata = sub["msi_status"].astype(str).to_numpy()
        draws = bootstrap_draws(strata, N_BOOTSTRAP, rng)
        for method in methods:
            pred = sub[method].to_numpy(dtype=float)
            point = metrics(y, pred)
            ci = bootstrap_ci(y, pred, draws)
            for metric_name, estimate in point.items():
                lo, hi, n_valid = ci[metric_name]
                rows.append({
                    "cohort": df["cohort"].iloc[0],
                    "method": method,
                    "subgroup": subgroup,
                    "metric": metric_name,
                    "n": int(len(sub)),
                    "n_msi_h": int(sub["msi_status"].eq("MSI-H").sum()),
                    "n_mss": int(sub["msi_status"].eq("MSS").sum()),
                    "n_msi_unknown": int(sub["msi_status"].eq("MSI-status-missing").sum()),
                    "estimate": estimate,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "valid_bootstrap_replicates": n_valid,
                    "status": "ok",
                })
    return rows


def partial_regression(df: pd.DataFrame, methods: list[str]) -> list[dict]:
    known = df.loc[df["msi_mantis"].notna()].copy()
    y = known["y_true_log1p"].to_numpy(dtype=float)
    msi = known["msi_mantis"].to_numpy(dtype=float)
    rows = []
    covariates = sm.add_constant(pd.DataFrame({"msi_h": msi}))
    y_resid = sm.OLS(y, covariates).fit().resid
    dof = len(known) - 3
    for method in methods:
        pred = known[method].to_numpy(dtype=float)
        model = sm.OLS(y, sm.add_constant(pd.DataFrame({"predicted_log1p_tmb": pred, "msi_h": msi}))).fit()
        pred_resid = sm.OLS(pred, covariates).fit().resid
        partial_r = float(np.corrcoef(y_resid, pred_resid)[0, 1])
        t_stat = partial_r * np.sqrt(dof / max(1e-15, (1 - partial_r ** 2)))
        partial_p = float(2 * student_t.sf(abs(t_stat), dof))
        ci = model.conf_int().loc["predicted_log1p_tmb"]
        rows.append({
            "cohort": df["cohort"].iloc[0],
            "method": method,
            "n_complete_msi": int(len(known)),
            "partial_r_controlling_msi": partial_r,
            "partial_r_p_value": partial_p,
            "ols_slope_observed_on_predicted": float(model.params["predicted_log1p_tmb"]),
            "ols_slope_ci95_low": float(ci.iloc[0]),
            "ols_slope_ci95_high": float(ci.iloc[1]),
            "ols_slope_p_value": float(model.pvalues["predicted_log1p_tmb"]),
            "ols_intercept": float(model.params["const"]),
            "ols_r_squared": float(model.rsquared),
        })
    return rows


def sensitivities(df: pd.DataFrame, methods: list[str]) -> list[dict]:
    q95 = float(df["tmb_raw"].quantile(0.95))
    specs = {
        "all_patients": np.ones(len(df), dtype=bool),
        "exclude_TMB_gt_50": (df["tmb_raw"] <= 50).to_numpy(),
        "exclude_above_cohort_95th_percentile": (df["tmb_raw"] <= q95).to_numpy(),
    }
    rows = []
    for name, mask in specs.items():
        sub = df.loc[mask]
        y = sub["y_true_log1p"].to_numpy(dtype=float)
        for method in methods:
            m = metrics(y, sub[method].to_numpy(dtype=float))
            rows.append({
                "cohort": df["cohort"].iloc[0],
                "sensitivity": name,
                "method": method,
                "n": int(len(sub)),
                "n_excluded": int(len(df) - len(sub)),
                "tmb_gt_50_exclusion_threshold": 50.0,
                "cohort_tmb_95th_percentile_threshold": q95,
                **m,
            })
    return rows


def calibration(df: pd.DataFrame, methods: list[str]) -> list[dict]:
    y = df["y_true_log1p"].to_numpy(dtype=float)
    rows = []
    for method in methods:
        pred = df[method].to_numpy(dtype=float)
        fit = sm.OLS(y, sm.add_constant(pred)).fit()
        rows.append({
            "cohort": df["cohort"].iloc[0],
            "method": method,
            "n": int(len(df)),
            "calibration_intercept_observed_on_predicted": float(fit.params[0]),
            "calibration_slope_observed_on_predicted": float(fit.params[1]),
            "calibration_slope_p_value": float(fit.pvalues[1]),
            "mean_signed_error_prediction_minus_observed": float(np.mean(pred - y)),
            "rmse_log1p": float(np.sqrt(np.mean((pred - y) ** 2))),
            "mae_log1p": float(np.mean(np.abs(pred - y))),
        })
    return rows


def scatter_preview(df: pd.DataFrame, methods: list[str], output_path: Path) -> None:
    ncols = 2
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.2, 4.25 * nrows), squeeze=False)
    y = df["y_true_log1p"].to_numpy(dtype=float)
    lo = min(float(y.min()), float(min(df[m].min() for m in methods)))
    hi = max(float(y.max()), float(max(df[m].max() for m in methods)))
    pad = max(0.05, (hi - lo) * 0.04)
    lo, hi = lo - pad, hi + pad
    for ax, method in zip(axes.flat, methods):
        pred = df[method].to_numpy(dtype=float)
        for status in ["MSS", "MSI-H", "MSI-status-missing"]:
            mask = df["msi_status"].eq(status).to_numpy()
            if mask.any():
                ax.scatter(y[mask], pred[mask], s=24, alpha=0.78, color=COLORS[status], label=status, edgecolors="white", linewidths=0.25)
        ax.plot([lo, hi], [lo, hi], color="#666666", linestyle="--", linewidth=1)
        m = metrics(y, pred)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{method} | r={m['Pearson_r']:.3f}, rho={m['Spearman_rho']:.3f}", fontsize=11, pad=8)
        ax.set_xlabel("Observed log1p(TMB)")
        ax.set_ylabel("Predicted log1p(TMB)")
        ax.grid(color="#D9DEE3", linewidth=0.55, alpha=0.7)
        ax.set_aspect("equal", adjustable="box")
    for ax in axes.flat[len(methods):]:
        ax.remove()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(f"{df['cohort'].iloc[0]} continuous TMB: patient-level OOF / zero-shot predictions", y=1.035, fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT_DIR / "run_status.json"
    evidence = EVIDENCE_DIR
    inputs = {
        "tcga_labels": evidence / "patient_reference" / "tcga_patient_labels_and_folds.csv",
        "fold_manifest": evidence / "patient_reference" / "paired_5fold.csv",
        "tcga_r2p": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "r2p_continuous" / "tmb_continuous_oof_predictions.csv",
        "tcga_tangle": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "tangle_style" / "tangle_continuous_oof_predictions.csv",
        "tcga_abmil": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "abmil_continuous_matched" / "abmil_continuous_oof_predictions.csv",
        "tcga_wsi": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "wsi_only_continuous" / "tmb_continuous_oof_predictions.csv",
        "tcga_titan": evidence / "titan_public" / "evaluation_20261009" / "titan_oof_predictions.csv",
        "cptac_labels": evidence / "patient_reference" / "cptac_patient_labels.csv",
        "cptac_tmb_predictions": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "cptac_continuous_zero_shot" / "cptac_continuous_predictions_by_fold.csv",
        "cptac_tmb_protocol": evidence / "uni2h_snapshot" / "results" / "resubmission_uni2h_20260929" / "cptac_continuous_zero_shot" / "protocol.json",
        "cptac_msi_labels": evidence / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv",
        "titan_protocol": evidence / "titan_public" / "evaluation_20261009" / "protocol.json",
    }
    protocol = {
        "experiment": "Wave 1A.2 TCGA/CPTAC continuous-TMB diagnostics",
        "created_utc": now_utc(),
        "bootstrap_replicates": N_BOOTSTRAP,
        "random_seed": RANDOM_SEED,
        "confidence_interval": "percentile 95% patient bootstrap; stratified by MSI status where available",
        "subgroups": ["ALL", "MSS", "TMB<10", "MSI-H"],
        "metrics": ["Pearson_r", "Spearman_rho", "RMSE_log1p", "MAE_log1p"],
        "partial_association": "OLS and partial correlation controlling binary MSI status; descriptive only, no prediction fitting or calibration is applied",
        "extreme_value_sensitivity": "exclude raw TMB > 50 and separately exclude observations above the cohort-specific raw-TMB 95th percentile",
        "calibration": "descriptive observed-on-predicted regression on log1p(TMB); signed error is prediction minus observation",
        "external_protocol": "CPTAC predictions are the patient-level mean of five frozen TCGA source-fold models; no target-cohort fitting, calibration, selection, or thresholding",
        "methods": {"TCGA": TCGA_METHODS, "CPTAC-COAD": CPTAC_METHODS},
        "titan_external": "not available in the audited CPTAC evidence; intentionally not imputed or inferred",
        "fold_manifest_expected_sha256": EXPECTED_FOLD_SHA256,
        "input_sha256": {str(path): sha256(path) for path in inputs.values()},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "statsmodels": statsmodels.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
    }
    write_json(OUTPUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})
    try:
        tcga = load_tcga(inputs)
        cptac = load_cptac(inputs)
        tcga_methods = TCGA_METHODS
        cptac_methods = CPTAC_METHODS
        rng = np.random.default_rng(RANDOM_SEED)

        metric_rows = calc_group_metrics(tcga, tcga_methods, rng) + calc_group_metrics(cptac, cptac_methods, rng)
        partial_rows = partial_regression(tcga, tcga_methods) + partial_regression(cptac, cptac_methods)
        sensitivity_rows = sensitivities(tcga, tcga_methods) + sensitivities(cptac, cptac_methods)
        calibration_rows = calibration(tcga, tcga_methods) + calibration(cptac, cptac_methods)

        prediction_rows = []
        for df, methods in [(tcga, tcga_methods), (cptac, cptac_methods)]:
            for _, row in df.iterrows():
                for method in methods:
                    prediction_rows.append({
                        "cohort": row["cohort"],
                        "case_id": row["case_id"],
                        "fold": row.get("fold", np.nan),
                        "source_fold_models_averaged": row.get("fold_count", 1),
                        "method": method,
                        "tmb_raw": row["tmb_raw"],
                        "y_true_log1p": row["y_true_log1p"],
                        "pred_log1p": row[method],
                        "msi_mantis": row["msi_mantis"],
                        "msi_status": row["msi_status"],
                    })

        pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(partial_rows).to_csv(OUTPUT_DIR / "partial_correlation_regression.csv", index=False, float_format="%.10g")
        pd.DataFrame(sensitivity_rows).to_csv(OUTPUT_DIR / "extreme_value_sensitivity.csv", index=False, float_format="%.10g")
        pd.DataFrame(calibration_rows).to_csv(OUTPUT_DIR / "calibration.csv", index=False, float_format="%.10g")
        predictions = pd.DataFrame(prediction_rows)
        predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.10g")

        scatter_preview(tcga, tcga_methods, OUTPUT_DIR / "tcga_continuous_tmb_scatter_preview.png")
        scatter_preview(cptac, cptac_methods, OUTPUT_DIR / "cptac_continuous_tmb_scatter_preview.png")
        summary = {
            "experiment": protocol["experiment"],
            "completed_utc": now_utc(),
            "fold_manifest_sha256_verified": sha256(inputs["fold_manifest"]),
            "tcga_n_common_oof": int(len(tcga)),
            "tcga_methods": tcga_methods,
            "tcga_fold_counts": {str(k): int(v) for k, v in tcga["fold"].value_counts().sort_index().items()},
            "cptac_n": int(len(cptac)),
            "cptac_msi_known_n": int(cptac["msi_mantis"].notna().sum()),
            "cptac_msi_h_n": int(cptac["msi_mantis"].eq(1).sum()),
            "cptac_mss_n": int(cptac["msi_mantis"].eq(0).sum()),
            "cptac_msi_unknown_n": int(cptac["msi_mantis"].isna().sum()),
            "cptac_methods": cptac_methods,
            "metrics_rows": len(metric_rows),
            "partial_regression_rows": len(partial_rows),
            "sensitivity_rows": len(sensitivity_rows),
            "calibration_rows": len(calibration_rows),
            "prediction_rows": len(predictions),
            "cptac_external_claim_boundary": "Zero-shot source-model inference. Descriptive analyses use outcome labels only after predictions are fixed; no target-cohort fitting/calibration/model selection was performed.",
        }
        write_json(OUTPUT_DIR / "summary.json", summary)
        write_json(status_path, {
            "status": "completed",
            "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": ["protocol.json", "run_status.json", "metrics.csv", "predictions.csv", "partial_correlation_regression.csv", "extreme_value_sensitivity.csv", "calibration.csv", "tcga_continuous_tmb_scatter_preview.png", "cptac_continuous_tmb_scatter_preview.png", "summary.json"],
            "error": None,
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {"status": "failed", "failed_utc": now_utc(), "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
