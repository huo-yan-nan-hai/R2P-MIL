#!/usr/bin/env python
"""Export audited Fig. 3/4 support tables and compact previews; no model fitting."""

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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_7_figure_support"
FOLD_FILE = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
TMB_FILE = REVISION_DIR / "wave1_local_stats" / "1A_2_tmb_diagnostics" / "predictions.csv"
MSI_FILE = REVISION_DIR / "wave1_local_stats" / "1A_4_binary_metrics" / "predictions.csv"
TMB_METRICS_FILE = REVISION_DIR / "wave1_local_stats" / "1A_2_tmb_diagnostics" / "metrics.csv"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
METHODS = ["R2P-MIL", "TANGLE", "ABMIL", "WSI-only", "TITAN"]
METHOD_COLORS = {
    "R2P-MIL": "#E76F51",
    "TANGLE": "#2A9D8F",
    "ABMIL": "#D4A252",
    "WSI-only": "#0072B2",
    "TITAN": "#7B8794",
}
STATUS_COLORS = {"MSS": "#0072B2", "MSI-H": "#E76F51", "MSI-status-missing": "#9A9A9A"}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if sha256(FOLD_FILE) != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked outer-fold hash mismatch")
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    lookup = folds.set_index("case_id")["fold"]

    tmb = pd.read_csv(TMB_FILE, dtype={"case_id": str})
    tmb["case_id"] = tmb["case_id"].str.strip()
    tmb = tmb.loc[tmb["cohort"].eq("TCGA")].copy()
    if set(tmb["method"].unique()) != set(METHODS):
        raise ValueError("TMB figure data method set differs from the declared five methods")
    for method, group in tmb.groupby("method"):
        if group["case_id"].duplicated().any() or not np.array_equal(
            group["case_id"].map(lookup).to_numpy(dtype=int), group["fold"].to_numpy(dtype=int)
        ):
            raise ValueError(f"Invalid patient/fold keys in TMB figure source for {method}")
    if any(set(g["case_id"]) != set(tmb.loc[tmb["method"].eq(METHODS[0]), "case_id"]) for _, g in tmb.groupby("method")):
        raise ValueError("Methods do not share the same TCGA TMB patients")

    msi = pd.read_csv(MSI_FILE, dtype={"case_id": str})
    msi["case_id"] = msi["case_id"].str.strip()
    msi = msi.loc[msi["cohort"].eq("TCGA") & msi["task"].eq("msi_mantis")].copy()
    if set(msi["method"].unique()) != set(METHODS):
        raise ValueError("MSI ROC source method set differs from the declared five methods")
    for method, group in msi.groupby("method"):
        if group["case_id"].duplicated().any() or not np.array_equal(
            group["case_id"].map(lookup).to_numpy(dtype=int), group["fold"].to_numpy(dtype=int)
        ):
            raise ValueError(f"Invalid patient/fold keys in MSI figure source for {method}")
    if any(set(g["case_id"]) != set(msi.loc[msi["method"].eq(METHODS[0]), "case_id"]) for _, g in msi.groupby("method")):
        raise ValueError("Methods do not share the same TCGA MSI patients")
    return tmb, msi, folds


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUT_DIR / "run_status.json"
    protocol = {
        "experiment": "Wave 1A.7 Fig. 3/4 supporting data and preview export",
        "created_utc": now_utc(),
        "purpose": "Plotting and tabulation only; no fitting, calibration, threshold selection, or model selection",
        "figure3_source": "Wave 1A.2 matched TCGA continuous-TMB prediction family (R2P-MIL, TANGLE, ABMIL, WSI-only, TITAN)",
        "figure4_source": "Wave 1A.4 TCGA MSI raw pooled OOF predictions for the same five methods",
        "outer_fold_sha256_expected": EXPECTED_FOLD_SHA256,
        "input_sha256": {str(path): sha256(path) for path in [FOLD_FILE, TMB_FILE, MSI_FILE, TMB_METRICS_FILE]},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
        "interpretation_caveat": "Fig. 3 and Fig. 4 use separately verified task-specific OOF prediction families; do not combine their patient scores or infer a single shared run. Curves use pooled OOF predictions and are descriptive.",
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc()})

    try:
        tmb, msi, folds = validate_inputs()
        tmb.to_csv(OUT_DIR / "fig3_tmb_scatter_data.csv", index=False, float_format="%.8f")
        msi.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.8f")

        tmb_metrics = pd.read_csv(TMB_METRICS_FILE)
        tmb_metrics = tmb_metrics.loc[tmb_metrics["cohort"].eq("TCGA") & tmb_metrics["subgroup"].eq("ALL")]
        metric_rows = []
        for row in tmb_metrics.itertuples(index=False):
            label = str(row.metric).lower()
            if label not in {"pearson_r", "spearman_rho"}:
                continue
            metric_rows.append({"figure": "Fig3", "cohort": "TCGA", "task": "continuous_TMB", "method": row.method,
                                "n": int(row.n), "metric": label, "value": float(row.estimate), "source_summary": "pooled OOF"})
        roc_rows = []
        for method in METHODS:
            group = msi.loc[msi["method"].eq(method)].sort_values(["fold", "case_id"])
            y = group["y_true"].to_numpy(dtype=int)
            prob = group["probability"].to_numpy(dtype=float)
            fpr, tpr, thresholds = roc_curve(y, prob)
            for fpr_i, tpr_i, threshold in zip(fpr, tpr, thresholds):
                roc_rows.append({"method": method, "fpr": float(fpr_i), "tpr": float(tpr_i),
                                 "threshold": float(threshold) if np.isfinite(threshold) else None,
                                 "n": int(len(group)), "positive": int(y.sum()), "negative": int(len(y) - y.sum())})
            auc = float(roc_auc_score(y, prob))
            auprc = float(average_precision_score(y, prob))
            brier = float(brier_score_loss(y, prob))
            metric_rows.extend([
                {"figure": "Fig4", "cohort": "TCGA", "task": "MSI", "method": method, "n": int(len(group)), "metric": "pooled_oof_auroc", "value": auc, "source_summary": "raw pooled OOF"},
                {"figure": "Fig4", "cohort": "TCGA", "task": "MSI", "method": method, "n": int(len(group)), "metric": "pooled_oof_auprc", "value": auprc, "source_summary": "raw pooled OOF"},
                {"figure": "Fig4", "cohort": "TCGA", "task": "MSI", "method": method, "n": int(len(group)), "metric": "pooled_oof_brier", "value": brier, "source_summary": "raw pooled OOF"},
            ])
        roc_df = pd.DataFrame(roc_rows)
        roc_df.to_csv(OUT_DIR / "fig4_msi_roc_curve_data.csv", index=False, float_format="%.8f")
        metrics = pd.DataFrame(metric_rows)
        metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.8f")

        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        })
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), constrained_layout=True)
        for ax, method in zip(axes.flat, METHODS):
            group = tmb.loc[tmb["method"].eq(method)].copy()
            for status, status_group in group.groupby("msi_status", dropna=False):
                label = "MSI status missing" if pd.isna(status) else str(status)
                color = STATUS_COLORS.get(label, "#9A9A9A")
                ax.scatter(status_group["y_true_log1p"], status_group["pred_log1p"], s=16, alpha=0.76,
                           color=color, edgecolors="white", linewidths=0.25, label=label, rasterized=True)
            lower = float(min(group["y_true_log1p"].min(), group["pred_log1p"].min()))
            upper = float(max(group["y_true_log1p"].max(), group["pred_log1p"].max()))
            ax.plot([lower, upper], [lower, upper], color="#555555", lw=1.0, ls="--", zorder=0)
            model_metrics = tmb_metrics.loc[tmb_metrics["method"].eq(method)]
            if len(model_metrics):
                r = float(model_metrics.loc[model_metrics["metric"].eq("Pearson_r"), "estimate"].iloc[0])
                rho = float(model_metrics.loc[model_metrics["metric"].eq("Spearman_rho"), "estimate"].iloc[0])
                ax.set_title(f"{method}  (r={r:.2f}, ρ={rho:.2f})", color=METHOD_COLORS[method])
            else:
                ax.set_title(method, color=METHOD_COLORS[method])
            ax.set_xlabel("Observed log1p(TMB)")
            ax.set_ylabel("Predicted log1p(TMB)")
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")
        axes.flat[-1].axis("off")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.02), frameon=False, ncol=1)
        fig.suptitle("TCGA continuous TMB: patient-level OOF predictions", fontsize=12, fontweight="bold")
        fig.savefig(OUT_DIR / "fig3_tmb_scatter_preview.png")
        fig.savefig(OUT_DIR / "fig3_tmb_scatter_preview.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.2, 4.5), constrained_layout=True)
        for method in METHODS:
            group = roc_df.loc[roc_df["method"].eq(method)]
            auc = float(metrics.loc[(metrics["task"].eq("MSI")) & (metrics["method"].eq(method)) & (metrics["metric"].eq("pooled_oof_auroc")), "value"].iloc[0])
            ax.plot(group["fpr"], group["tpr"], color=METHOD_COLORS[method], lw=2.0 if method == "R2P-MIL" else 1.5,
                    label=f"{method} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#777777", lw=1.0, ls="--", label="Chance")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False-positive rate", ylabel="True-positive rate",
               title="TCGA MSI: raw pooled OOF ROC")
        ax.legend(loc="lower right", frameon=False)
        fig.savefig(OUT_DIR / "fig4_msi_roc_preview.png")
        fig.savefig(OUT_DIR / "fig4_msi_roc_preview.pdf")
        plt.close(fig)

        summary = {
            "status": "completed",
            "fold_manifest_n": int(len(folds)),
            "fig3_patients_per_method": {method: int(tmb.loc[tmb["method"].eq(method), "case_id"].nunique()) for method in METHODS},
            "fig4_patients_per_method": {method: int(msi.loc[msi["method"].eq(method), "case_id"].nunique()) for method in METHODS},
            "fig3_preview": "Fig. 3 support only; methods share patient set and use MSI-H/MSS coloring",
            "fig4_preview": "Fig. 4 support only; raw pooled OOF ROC, no calibration or threshold tuning",
            "n_roc_points": int(len(roc_df)),
            "warning": "Figure support sources are task-specific OOF families and must not be interpreted as a single shared score run.",
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": "completed", "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
                                 "completed_utc": now_utc(), "outputs": ["protocol.json", "run_status.json", "metrics.csv",
                                 "predictions.csv", "fig3_tmb_scatter_data.csv", "fig4_msi_roc_curve_data.csv", "summary.json",
                                 "fig3_tmb_scatter_preview.png", "fig3_tmb_scatter_preview.pdf", "fig4_msi_roc_preview.png", "fig4_msi_roc_preview.pdf"]})
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {"status": "failed", "updated_utc": now_utc(), "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
