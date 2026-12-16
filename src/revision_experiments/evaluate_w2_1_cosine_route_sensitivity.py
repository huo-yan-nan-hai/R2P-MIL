#!/usr/bin/env python3
"""Join label-free W2-1 routes to locked held-out Hallmark and clinical targets."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
REVISION = HERE.parent
PAPER = REVISION.parent
INFERENCE = REVISION / "wave2_zero_shot" / "W2_1_cosine_route_sensitivity"
HALLMARK_REFERENCE = REVISION / "wave1_local_stats" / "1A_6_hallmark_specificity" / "predictions.csv"
LABEL_FILE = PAPER / "evidence" / "uni2h_snapshot" / "locked_patient_labels.csv"
FOLD_FILE = PAPER / "evidence" / "patient_reference" / "paired_5fold.csv"
BASELINE_ROUTING = REVISION / "wave1_zero_shot" / "1B_6_routing_diagnostics" / "routing_pathway_fold_metrics.csv"
BASELINE_HALLMARK = REVISION / "wave1_local_stats" / "1A_6_hallmark_specificity" / "predictions.csv"
OUT_DIR = REVISION / "wave2_local_stats" / "w2_1_cosine_route_sensitivity_retry_20261215"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
ROUTES = ("learned_dot", "cosine_tau_0.1", "cosine_tau_0.2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    value = pearsonr(x, y).statistic if kind == "pearson" else spearmanr(x, y).statistic
    return float(value)


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite W2-1 evaluator output: {OUT_DIR}")
    required = [INFERENCE / "protocol.json", INFERENCE / "summary.json", INFERENCE / "run_status.json",
                INFERENCE / "routing_patient_fold_metrics.csv", INFERENCE / "routing_pathway_fold_metrics.csv",
                HALLMARK_REFERENCE, LABEL_FILE, FOLD_FILE, BASELINE_ROUTING, BASELINE_HALLMARK]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("W2-1 inference or locked evaluation inputs are incomplete")
    inference_protocol = json.loads((INFERENCE / "protocol.json").read_text(encoding="utf-8"))
    inference_summary = json.loads((INFERENCE / "summary.json").read_text(encoding="utf-8"))
    inference_status = json.loads((INFERENCE / "run_status.json").read_text(encoding="utf-8"))
    if inference_summary.get("status") != "W2_1_COSINE_ROUTE_INFERENCE_COMPLETE" or inference_status.get("status") != inference_summary["status"]:
        raise ValueError("Label-free inference is not complete")
    if inference_status.get("target_rna_read") is not False or inference_status.get("outcome_labels_read") is not False:
        raise ValueError("Inference status indicates protected targets were read")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked patient fold file hash changed")
    for name, expected in inference_summary.get("output_sha256", {}).items():
        path = INFERENCE / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Inference output hash mismatch: {name}")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol = {"status": "LOCKED_BEFORE_TARGET_JOIN", "locked_at_utc": datetime.now(timezone.utc).isoformat(),
                "analysis": "Held-out route/readout recovery and outcome associations for post-hoc routing sensitivity",
                "inference_protocol_sha256": sha256(INFERENCE / "protocol.json"),
                "inference_status_sha256": sha256(INFERENCE / "run_status.json"),
                "hallmark_reference_sha256": sha256(HALLMARK_REFERENCE),
                "label_file_sha256": sha256(LABEL_FILE), "fold_file_sha256": sha256(FOLD_FILE),
                "metrics": "Fold-wise per-pathway Pearson/Spearman/RMSE for Hallmark targets; per-pathway AUROC/AUPRC for MSI; per-pathway Pearson/Spearman for log1p TMB.",
                "aggregation": "Within each fold, macro-average across the fixed 20 pathways; then report unweighted five-fold mean and sample SD.",
                "no_probe_fitting": True, "no_outcome_guided_route_selection": True,
                "claim_boundary": "Associations of frozen pathway readouts with held-out targets; not a fitted downstream classifier or spatial pathway validation.",
                "HEST": "Excluded from Project II per project scope."}
    write_json(OUT_DIR / "protocol.json", protocol)
    write_json(OUT_DIR / "run_status.json", {"status": "TARGET_EVALUATION_RUNNING", "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
        labels = pd.read_csv(LABEL_FILE, dtype={"case_id": str},
                             usecols=["case_id", "fold", "msi_mantis_label", "tmb_continuous_tmb_nonsynonymous"])
        if len(folds) != 344 or len(labels) != 344 or labels["case_id"].duplicated().any():
            raise ValueError("Locked fold/clinical reference is not 344 unique patients")
        labels = folds[["case_id", "fold"]].merge(labels, on="case_id", how="left", validate="one_to_one", suffixes=("_fold", "_label"))
        if not labels["fold_fold"].astype(int).equals(labels["fold_label"].astype(int)):
            raise ValueError("Clinical label reference fold differs from locked fold file")
        labels["fold"] = labels["fold_fold"].astype(int)
        labels["msi"] = pd.to_numeric(labels["msi_mantis_label"], errors="coerce")
        labels["tmb_log1p"] = np.log1p(pd.to_numeric(labels["tmb_continuous_tmb_nonsynonymous"], errors="coerce"))
        if not set(labels["msi"].dropna().astype(int).unique()).issubset({0, 1}):
            raise ValueError("MSI Mantis reference is not binary")

        route_patient = pd.read_csv(INFERENCE / "routing_patient_fold_metrics.csv", dtype={"case_id": str})
        pathway = pd.read_csv(INFERENCE / "routing_pathway_fold_metrics.csv", dtype={"case_id": str})
        if len(route_patient) != 344 * len(ROUTES) or len(pathway) != 344 * 20 * len(ROUTES):
            raise ValueError("W2-1 inference coverage differs from expected patient/pathway counts")
        if set(route_patient["route_variant"]) != set(ROUTES) or set(pathway["route_variant"]) != set(ROUTES):
            raise ValueError("Unexpected route variants in inference output")
        if route_patient.duplicated(["case_id", "fold", "route_variant"]).any() or pathway.duplicated(["case_id", "fold", "pathway", "route_variant"]).any():
            raise ValueError("Duplicate patient/pathway/route keys")

        baseline = pathway.loc[pathway["route_variant"].eq("learned_dot")].copy()
        old_route = pd.read_csv(BASELINE_ROUTING, dtype={"case_id": str})
        old_route = old_route.loc[old_route["cohort"].eq("TCGA")]
        comparison = baseline.merge(old_route, on=["case_id", "fold", "pathway"], suffixes=("_new", "_old"), validate="one_to_one")
        compare_metrics = ["pathway_readout", "normalized_region_entropy", "effective_regions", "top_region_mass"]
        baseline_checks = []
        for metric in compare_metrics:
            new_values = comparison[f"{metric}_new"].to_numpy(dtype=float)
            old_values = comparison[f"{metric}_old"].to_numpy(dtype=float)
            delta = new_values - old_values
            baseline_checks.append({"source": "W1B6", "metric": metric, "n": len(delta),
                                    "max_abs_difference": float(np.max(np.abs(delta))),
                                    "allclose_at_2e-5": bool(np.allclose(new_values, old_values, atol=2e-5, rtol=2e-5))})
        old_hallmark = pd.read_csv(BASELINE_HALLMARK, dtype={"case_id": str})
        old_hallmark = old_hallmark[["fold", "case_id", "pathway", "prediction"]]
        check_hallmark = baseline.merge(old_hallmark, on=["fold", "case_id", "pathway"], suffixes=("_new", "_old"), validate="one_to_one")
        new_values = check_hallmark["pathway_readout"].to_numpy(dtype=float)
        old_values = check_hallmark["prediction"].to_numpy(dtype=float)
        d = new_values - old_values
        baseline_checks.append({"source": "W1A6", "metric": "pathway_readout", "n": len(d),
                                "max_abs_difference": float(np.max(np.abs(d))),
                                "allclose_at_2e-5": bool(np.allclose(new_values, old_values, atol=2e-5, rtol=2e-5))})
        if not all(row["allclose_at_2e-5"] for row in baseline_checks):
            raise ValueError("Learned-dot baseline did not reproduce prior routing/Hallmark outputs")

        hallmark = pd.read_csv(HALLMARK_REFERENCE, dtype={"case_id": str})
        hallmark = hallmark[["fold", "case_id", "pathway", "y_true"]]
        if hallmark.duplicated(["fold", "case_id", "pathway"]).any():
            raise ValueError("Duplicate Hallmark target keys")
        path_eval = pathway.merge(hallmark, on=["fold", "case_id", "pathway"], validate="many_to_one")
        path_eval = path_eval.merge(labels[["case_id", "fold", "msi", "tmb_log1p"]],
                                    on=["case_id", "fold"], validate="many_to_one")

        hallmark_rows, outcome_rows = [], []
        for (route, fold, hallmark_name), group in path_eval.groupby(["route_variant", "fold", "pathway"], sort=False):
            y = group["y_true"].to_numpy(dtype=float)
            p = group["pathway_readout"].to_numpy(dtype=float)
            hallmark_rows.append({"route_variant": route, "fold": int(fold), "pathway": hallmark_name,
                                  "n": len(group), "pearson_r": corr(p, y, "pearson"),
                                  "spearman_rho": corr(p, y, "spearman"),
                                  "rmse": float(np.sqrt(np.mean((p - y) ** 2)))})
            for endpoint in ("msi", "tmb_log1p"):
                valid = group[endpoint].notna().to_numpy()
                y_endpoint = group.loc[valid, endpoint].to_numpy(dtype=float)
                p_endpoint = group.loc[valid, "pathway_readout"].to_numpy(dtype=float)
                row = {"route_variant": route, "fold": int(fold), "pathway": hallmark_name,
                       "endpoint": endpoint, "n": len(y_endpoint)}
                if endpoint == "msi" and len(np.unique(y_endpoint)) == 2:
                    row["auroc"] = float(roc_auc_score(y_endpoint.astype(int), p_endpoint))
                    row["auprc"] = float(average_precision_score(y_endpoint.astype(int), p_endpoint))
                    row["pearson_r"] = corr(p_endpoint, y_endpoint, "pearson")
                elif endpoint == "tmb_log1p":
                    row["pearson_r"] = corr(p_endpoint, y_endpoint, "pearson")
                    row["spearman_rho"] = corr(p_endpoint, y_endpoint, "spearman")
                outcome_rows.append(row)

        hallmark_metric = pd.DataFrame(hallmark_rows)
        outcome_metric = pd.DataFrame(outcome_rows)
        h_fold = hallmark_metric.groupby(["route_variant", "fold"], sort=False)[["pearson_r", "spearman_rho", "rmse"]].mean().reset_index()
        h_summary = h_fold.groupby("route_variant", sort=False).agg(
            **{f"{col}_five_fold_mean": (col, "mean") for col in ("pearson_r", "spearman_rho", "rmse")},
            **{f"{col}_five_fold_sd": (col, "std") for col in ("pearson_r", "spearman_rho", "rmse")}).reset_index()
        o_fold = outcome_metric.groupby(["route_variant", "fold", "endpoint"], sort=False).mean(numeric_only=True).reset_index()
        o_rows = []
        for (route, endpoint), group in o_fold.groupby(["route_variant", "endpoint"], sort=False):
            row = {"route_variant": route, "endpoint": endpoint, "n_folds": int(group["fold"].nunique())}
            for col in ("auroc", "auprc", "pearson_r", "spearman_rho"):
                if col in group and group[col].notna().any():
                    row[f"{col}_five_fold_mean"] = float(group[col].mean())
                    row[f"{col}_five_fold_sd"] = float(group[col].std(ddof=1))
            o_rows.append(row)
        route_fold = route_patient.groupby(["route_variant", "fold"], sort=False)[
            ["mean_normalized_region_entropy", "mean_effective_regions", "mean_top_region_mass", "mean_pairwise_pathway_js"]
        ].mean().reset_index()
        route_summary = route_fold.groupby("route_variant", sort=False).agg(
            **{f"{col}_five_fold_mean": (col, "mean") for col in route_fold.columns if col not in {"route_variant", "fold"}},
            **{f"{col}_five_fold_sd": (col, "std") for col in route_fold.columns if col not in {"route_variant", "fold"}}).reset_index()

        pd.DataFrame(baseline_checks).to_csv(OUT_DIR / "baseline_reproduction_checks.csv", index=False)
        hallmark_metric.to_csv(OUT_DIR / "hallmark_recovery_by_fold_pathway.csv", index=False, float_format="%.12g")
        h_summary.to_csv(OUT_DIR / "hallmark_recovery_summary.csv", index=False, float_format="%.12g")
        outcome_metric.to_csv(OUT_DIR / "pathway_outcome_associations_by_fold.csv", index=False, float_format="%.12g")
        pd.DataFrame(o_rows).to_csv(OUT_DIR / "pathway_outcome_association_summary.csv", index=False, float_format="%.12g")
        route_summary.to_csv(OUT_DIR / "routing_entropy_js_summary.csv", index=False, float_format="%.12g")
        output_hashes = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                         if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_1_COSINE_ROUTE_EVALUATION_COMPLETE", "n_route_cases": len(route_patient),
                   "n_pathway_rows": len(pathway), "n_hallmark_metrics": len(hallmark_metric),
                   "n_outcome_association_rows": len(outcome_metric),
                   "baseline_reproduction_checks_passed": all(row["allclose_at_2e-5"] for row in baseline_checks),
                   "hallmark_recovery_summary": h_summary.to_dict(orient="records"),
                   "outcome_association_summary": o_rows, "routing_summary": route_summary.to_dict(orient="records"),
                   "output_sha256": output_hashes}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {"status": summary["status"],
                                                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                                  "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                                  "output_sha256": output_hashes})
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    except Exception as exc:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                                                  "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
        raise


if __name__ == "__main__":
    main()
