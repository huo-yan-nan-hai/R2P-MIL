#!/usr/bin/env python3
"""W4-2 fold-local R2P pathway, region-grid, and loss-weight sensitivity runs."""
from __future__ import annotations

import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
SCRIPTS = PROJECT / "scripts/jbhi_resubmission"
OFFICIAL = PROJECT / "external_baselines/TANGLE_official_266a756"
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPRESSION = ROOT / "data/tcga_crc_multimodal_step1_20260707/rna_case_expression_hiseqv2_log2.tsv.gz"
GMT = ROOT / "resources/msigdb/h.all.v2023.2.Hs.symbols.gmt"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
CONFIGS = {
    "hallmark50": {"n_pathways": 50, "grid_size": 3584.0, "pathway_weight": 0.1,
                   "no_region_relpos": False, "pathway_set": "all_50_hallmarks"},
    "grid1792": {"n_pathways": 20, "grid_size": 1792.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "grid3584": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "grid7168": {"n_pathways": 20, "grid_size": 7168.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "pathway_weight_005": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.05,
                           "no_region_relpos": False, "pathway_set": "locked_20"},
    "pathway_weight_030": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.3,
                           "no_region_relpos": False, "pathway_set": "locked_20"},
    "without_region_relpos": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.1,
                               "no_region_relpos": True, "pathway_set": "locked_20"},
}
sys.path[:0] = [str(REVISION / "scripts"), str(ROOT), str(PROJECT / "scripts"),
                str(SCRIPTS), str(OFFICIAL)]
import torch  # noqa: E402
from torch import nn  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
import train_foldlocal_jbhi_models as base  # noqa: E402
import train_region_molecular_guided as regional  # noqa: E402
import prepare_tcga_multimodal_step2_hallmark_hvg as preprocessing  # noqa: E402
import run_w3_1_crossed_arch_schedule as w3  # noqa: E402
import run_w3_2_batch_sensitivity as w32  # noqa: E402
from gpu4_resource_gate import assert_gpu4_admission  # noqa: E402

ORIGINAL_BUILD = regional.build
ORIGINAL_PREPARE = regional.prepare_case_region
ORIGINAL_CONFIG = base.r2p_config
ORIGINAL_MODEL = base.R2PTaskModel
ORIGINAL_LOAD = w3.load_fold_inputs
ORIGINAL_PRETRAIN = w32.pretrain_batch_size
ACTIVE = None
EXPRESSION_FRAME = None
HALLMARK_SETS = None
PATHWAY_OOF = []
INFERENCE_COSTS = []
MODEL_COUNTS = {}
PINNED_TRANSFER_CHECK = None


def verify_pinned_transfer(device) -> dict:
    host = torch.arange(1024 * 1536, dtype=torch.float32).reshape(1024, 1536)
    reference = host.to(device=device, dtype=torch.float32)
    accelerated = host.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
    torch.cuda.synchronize(device)
    exact = torch.equal(reference, accelerated)
    del reference, accelerated, host
    if not exact:
        raise RuntimeError("Pinned/non-blocking transfer changed feature tensor values")
    return {"status": "PASS", "exact_tensor_equality": True,
            "probe_shape": [1024, 1536], "dtype": "float32"}


def feature_tensor_to_device(values, device):
    host = torch.from_numpy(values)
    if device.type == "cuda":
        if PINNED_TRANSFER_CHECK is None:
            raise RuntimeError("Pinned-transfer equivalence must pass before CUDA feature copies")
        return host.pin_memory().to(device=device, non_blocking=True)
    return host.to(device=device)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def custom_config(args):
    cfg = ORIGINAL_CONFIG(args)
    cfg.grid_size = float(ACTIVE["grid_size"])
    cfg.pathway_weight = float(ACTIVE["pathway_weight"])
    cfg.no_region_relpos = bool(ACTIVE["no_region_relpos"])
    return cfg


def build_configured(cfg, input_dim, n_pathways, gene_dim, device):
    return ORIGINAL_BUILD(cfg, input_dim, int(ACTIVE["n_pathways"]), gene_dim, device)


def prepare_case_region_cached(cache, case_id, grid_size, device, resample=None):
    if not hasattr(cache, "_local_grid_cache"):
        cache._local_grid_cache = {}
    x_np, coords_np, slide_np, pw_np = cache.get(case_id, resample=resample)
    region_id_np, n_regions, centers_np, region_slide_np = cache.get_regions(
        case_id, grid_size, resample=resample, coords=coords_np, slide_id=slide_np
    )
    if resample is None:
        resample = cache.resample_each_epoch
    key = (case_id, float(grid_size))
    if not resample and key in cache._local_grid_cache:
        local_np = cache._local_grid_cache[key]
    else:
        local_np = regional.local_grid_coords_by_slide(coords_np, slide_np, grid_size)
        if not resample:
            cache._local_grid_cache[key] = local_np
    return (feature_tensor_to_device(x_np, device), torch.from_numpy(region_id_np).to(device),
            n_regions, torch.from_numpy(centers_np).to(device),
            torch.from_numpy(region_slide_np).to(device), torch.from_numpy(local_np).to(device),
            coords_np, torch.from_numpy(pw_np).to(device) if pw_np is not None else None)


class ConfiguredR2PTaskModel(nn.Module):
    def __init__(self, args, pretrained, device):
        super().__init__()
        cfg = custom_config(args)
        self.trunk, _, _ = ORIGINAL_BUILD(cfg, 1536, int(ACTIVE["n_pathways"]), 1024, device)
        self.trunk.load_state_dict(pretrained["state_dict"], strict=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))
        self.grid_size = float(ACTIVE["grid_size"])

    def forward(self, values):
        raise RuntimeError("ConfiguredR2PTaskModel requires forward_case")

    def forward_case(self, features, case, device):
        x, region_id, n_regions, centers, slides, local, _, _ = prepare_case_region_cached(
            features.region_cache, case, self.grid_size, device, resample=False
        )
        output = self.trunk(x, region_id, n_regions, centers, slides, local)
        return self.head(output["embedding"]).reshape(())


def configured_regional_forward(model, cache, case, device):
    x, ids, count, centers, slides, local, _, _ = prepare_case_region_cached(
        cache, case, float(ACTIVE["grid_size"]), device, resample=False
    )
    return model(x, ids, count, centers, slides, local)


def get_hallmarks():
    global HALLMARK_SETS
    if HALLMARK_SETS is None:
        HALLMARK_SETS = preprocessing.read_gmt(GMT)
        if len(HALLMARK_SETS) != 50:
            raise RuntimeError(f"Expected 50 Hallmark gene sets, found {len(HALLMARK_SETS)}")
    return HALLMARK_SETS


def derive_50_targets(fold_manifest: dict) -> tuple[pd.DataFrame, dict[str, int]]:
    global EXPRESSION_FRAME
    if EXPRESSION_FRAME is None:
        EXPRESSION_FRAME = pd.read_csv(EXPRESSION, sep="\t", index_col=0).astype(float)
    train = list(map(str, fold_manifest["train_cases"]))
    expression = EXPRESSION_FRAME
    missing = set(fold_manifest["heldout_cases"]) - set(expression.index)
    if missing:
        raise RuntimeError(f"Raw RNA lacks locked held-out patients: {len(missing)}")
    mean = expression.loc[train].mean(axis=0)
    std = expression.loc[train].std(axis=0, ddof=0).replace(0, 1.0)
    z = (expression - mean) / std
    lookup = {str(gene).upper(): gene for gene in expression.columns}
    targets, coverage = {}, {}
    for name, members in get_hallmarks().items():
        columns = [lookup[g.upper()] for g in members if g.upper() in lookup]
        if not columns:
            raise RuntimeError(f"No measured genes for Hallmark pathway {name}")
        coverage[name] = len(columns)
        targets[name] = z.loc[:, columns].mean(axis=1)
    frame = pd.DataFrame(targets, index=expression.index)
    p_mean = frame.loc[train].mean(axis=0)
    p_std = frame.loc[train].std(axis=0, ddof=0).replace(0, 1.0)
    frame = (frame - p_mean) / p_std
    return frame, coverage


def load_fold_configured(fold: int):
    folds, fold_manifest, genes, locked20, manifest, master = ORIGINAL_LOAD(fold)
    if int(ACTIVE["n_pathways"]) == 20:
        return folds, fold_manifest, genes, locked20, manifest, master
    targets, coverage = derive_50_targets(fold_manifest)
    cases = folds.case_id.astype(str).tolist()
    targets = targets.loc[cases]
    if targets.shape != (344, 50) or not np.isfinite(targets.to_numpy()).all():
        raise RuntimeError(f"Invalid 50-Hallmark fold targets: {targets.shape}")
    fold_manifest["hallmark50_gene_coverage"] = coverage
    return folds, fold_manifest, genes, targets, manifest, master


def pathway_summary(truth: np.ndarray, pred: np.ndarray) -> dict:
    return {"pearson": float(pearsonr(truth, pred)[0]),
            "spearman": float(spearmanr(truth, pred)[0]),
            "rmse": float(np.sqrt(np.mean((truth - pred) ** 2)))}


def pretrain_and_export_pathways(*args, **kwargs):
    result = ORIGINAL_PRETRAIN(*args, **kwargs)
    batch_size, fold, fold_manifest, genes, targets, wsi_manifest, device, out, seed, protocol_id = args
    pretrained, pretrain_path, cache, model, gene_encoder = result
    heldout = list(map(str, fold_manifest["heldout_cases"]))
    names = targets.columns.tolist()
    rows, metric_rows, cost_rows = [], [], []
    model.eval()
    for case in heldout:
        start = time.perf_counter()
        x, region_id, n_regions, centers, slides, local, _, _ = prepare_case_region_cached(
            cache, case, float(ACTIVE["grid_size"]), device, resample=False
        )
        with torch.no_grad():
            prediction = model(x, region_id, n_regions, centers, slides, local)["pathway"].detach().cpu().numpy()
        elapsed = time.perf_counter() - start
        truth = targets.loc[case, names].to_numpy(np.float64)
        for j, pathway in enumerate(names):
            rows.append({"fold": fold, "case_id": case, "pathway": pathway,
                         "truth": float(truth[j]), "prediction": float(prediction[j])})
        n_slides = len(cache.paths[case])
        cost_rows.append({"fold": fold, "case_id": case, "n_slides": n_slides,
                          "elapsed_seconds_case_forward": elapsed,
                          "seconds_per_slide_amortized": elapsed / max(n_slides, 1)})
    pred_frame = pd.DataFrame(rows)
    for pathway, group in pred_frame.groupby("pathway", sort=False):
        metric_rows.append({"fold": fold, "pathway": pathway, "n_test": len(group),
                            **pathway_summary(group.truth.to_numpy(float),
                                              group.prediction.to_numpy(float))})
    pathway_dir = out / "pathway_oof"
    pathway_dir.mkdir(parents=True, exist_ok=True)
    pred_frame.to_csv(pathway_dir / f"fold{fold}_predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame(metric_rows).to_csv(pathway_dir / f"fold{fold}_metrics.csv", index=False,
                                     float_format="%.12g")
    pd.DataFrame(cost_rows).to_csv(pathway_dir / f"fold{fold}_inference_costs.csv", index=False,
                                   float_format="%.12g")
    model_count = sum(parameter.numel() for parameter in model.parameters())
    gene_count = sum(parameter.numel() for parameter in gene_encoder.parameters())
    MODEL_COUNTS[str(fold)] = {"region_encoder_parameters": model_count,
                               "rna_encoder_parameters": gene_count,
                               "joint_pretraining_parameters": model_count + gene_count}
    PATHWAY_OOF.append(pred_frame)
    INFERENCE_COSTS.extend(cost_rows)
    return result


def install_adapters() -> None:
    regional.build = build_configured
    regional.prepare_case_region = prepare_case_region_cached
    base.r2p_config = custom_config
    base.R2PTaskModel = ConfiguredR2PTaskModel
    w3.load_fold_inputs = load_fold_configured
    w3.regional_forward = configured_regional_forward
    w32.pretrain_batch_size = pretrain_and_export_pathways
    w32.cached_batch_backward = eager_batch_backward


def eager_batch_backward(cfg, model, gene_encoder, cache, cases, pathway_targets,
                         gene_targets, device) -> dict:
    loss, pathway_loss, align_loss, ortho = regional.compute_batch_loss(
        cfg, model, gene_encoder, cache, cases, pathway_targets, gene_targets,
        device, resample=False
    )
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite eager R2P loss")
    loss.backward()
    return {"loss": float(loss.detach().item()),
            "align_loss": float(align_loss.detach().item()),
            "pathway_loss": float(pathway_loss.detach().item()),
            "ortho": float(ortho.detach().item())}


def smoke_system_equivalence(device, seed: int) -> dict:
    folds, fold_manifest, genes, targets, wsi_manifest, _ = load_fold_configured(0)
    cases = list(fold_manifest["train_cases"][:2])
    cfg = custom_config(SimpleNamespace(seed=seed, r2p_variant="full"))
    cfg.batch_size = 2
    cache = regional.RegionFeatureCache(wsi_manifest, "uni2h", 0, seed,
                                        resample_each_epoch=False)
    if w32.cached_batch_backward is not eager_batch_backward:
        raise RuntimeError("W4-2 is not using the canonical eager training path")

    coordinate_checks = []
    transfer_checks = []
    for case in cases:
        x_np, coords_np, slide_np, _ = cache.get(case, resample=False)
        expected_local = regional.local_grid_coords_by_slide(
            coords_np, slide_np, float(ACTIVE["grid_size"])
        )
        prepared = prepare_case_region_cached(
            cache, case, float(ACTIVE["grid_size"]), device, resample=False
        )
        observed_local = prepared[5].detach().cpu().numpy()
        cached_local = cache._local_grid_cache[(case, float(ACTIVE["grid_size"]))]
        if not np.array_equal(expected_local, observed_local) or not np.array_equal(expected_local, cached_local):
            raise RuntimeError(f"W4-2 local-coordinate cache changed values for {case}")
        coordinate_checks.append({"case_id": case, "n_coordinates": int(expected_local.shape[0]),
                                  "exact_array_equality": True})

        reference = torch.from_numpy(x_np).to(device=device)
        accelerated = feature_tensor_to_device(x_np, device)
        torch.cuda.synchronize(device)
        exact_transfer = torch.equal(reference, accelerated)
        if not exact_transfer:
            raise RuntimeError(f"W4-2 pinned transfer changed feature values for {case}")
        transfer_checks.append({"case_id": case, "shape": list(x_np.shape),
                                "dtype": str(x_np.dtype), "exact_tensor_equality": True})
        del reference, accelerated, prepared

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, gene_encoder, _ = build_configured(
        cfg, 1536, int(ACTIVE["n_pathways"]), 1024, device
    )
    pathway_targets = torch.from_numpy(targets.loc[cases].to_numpy(np.float32)).to(device)
    gene_targets = torch.from_numpy(genes.loc[cases].to_numpy(np.float32)).to(device)
    training_metrics = w32.cached_batch_backward(
        cfg, model, gene_encoder, cache, cases, pathway_targets, gene_targets, device
    )
    gradients = [parameter.grad for module in (model, gene_encoder)
                 for parameter in module.parameters() if parameter.grad is not None]
    if not gradients or not all(bool(torch.isfinite(grad).all().item()) for grad in gradients):
        raise RuntimeError("W4-2 canonical eager smoke produced missing or non-finite gradients")
    torch.cuda.synchronize(device)
    return {
        "status": "PASS",
        "equivalence_scope": "exact input-value preservation for deterministic coordinate caching and pinned H2D transfer; one canonical eager loss/backward smoke",
        "n_cases": len(cases),
        "n_pathways": int(ACTIVE["n_pathways"]),
        "grid_size": float(ACTIVE["grid_size"]),
        "pathway_weight": float(ACTIVE["pathway_weight"]),
        "coordinate_checks": coordinate_checks,
        "feature_transfer_checks": transfer_checks,
        "canonical_eager_path": True,
        "training_metrics": training_metrics,
        "all_gradient_values_finite": True,
        "cross-run_gradient_bitwise_comparison": "not used: CUDA scatter/index reductions are nondeterministic at floating-point roundoff level",
    }


def run_batch_eager(batch_size: int, args, device, root_protocol: dict) -> dict:
    out = Path(args.out_root) / f"batch_{batch_size}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty batch output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {**root_protocol, "effective_batch_size": batch_size,
                "batching": "Full batches of the requested size; a final singleton is moved to the preceding batch so every InfoNCE batch has at least two cases.",
                "selection": "Minimum inner-validation joint R2P loss, patience 15, min_delta 1e-4.",
                "gradient_execution": "Canonical eager regional.compute_batch_loss; no per-case gradient cache or RNG replay."}
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out / "protocol.json", protocol)
    status = {"status": "running", "batch_size": batch_size,
              "protocol_id": protocol["protocol_id"], "completed_folds": [],
              "started_at_unix": time.time()}
    write_json(out / "run_status.json", status)
    all_metrics, all_predictions, all_retrieval = [], [], []
    try:
        for fold in range(5):
            folds, fold_manifest, genes, targets, wsi_manifest, master = w3.load_fold_inputs(fold)
            pretrained, pre_path, cache, model, gene_encoder = w32.pretrain_batch_size(
                batch_size, fold, fold_manifest, genes, targets, wsi_manifest,
                device, out, args.seed, protocol["protocol_id"]
            )
            heldout = folds.loc[folds.fold.eq(fold), "case_id"].astype(str).tolist()
            retrieval_rows, retrieval_metric_rows = w32.retrieval_metrics(
                model, gene_encoder, cache, genes, heldout, fold, batch_size, device
            )
            all_retrieval.extend(retrieval_rows)
            all_metrics.extend(retrieval_metric_rows)
            features = base.PatientFeatures(wsi_manifest)
            features.region_cache = cache
            for task_index, task in enumerate(("msi_mantis", "tmb_continuous")):
                metric_rows, prediction_frame = w32.finetune_task(
                    batch_size, fold, task, task_index, folds, master, features,
                    device, out, pretrained, pre_path, args.seed, protocol["protocol_id"]
                )
                all_metrics.extend(metric_rows)
                all_predictions.append(prediction_frame)
            status["completed_folds"].append(fold)
            status["completed_tasks"] = ["msi_mantis", "tmb_continuous"]
            w32.write_csv(pd.DataFrame(all_metrics), out / "metrics.csv")
            w32.write_csv(pd.concat(all_predictions, ignore_index=True), out / "predictions.csv")
            w32.write_csv(pd.DataFrame(all_retrieval), out / "retrieval_predictions.csv")
            write_json(out / "run_status.json", status)
            del model, gene_encoder, cache, features, pretrained
            torch.cuda.empty_cache()
            print(f"W4-2 eager B={batch_size}: completed fold {fold}/4", flush=True)
        metric_frame = pd.DataFrame(all_metrics)
        summary = w32.summarize(metric_frame)
        w32.write_csv(summary, out / "summary.csv")
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": int(sum(len(x) for x in all_predictions)),
                       "n_retrieval_rows": len(all_retrieval),
                       "n_metric_rows": len(metric_frame)})
        write_json(out / "run_status.json", status)
        write_json(out / "summary.json", {"status": "completed", "batch_size": batch_size,
                    "summary": json.loads(summary.to_json(orient="records")),
                    "protocol_id": protocol["protocol_id"],
                    "n_prediction_rows": status["n_prediction_rows"],
                    "n_retrieval_rows": status["n_retrieval_rows"]})
        hashes = w32.hash_tree(out)
        write_json(out / "integrity_audit.json", {"status": "W4_2_BATCH_OUTPUT_HASHED",
                    "batch_size": batch_size, "protocol_id": protocol["protocol_id"],
                    "n_artifacts": len(hashes), "artifact_sha256": hashes})
        return {"batch_size": batch_size, "status": "completed", "summary": summary}
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(),
                       "error": repr(exc), "traceback": traceback.format_exc()})
        write_json(out / "run_status.json", status)
        raise


def finalize_pathway_outputs(out: Path, seed: int) -> dict:
    if not PATHWAY_OOF:
        raise RuntimeError("No held-out pathway predictions were captured")
    predictions = pd.concat(PATHWAY_OOF, ignore_index=True)
    metrics = pd.concat([pd.read_csv(p) for p in sorted((out / "batch_4" / "pathway_oof").glob("fold*_metrics.csv"))],
                        ignore_index=True)
    predictions.to_csv(out / "batch_4" / "pathway_oof_predictions.csv", index=False, float_format="%.12g")
    metrics.to_csv(out / "batch_4" / "pathway_oof_metrics_by_fold.csv", index=False, float_format="%.12g")
    summaries = []
    for pathway, frame in metrics.groupby("pathway", sort=False):
        for metric in ("pearson", "spearman", "rmse"):
            values = frame[metric].to_numpy(float)
            summaries.append({"pathway": pathway, "metric": metric, "fold_mean": float(values.mean()),
                              "fold_sd": float(values.std(ddof=1)), "n_folds": len(values)})
    pd.DataFrame(summaries).to_csv(out / "batch_4" / "pathway_oof_summary.csv", index=False,
                                   float_format="%.12g")
    cross_rows = []
    names = predictions.pathway.drop_duplicates().tolist()
    for fold, frame in predictions.groupby("fold", sort=True):
        truth = frame.pivot(index="case_id", columns="pathway", values="truth").loc[:, names]
        pred = frame.pivot(index="case_id", columns="pathway", values="prediction").loc[:, names]
        corr = truth.corrwith(pred, axis=0)  # per-pathway diagonal is also in metrics.csv
        matrix = np.empty((len(names), len(names)), dtype=float)
        for i, true_name in enumerate(names):
            for j, pred_name in enumerate(names):
                matrix[i, j] = pearsonr(truth[true_name].to_numpy(float),
                                        pred[pred_name].to_numpy(float))[0]
                cross_rows.append({"fold": int(fold), "true_pathway": true_name,
                                   "predicted_pathway": pred_name, "pearson": matrix[i, j],
                                   "is_diagonal": true_name == pred_name})
        pd.DataFrame(matrix, index=names, columns=names).to_csv(
            out / "batch_4" / "pathway_oof" / f"fold{fold}_cross_pathway_pearson.csv",
            float_format="%.12g")
    cross = pd.DataFrame(cross_rows)
    cross.to_csv(out / "batch_4" / "pathway_oof_cross_specificity.csv", index=False,
                 float_format="%.12g")
    costs = pd.concat([pd.read_csv(p) for p in sorted((out / "batch_4" / "pathway_oof").glob("fold*_inference_costs.csv"))],
                      ignore_index=True)
    costs.to_csv(out / "batch_4" / "pathway_inference_costs.csv", index=False, float_format="%.12g")
    fold_diagonal = cross.loc[cross.is_diagonal].groupby("fold").pearson.mean()
    fold_off = cross.loc[~cross.is_diagonal].groupby("fold").pearson.mean()
    pathway_means = metrics.groupby("fold")["pearson"].mean()
    return {"n_pathways": len(names), "n_oof_patient_pathway_rows": len(predictions),
            "n_fold_metric_rows": len(metrics),
            "fold_mean_macro_pearson": float(pathway_means.mean()),
            "fold_sd_macro_pearson": float(pathway_means.std(ddof=1)),
            "fold_mean_cross_diagonal_pearson": float(fold_diagonal.mean()),
            "fold_mean_cross_offdiagonal_pearson": float(fold_off.mean()),
            "mean_seconds_per_slide_amortized": float(costs.seconds_per_slide_amortized.mean()),
            "parameter_counts_by_fold": MODEL_COUNTS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20260715)
    args = parser.parse_args()
    global ACTIVE, PINNED_TRANSFER_CHECK
    ACTIVE = dict(CONFIGS[args.config])
    if args.preflight:
        data = []
        for fold in range(5):
            folds, manifest, genes, targets, _, _ = load_fold_configured(fold)
            if sha256(STEP2 / "paired_5fold.csv") != FOLD_SHA256:
                raise RuntimeError("Locked five-fold hash mismatch")
            data.append({"fold": fold, "n_fold_cases": len(folds), "n_selected_genes": genes.shape[1],
                         "n_pathways": targets.shape[1], "target_rows": len(targets),
                         "train_n": len(manifest["train_cases"]),
                         "validation_n": len(manifest["validation_cases"]),
                         "heldout_n": len(manifest["heldout_cases"]),
                         "finite_targets": bool(np.isfinite(targets.to_numpy()).all()),
                         "pathway_gene_coverage": manifest.get("hallmark50_gene_coverage")})
        print(json.dumps({"status": "PASS", "config": ACTIVE, "outer_fold_sha256": FOLD_SHA256,
                          "folds": data}, indent=2), flush=True)
        return
    assert_gpu4_admission(GPU_UUID)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("W4-2 is restricted to CUDA_VISIBLE_DEVICES=4")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing fallback")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    if "RTX A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Visible GPU is not the approved RTX A6000")
    PINNED_TRANSFER_CHECK = verify_pinned_transfer(torch.device("cuda:0"))
    torch.cuda.empty_cache()
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite W4-2 output: {args.out_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    install_adapters()
    if args.smoke:
        report = smoke_system_equivalence(torch.device("cuda:0"), args.seed)
        report["pinned_transfer"] = PINNED_TRANSFER_CHECK
        write_json(args.out_root / "system_equivalence_smoke.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return

    protocol = {
        "experiment": "W4-2 fold-local R2P pathway/grid/loss sensitivity",
        "reviewer_items": ["R2-Minor #1", "R2-Minor #2"], "config_name": args.config,
        "configuration": ACTIVE, "seed": args.seed, "outer_fold_sha256": FOLD_SHA256,
        "downstream_tasks": ["msi_mantis", "tmb_continuous"], "pretraining_epochs": 40,
        "effective_batch_size": 4, "temperature": 0.1,
        "objective": "symmetric slide-RNA InfoNCE + fold-local pathway MSE + prototype orthogonality penalty",
        "pathway_target_fit_scope": "pretraining inner-training patients only",
        "pathway_standardization": "gene z-scores and pathway mean/std fit on pretraining inner-training patients only",
        "cached_coordinates": "deterministic local grid coordinates cached per patient/grid only when resampling is disabled",
        "feature_transfer": {**PINNED_TRANSFER_CHECK,
                             "path": "pinned host memory with non_blocking H2D; exact-value check precedes training"},
        "gradient_execution": "canonical eager regional.compute_batch_loss; gradient cache and RNG replay disabled",
        "math_or_rng_changed_by_cache": False,
        "source_hashes": {"this_script": sha256(Path(__file__)),
                          "w3_2_trainer": sha256(Path(w32.__file__)),
                          "foldlocal_trainer": sha256(Path(base.__file__)),
                          "region_model": sha256(Path(regional.__file__))},
        "gpu": {"physical_index": 4, "name": torch.cuda.get_device_name(0)},
        "cpu_threads": torch.get_num_threads(),
    }
    write_json(args.out_root / "protocol.json", protocol)
    status = {"status": "running", "config": args.config, "started_at_unix": time.time()}
    write_json(args.out_root / "run_status.json", status)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(0)
    try:
        run_args = SimpleNamespace(seed=args.seed, out_root=str(args.out_root))
        run_batch_eager(4, run_args, torch.device("cuda:0"), protocol)
        pathway_result = finalize_pathway_outputs(args.out_root, args.seed)
        elapsed = time.monotonic() - start
        result = {"status": "completed", "elapsed_seconds": elapsed,
                  "gpu_hours": elapsed / 3600.0,
                  "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                  "pathway_oof": pathway_result,
                  "downstream_summary": json.loads((args.out_root / "batch_4" / "summary.json").read_text()),
                  "protocol_sha256": sha256(args.out_root / "protocol.json")}
        write_json(args.out_root / "summary.json", result)
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "elapsed_seconds": elapsed, "gpu_hours": elapsed / 3600.0})
        write_json(args.out_root / "run_status.json", status)
        files = {str(path.relative_to(args.out_root)): sha256(path)
                 for path in sorted(args.out_root.rglob("*"))
                 if path.is_file() and path.name != "integrity_audit.json"}
        write_json(args.out_root / "integrity_audit.json", {"status": "CREATED",
                                                               "n_files": len(files),
                                                               "file_sha256": files})
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(), "error": repr(exc)})
        write_json(args.out_root / "run_status.json", status)
        raise


if __name__ == "__main__":
    main()
