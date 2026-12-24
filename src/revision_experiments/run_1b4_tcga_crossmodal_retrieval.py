#!/usr/bin/env python3
"""Frozen cross-modal retrieval on each locked TCGA held-out fold."""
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
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
FEATURE_DIR = ROOT / "wsi_features/TCGA_CRC_UNI2H_20x224"
FOLD_LOCAL = ROOT / "results/jbhi_resubmission/fold_local_rna"
RESULTS = ROOT / "results/jbhi_resubmission"
FOLD_FILE = STEP2 / "paired_5fold.csv"
FEATURE_MANIFEST = STEP2 / "paired_wsi_rna_case_manifest.csv"
OUT_DIR = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_4_tcga_crossmodal_retrieval"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
SEED = 20261214
TANGLE_TEST_VIEWS = 5
METHODS = {
    "R2P-MIL": {"folder": "r2p_foldlocal", "kind": "r2p", "variant": "full", "protocol_method": "r2p"},
    "w/o Pathway": {"folder": "ablations/no_pathway", "kind": "r2p", "variant": "no_pathway", "protocol_method": "no_pathway"},
    "TANGLE": {"folder": "tangle_official_foldlocal", "kind": "tangle", "variant": "full", "protocol_method": "tangle_official"},
    "Shuffled RNA": {"folder": "ablations/shuffled_rna", "kind": "r2p", "variant": "full", "protocol_method": "shuffled_rna"},
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def imports():
    sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT), str(ROOT)]
    import train_foldlocal_jbhi_models as trainer
    return trainer


def load_inputs(trainer):
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked outer-fold file hash changed")
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    if len(folds) != 344 or folds["case_id"].duplicated().any() or set(folds["fold"].astype(int)) != set(range(5)):
        raise ValueError("Unexpected locked patient fold coverage")
    feature_manifest = pd.read_csv(FEATURE_MANIFEST, usecols=["case_id", "uni2h_feature_h5s"],
                                   dtype={"case_id": str, "uni2h_feature_h5s": str})
    if len(feature_manifest) != 344 or feature_manifest["case_id"].duplicated().any():
        raise ValueError("Feature manifest is not one row per paired case")
    if set(feature_manifest["case_id"]) != set(folds["case_id"]):
        raise ValueError("Feature manifest and locked fold cases do not match")

    feature_contracts = {}
    slide_paths = set()
    for row in feature_manifest.itertuples(index=False):
        paths = [Path(path) for path in str(row.uni2h_feature_h5s).split(";") if path]
        if not paths:
            raise FileNotFoundError(f"No UNI2-h feature path for {row.case_id}")
        for path in paths:
            if not path.is_file() or path.parent.resolve() != FEATURE_DIR.resolve():
                raise FileNotFoundError(f"Missing or out-of-scope UNI2-h feature: {path}")
            slide_paths.add(str(path))
            with h5py.File(path, "r") as handle:
                if "features" not in handle or "coords" not in handle:
                    raise ValueError(f"Missing features/coords datasets: {path}")
                shape = tuple(handle["features"].shape)
                coord_shape = tuple(handle["coords"].shape)
                if len(shape) != 2 or shape[1] != 1536 or coord_shape != (shape[0], 2) or shape[0] < 1:
                    raise ValueError(f"Invalid UNI2-h HDF5 contract: {path}: {shape}/{coord_shape}")
                feature_contracts[str(path)] = {"n_patches": int(shape[0]), "feature_dim": int(shape[1]),
                                                "feature_dtype": str(handle["features"].dtype)}
    if not slide_paths:
        raise ValueError("No UNI2-h feature files found")

    fold_data, source_assets = {}, {}
    case_set = set(folds["case_id"])
    for fold in range(5):
        heldout = sorted(folds.loc[folds["fold"].astype(int) == fold, "case_id"].astype(str).tolist())
        rna_dir = FOLD_LOCAL / f"fold{fold}"
        rna_manifest_path = rna_dir / "manifest.json"
        rna_path = rna_dir / "rna_input.tsv.gz"
        rna_meta = json.loads(rna_manifest_path.read_text(encoding="utf-8"))
        if int(rna_meta.get("fold", -1)) != fold or rna_meta.get("outer_fold_sha256") != FOLD_SHA256:
            raise ValueError(f"Invalid fold-local RNA manifest for fold {fold}")
        if sorted(map(str, rna_meta.get("heldout_cases", []))) != heldout:
            raise ValueError(f"Fold-local RNA held-out patients differ in fold {fold}")
        if sha256(rna_path) != rna_meta.get("rna_input_sha256"):
            raise ValueError(f"Fold-local RNA input hash mismatch in fold {fold}")
        genes = pd.read_csv(rna_path, sep="\t", index_col=0)
        genes.index = genes.index.astype(str)
        if genes.shape != (344, 1024) or set(genes.index) != case_set or not np.isfinite(genes.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Invalid fold-local RNA matrix in fold {fold}: {genes.shape}")
        fold_data[fold] = {"heldout": heldout, "genes": genes, "rna_manifest": rna_meta,
                           "rna_manifest_sha256": sha256(rna_manifest_path), "rna_sha256": sha256(rna_path)}

        for method, config in METHODS.items():
            method_dir = RESULTS / config["folder"]
            protocol_path = method_dir / f"protocol_fold{fold}.json"
            checkpoint_path = method_dir / "pretraining" / f"fold{fold}.pt"
            completion_path = method_dir / "pretraining" / f"fold{fold}_completion.json"
            if not all(path.is_file() for path in (protocol_path, checkpoint_path, completion_path)):
                raise FileNotFoundError(f"Missing frozen source asset: {method}/fold{fold}")
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            checkpoint_hash = sha256(checkpoint_path)
            if protocol.get("outer_fold_sha256") != FOLD_SHA256 or protocol.get("method") != config["protocol_method"]:
                raise ValueError(f"Source protocol/fold mismatch: {method}/fold{fold}")
            if completion.get("status") != "completed" or completion.get("sha256") != checkpoint_hash:
                raise ValueError(f"Source checkpoint completion/hash mismatch: {method}/fold{fold}")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if int(payload.get("fold", -1)) != fold or payload.get("protocol_id") != protocol.get("protocol_id"):
                raise ValueError(f"Checkpoint is not bound to its source protocol: {method}/fold{fold}")
            if payload.get("rna_preprocessing_manifest", {}).get("outer_fold_sha256", FOLD_SHA256) != FOLD_SHA256:
                raise ValueError(f"Checkpoint RNA preprocessing fold mismatch: {method}/fold{fold}")
            train_cases = set(map(str, payload.get("train_cases", [])))
            val_cases = set(map(str, payload.get("validation_cases", payload.get("validation_cases_unused", []))))
            if train_cases & set(heldout) or val_cases & set(heldout):
                raise ValueError(f"Outer-test patient entered source training/validation: {method}/fold{fold}")
            if not train_cases or not train_cases.issubset(case_set):
                raise ValueError(f"Invalid source training cases: {method}/fold{fold}")
            if config["kind"] == "tangle":
                if list(payload.get("gene_columns", [])) != list(genes.columns):
                    raise ValueError(f"TANGLE RNA gene order differs from fold-local input in fold {fold}")
                n_tokens = int(payload.get("config", {}).get("n_tokens", 0))
                if n_tokens <= 0:
                    raise ValueError(f"Invalid TANGLE token count in fold {fold}")
            source_assets[f"{method}/fold{fold}"] = {
                "protocol_path": str(protocol_path), "protocol_sha256": sha256(protocol_path),
                "protocol_id": protocol["protocol_id"], "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_hash, "completion_sha256": sha256(completion_path),
                "training_cases": len(train_cases), "validation_cases": len(val_cases),
            }
            del payload

    return folds, feature_manifest, feature_contracts, slide_paths, fold_data, source_assets


def verify_free_gpu() -> dict:
    result = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    fields = [part.strip() for part in result.stdout.strip().split(",")]
    if len(fields) != 4:
        raise RuntimeError(f"Could not parse GPU snapshot: {result.stdout!r}")
    observed = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]),
                "utilization_percent": int(fields[3])}
    if observed["uuid"] != GPU_UUID or observed["memory_used_mib"] >= 500 or observed["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not safely idle or its identity changed: {observed}")
    apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    if apps.stdout.strip():
        raise RuntimeError(f"GPU4 has active compute processes: {apps.stdout.strip()}")
    return observed


def normalized_numpy(tensor: torch.Tensor) -> np.ndarray:
    values = F.normalize(tensor.detach().float(), dim=-1)
    array = values.cpu().numpy().astype(np.float32, copy=False)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Invalid/nonfinite contrastive embedding")
    return array


def build_r2p(trainer, payload: dict, variant: str, device: torch.device):
    args = SimpleNamespace(seed=20260715, r2p_variant=variant)
    cfg = trainer.r2p_config(args)
    model, gene_encoder, _ = trainer.regional.build(cfg, 1536, 20, 1024, device)
    model.load_state_dict(payload["state_dict"], strict=True)
    gene_encoder.load_state_dict(payload["gene_state_dict"], strict=True)
    model.eval()
    gene_encoder.eval()
    return model, gene_encoder


def clear_region_case(cache, case: str) -> None:
    cache._cache.pop(case, None)
    for key in [key for key in cache._region_cache if key[0] == case]:
        cache._region_cache.pop(key, None)


@torch.inference_mode()
def encode_r2p(trainer, cache, model, gene_encoder, cases: list[str], genes: pd.DataFrame,
               device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    rna = torch.from_numpy(genes.loc[cases].to_numpy(dtype=np.float32)).to(device)
    rna_embedding = normalized_numpy(gene_encoder(rna))
    image_rows = []
    for index, case in enumerate(cases, start=1):
        x, region_id, n_regions, centers, slide_ids, local, _, _ = trainer.regional.prepare_case_region(
            cache, case, 3584.0, device, resample=False
        )
        output = model(x, region_id, n_regions, centers, slide_ids, local)
        image_rows.append(normalized_numpy(output["proj"].reshape(1, -1))[0])
        clear_region_case(cache, case)
        del x, region_id, centers, slide_ids, local, output
        if index % 20 == 0:
            print(f"R2P retrieval cases {index}/{len(cases)}", flush=True)
    return np.stack(image_rows), rna_embedding


def deterministic_seed(fold: int, case: str, view: int) -> int:
    raw = f"{SEED}|{fold}|{case}|{view}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


@torch.inference_mode()
def encode_tangle(trainer, feature_store, model, payload: dict, cases: list[str],
                  genes: pd.DataFrame, fold: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    columns = list(payload["gene_columns"])
    if columns != list(genes.columns):
        raise ValueError(f"TANGLE RNA feature order changed in fold {fold}")
    mean = np.asarray(payload["gene_mean"], dtype=np.float64)
    std = np.asarray(payload["gene_std"], dtype=np.float64)
    if mean.shape != (1024,) or std.shape != (1024,) or np.any(std <= 0):
        raise ValueError(f"Invalid TANGLE fold RNA scaler in fold {fold}")
    raw = genes.loc[cases, columns].to_numpy(dtype=np.float64)
    z = ((raw - mean) / std).astype(np.float32)
    rna_tensor = torch.from_numpy(z).to(device)
    rna_embedding = normalized_numpy(model.rna_embedder(rna_tensor))
    n_tokens = int(payload["config"]["n_tokens"])
    image_rows = []
    for index, case in enumerate(cases, start=1):
        views = []
        for view in range(TANGLE_TEST_VIEWS):
            rng = np.random.default_rng(deterministic_seed(fold, case, view))
            tokens = feature_store.sample(case, n_tokens, rng)
            token_tensor = torch.from_numpy(tokens).unsqueeze(0).to(device)
            view_embedding = model.get_features(token_tensor).reshape(1, -1)
            views.append(view_embedding.squeeze(0))
        image_rows.append(normalized_numpy(torch.stack(views).mean(dim=0, keepdim=True))[0])
        feature_store.cache.pop(case, None)
        if index % 20 == 0:
            print(f"TANGLE retrieval cases {index}/{len(cases)}", flush=True)
    return np.stack(image_rows), rna_embedding


def rank_metrics(similarity: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    n = similarity.shape[0]
    if similarity.shape != (n, n) or n < 11 or not np.isfinite(similarity).all():
        raise ValueError(f"Invalid retrieval matrix shape/values: {similarity.shape}")
    order_i2r = np.argsort(-similarity, axis=1, kind="stable")
    ranks_i2r = np.empty(n, dtype=np.int32)
    for query in range(n):
        ranks_i2r[query] = int(np.flatnonzero(order_i2r[query] == query)[0]) + 1
    order_r2i = np.argsort(-similarity.T, axis=1, kind="stable")
    ranks_r2i = np.empty(n, dtype=np.int32)
    for query in range(n):
        ranks_r2i[query] = int(np.flatnonzero(order_r2i[query] == query)[0]) + 1
    stats = {}
    for direction, ranks in (("slide_to_rna", ranks_i2r), ("rna_to_slide", ranks_r2i)):
        stats[direction] = {"recall_at_1": float(np.mean(ranks <= 1)),
                            "recall_at_5": float(np.mean(ranks <= 5)),
                            "recall_at_10": float(np.mean(ranks <= 10)),
                            "median_rank": float(np.median(ranks)),
                            "mean_rank": float(np.mean(ranks))}
    return stats, ranks_i2r, ranks_r2i


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Validate folds/features/checkpoints on CPU without inference")
    args_cli = parser.parse_args()
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing retrieval output: {OUT_DIR}")
    trainer = imports()
    folds, manifest, feature_contracts, slide_paths, fold_data, source_assets = load_inputs(trainer)
    preflight = {"status": "TCGA_FROZEN_RETRIEVAL_PREFLIGHT_PASS", "n_cases": len(folds),
                 "fold_counts": folds.groupby("fold").size().astype(int).to_dict(), "n_feature_files": len(slide_paths),
                 "n_feature_contracts": len(feature_contracts), "methods": list(METHODS),
                 "n_folds": 5, "fold_sha256": FOLD_SHA256, "labels_read": False}
    if args_cli.preflight_only:
        print(json.dumps(json_safe(preflight), indent=2), flush=True)
        return
    if os.environ.get("CUDA_EXPERIMENT_MODE") != "gated" or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX) or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX):
        raise RuntimeError("GPU environment is not explicitly gated to the approved GPU4 UUID")
    gpu_snapshot = verify_free_gpu()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    protocol = {
        "status": "LOCKED_BEFORE_TCGA_CROSSMODAL_RETRIEVAL",
        "locked_at_utc": now(), "analysis": "frozen slide-to-RNA and RNA-to-slide retrieval on each outer held-out fold",
        "outer_fold_sha256": FOLD_SHA256, "n_cases": len(folds), "fold_counts": preflight["fold_counts"],
        "candidate_pool": "Only patients held out by the same outer fold; no candidates are drawn from train/validation folds",
        "methods": list(METHODS), "source_assets": source_assets,
        "fold_local_rna": {str(f): {"manifest_sha256": d["rna_manifest_sha256"], "input_sha256": d["rna_sha256"]}
                           for f, d in fold_data.items()},
        "feature_manifest_sha256": sha256(FEATURE_MANIFEST), "feature_directory": str(FEATURE_DIR),
        "feature_files": sorted(slide_paths), "feature_contracts": feature_contracts,
        "retrieval_embeddings": {
            "R2P-MIL_and_ablation": "frozen model slide_proj and fold-specific GeneEncoder outputs used by the pretraining InfoNCE objective",
            "TANGLE": "frozen official-code WSI embedder and RNA embedder outputs used by the pretraining InfoNCE objective",
            "similarity": "cosine similarity after L2 normalization",
            "tangle_patch_sampling": f"{TANGLE_TEST_VIEWS} deterministic test-time views of {int(source_assets['TANGLE/fold0'].get('n_tokens', 2048))} UNI2-h tokens; view embeddings averaged before normalization",
        },
        "evaluation_unit": "patient; retrieval ranks computed independently inside each held-out fold",
        "metrics": ["Recall@1", "Recall@5", "Recall@10", "median rank", "mean rank"],
        "labels_read": False, "target_fitting": False, "training_or_checkpoint_selection": False,
        "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID, "gpu_prelaunch_snapshot": gpu_snapshot,
        "seed": SEED, "claim_boundary": "Cross-modal retrieval measures held-out paired embedding alignment; it is not a downstream molecular-prediction metric.",
    }
    # Remove any metadata field not guaranteed by older checkpoint completion records.
    protocol["retrieval_embeddings"]["tangle_patch_sampling"] = f"{TANGLE_TEST_VIEWS} deterministic test-time views using each fold checkpoint's n_tokens; view embeddings averaged before normalization"
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": now(), "labels_read": False,
                             "gpu_prelaunch_snapshot": gpu_snapshot})
    try:
        feature_store = trainer.PatientFeatures(manifest)
        feature_store.region_cache = trainer.regional.RegionFeatureCache(
            manifest, "uni2h", 0, SEED, resample_each_epoch=False
        )
        prediction_rows, pair_rows, metric_rows = [], [], []
        for fold in range(5):
            cases = fold_data[fold]["heldout"]
            genes = fold_data[fold]["genes"]
            test_set = set(cases)
            if len(cases) != len(set(cases)) or not test_set.issubset(set(genes.index)):
                raise ValueError(f"Invalid held-out case/RNA coverage in fold {fold}")
            for method, config in METHODS.items():
                method_dir = RESULTS / config["folder"]
                checkpoint = method_dir / "pretraining" / f"fold{fold}.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if config["kind"] == "r2p":
                    model, gene_encoder = build_r2p(trainer, payload, config["variant"], device)
                    image_embeddings, rna_embeddings = encode_r2p(
                        trainer, feature_store.region_cache, model, gene_encoder, cases, genes, device
                    )
                else:
                    model = trainer.MMSSL(payload["config"], n_tokens_rna=1024).to(device)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model.eval()
                    image_embeddings, rna_embeddings = encode_tangle(
                        trainer, feature_store, model, payload, cases, genes, fold, device
                    )
                if image_embeddings.shape[0] != len(cases) or rna_embeddings.shape[0] != len(cases):
                    raise ValueError(f"Incomplete embeddings for {method}/fold{fold}")
                similarity = image_embeddings @ rna_embeddings.T
                stats, rank_i2r, rank_r2i = rank_metrics(similarity)
                for direction, values in stats.items():
                    metric_rows.append({"method": method, "fold": fold, "direction": direction,
                                        "n_queries": len(cases), "n_candidates": len(cases), **values})
                for index, case in enumerate(cases):
                    prediction_rows.append({"method": method, "fold": fold, "case_id": case,
                                            "n_candidates": len(cases),
                                            "paired_cosine_similarity": float(similarity[index, index]),
                                            "slide_to_rna_rank": int(rank_i2r[index]),
                                            "rna_to_slide_rank": int(rank_r2i[index])})
                    for candidate_index, candidate in enumerate(cases):
                        pair_rows.append({"method": method, "fold": fold, "query_case_id": case,
                                          "candidate_case_id": candidate,
                                          "cosine_similarity": float(similarity[index, candidate_index]),
                                          "is_paired": bool(index == candidate_index)})
                del payload, model, image_embeddings, rna_embeddings, similarity
                if config["kind"] == "r2p":
                    del gene_encoder
                feature_store.cache.clear()
                feature_store.region_cache._cache.clear()
                feature_store.region_cache._region_cache.clear()
                torch.cuda.empty_cache()
                print(json.dumps({"method": method, "fold": fold, "n_test": len(cases),
                                  "slide_to_rna": stats["slide_to_rna"], "rna_to_slide": stats["rna_to_slide"]}), flush=True)
        predictions = pd.DataFrame(prediction_rows)
        pairwise = pd.DataFrame(pair_rows)
        metrics = pd.DataFrame(metric_rows)
        if len(predictions) != 344 * len(METHODS) or predictions.duplicated(["method", "fold", "case_id"]).any():
            raise ValueError("Retrieval patient prediction coverage/uniqueness failed")
        if len(pairwise) != sum(len(d["heldout"]) ** 2 for d in fold_data.values()) * len(METHODS):
            raise ValueError("Retrieval pairwise gallery coverage failed")
        if len(metrics) != len(METHODS) * 5 * 2:
            raise ValueError("Retrieval fold metric coverage failed")
        predictions.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")
        pairwise.to_csv(OUT_DIR / "pairwise_similarity.csv", index=False, float_format="%.12g")
        metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.12g")
        aggregates = []
        metric_names = ["recall_at_1", "recall_at_5", "recall_at_10", "median_rank", "mean_rank"]
        for (method, direction), group in metrics.groupby(["method", "direction"], sort=False):
            row = {"method": method, "direction": direction, "n_folds": int(group["fold"].nunique())}
            for name in metric_names:
                row[f"{name}_mean"] = float(group[name].mean())
                row[f"{name}_sd"] = float(group[name].std(ddof=1))
            aggregates.append(row)
        summary = {
            "status": "TCGA_FROZEN_CROSSMODAL_RETRIEVAL_COMPLETE",
            "finished_at_utc": now(), "runtime_seconds": time.monotonic() - start,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "n_cases": len(folds), "fold_counts": preflight["fold_counts"], "n_methods": len(METHODS),
            "n_patient_method_predictions": len(predictions), "n_pairwise_similarity_rows": len(pairwise),
            "n_fold_direction_metrics": len(metrics), "labels_read": False,
            "fold_mean_sd_by_method_direction": aggregates,
            "feature_manifest_sha256": protocol["feature_manifest_sha256"],
            "prediction_sha256": sha256(OUT_DIR / "predictions.csv"),
            "pairwise_similarity_sha256": sha256(OUT_DIR / "pairwise_similarity.csv"),
            "metrics_sha256": sha256(OUT_DIR / "metrics.csv"),
            "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
            "claim_boundary": protocol["claim_boundary"],
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": summary["status"], "finished_at_utc": summary["finished_at_utc"],
                                 "runtime_seconds": summary["runtime_seconds"], "gpu_peak_allocated_bytes": summary["gpu_peak_allocated_bytes"],
                                 "labels_read": False, "n_predictions": len(predictions), "n_pairwise_rows": len(pairwise),
                                 "n_metrics": len(metrics), "protocol_sha256": summary["protocol_sha256"]})
        print(json.dumps({"status": summary["status"], "runtime_seconds": summary["runtime_seconds"],
                          "gpu_peak_allocated_bytes": summary["gpu_peak_allocated_bytes"],
                          "fold_mean_sd_by_method_direction": aggregates}, indent=2), flush=True)
    except Exception:
        write_json(status_path, {"status": "FAILED_TCGA_CROSSMODAL_RETRIEVAL", "failed_at_utc": now(),
                                 "labels_read": False, "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
