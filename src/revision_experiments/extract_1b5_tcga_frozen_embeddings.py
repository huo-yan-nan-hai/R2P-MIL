#!/usr/bin/env python3
"""Export frozen patient-level image embeddings for nested linear probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
SCRIPT_DIR = ROOT / "results/jbhi_major_revision_20261214/scripts"
OUT_DIR = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_5_tcga_frozen_embeddings"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
METHOD_SLUGS = {"R2P-MIL": "r2p_mil", "w/o Pathway": "wo_pathway",
                "TANGLE": "tangle", "Shuffled RNA": "shuffled_rna"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_npy_atomic(path: Path, values: np.ndarray) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temp.replace(path)


def load_retrieval_helpers():
    sys.path.insert(0, str(SCRIPT_DIR))
    import run_1b4_tcga_crossmodal_retrieval as retrieval
    trainer = retrieval.imports()
    return retrieval, trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Validate frozen assets on CPU without exporting embeddings")
    args = parser.parse_args()
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite frozen embedding output: {OUT_DIR}")
    retrieval, trainer = load_retrieval_helpers()
    folds, manifest, feature_contracts, slide_paths, fold_data, source_assets = retrieval.load_inputs(trainer)
    cases = sorted(folds["case_id"].astype(str).tolist())
    preflight = {"status": "TCGA_FROZEN_EMBEDDING_PREFLIGHT_PASS", "n_cases": len(cases),
                 "n_feature_files": len(slide_paths), "fold_counts": folds.groupby("fold").size().astype(int).to_dict(),
                 "methods": list(METHOD_SLUGS), "n_folds": 5,
                 "fold_sha256": retrieval.FOLD_SHA256, "labels_read": False}
    if args.preflight_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("GPU environment is not explicitly gated to the approved GPU4 UUID")
    gpu_snapshot = retrieval.verify_free_gpu()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    partial_dir = OUT_DIR / "method_fold_embeddings"
    partial_dir.mkdir()
    start = time.monotonic()
    inference_protocol = {
        "status": "LOCKED_BEFORE_FROZEN_IMAGE_EMBEDDING_EXPORT",
        "locked_at_utc": now(), "analysis": "image-only embeddings from frozen fold-specific molecular-pretraining encoders for nested linear probes",
        "outer_fold_sha256": retrieval.FOLD_SHA256, "n_cases": len(cases),
        "fold_counts": preflight["fold_counts"], "methods": list(METHOD_SLUGS),
        "source_assets": source_assets, "feature_manifest_sha256": sha256(retrieval.FEATURE_MANIFEST),
        "n_feature_files": len(slide_paths), "feature_contracts": feature_contracts,
        "fold_local_rna_hashes_for_asset_binding": {
            str(fold): {"manifest_sha256": data["rna_manifest_sha256"], "rna_input_sha256": data["rna_sha256"]}
            for fold, data in fold_data.items()
        },
        "patient_embedding": {
            "R2P_family": "pretrained RegionHierPathwayMIL slide embedding before the contrastive projection head",
            "TANGLE": "official frozen WSI encoder output; average five deterministic test-time views using each fold checkpoint token count",
            "Shuffled RNA": "image embedding from the checkpoint trained with shuffled slide-RNA pairing",
        },
        "image_forward_inputs": "UNI2-h H&E patch features and coordinates only",
        "labels_read": False, "outcome_labels_read": False, "downstream_probe_fitting": False,
        "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID, "gpu_prelaunch_snapshot": gpu_snapshot,
        "seed": retrieval.SEED, "tangle_test_views": retrieval.TANGLE_TEST_VIEWS,
        "retrieval_helper_sha256": sha256(SCRIPT_DIR / "run_1b4_tcga_crossmodal_retrieval.py"),
    }
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, inference_protocol)
    status_path = OUT_DIR / "run_status.json"
    completed = []
    write_json(status_path, {"status": "RUNNING", "started_at_utc": now(), "labels_read": False,
                             "completed_method_folds": completed, "gpu_prelaunch_snapshot": gpu_snapshot})
    try:
        feature_store = trainer.PatientFeatures(manifest)
        feature_store.region_cache = trainer.regional.RegionFeatureCache(
            manifest, "uni2h", 0, retrieval.SEED, resample_each_epoch=False
        )
        case_index = folds.set_index("case_id")["fold"].astype(int).to_dict()
        all_embeddings = {"case_ids": np.asarray(cases, dtype=str),
                          "outer_fold": np.asarray([case_index[c] for c in cases], dtype=np.int8)}
        for fold in range(5):
            for method, variant in METHOD_SLUGS.items():
                config = retrieval.METHODS[method]
                checkpoint = retrieval.RESULTS / config["folder"] / "pretraining" / f"fold{fold}.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                vectors = []
                if config["kind"] == "r2p":
                    model, gene_encoder = retrieval.build_r2p(trainer, payload, config["variant"], device)
                    del gene_encoder
                    for index, case in enumerate(cases, start=1):
                        x, region_id, n_regions, centers, slide_ids, local, _, _ = trainer.regional.prepare_case_region(
                            feature_store.region_cache, case, 3584.0, device, resample=False
                        )
                        output = model(x, region_id, n_regions, centers, slide_ids, local)
                        vectors.append(output["embedding"].detach().float().cpu().numpy().reshape(-1))
                        retrieval.clear_region_case(feature_store.region_cache, case)
                        del x, region_id, centers, slide_ids, local, output
                        if index % 50 == 0:
                            print(f"{method}/fold{fold}: {index}/{len(cases)}", flush=True)
                else:
                    model = trainer.MMSSL(payload["config"], n_tokens_rna=1024).to(device)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model.eval()
                    n_tokens = int(payload["config"]["n_tokens"])
                    for index, case in enumerate(cases, start=1):
                        views = []
                        for view in range(retrieval.TANGLE_TEST_VIEWS):
                            rng = np.random.default_rng(retrieval.deterministic_seed(fold, case, view))
                            tokens = feature_store.sample(case, n_tokens, rng)
                            token_tensor = torch.from_numpy(tokens).unsqueeze(0).to(device)
                            views.append(model.get_features(token_tensor).reshape(-1).detach().float())
                        vectors.append(torch.stack(views).mean(dim=0).cpu().numpy())
                        feature_store.cache.pop(case, None)
                        if index % 50 == 0:
                            print(f"{method}/fold{fold}: {index}/{len(cases)}", flush=True)
                matrix = np.stack(vectors).astype(np.float32, copy=False)
                if matrix.shape[0] != len(cases) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid embeddings from {method}/fold{fold}: {matrix.shape}")
                all_embeddings[f"{variant}_fold{fold}"] = matrix
                write_npy_atomic(partial_dir / f"{variant}_fold{fold}.npy", matrix)
                completed.append({"method": method, "fold": fold, "n_cases": len(cases),
                                  "embedding_dim": int(matrix.shape[1]),
                                  "sha256": sha256(partial_dir / f"{variant}_fold{fold}.npy")})
                write_json(status_path, {"status": "RUNNING", "started_at_utc": inference_protocol["locked_at_utc"],
                                         "updated_at_utc": now(), "labels_read": False,
                                         "completed_method_folds": completed,
                                         "gpu_prelaunch_snapshot": gpu_snapshot})
                del payload, model, matrix, vectors
                feature_store.cache.clear()
                feature_store.region_cache._cache.clear()
                feature_store.region_cache._region_cache.clear()
                torch.cuda.empty_cache()
                print(json.dumps({"completed_method": method, "fold": fold,
                                  "n_cases": len(cases), "embedding_dim": completed[-1]["embedding_dim"]}), flush=True)

        combined_path = OUT_DIR / "embeddings.npz"
        np.savez_compressed(combined_path, **all_embeddings)
        index_rows = [{"case_id": case, "outer_fold": case_index[case], "embedding_row": index}
                      for index, case in enumerate(cases)]
        import pandas as pd
        pd.DataFrame(index_rows).to_csv(OUT_DIR / "patient_index.csv", index=False)
        summary = {
            "status": "TCGA_FROZEN_IMAGE_EMBEDDINGS_COMPLETE",
            "finished_at_utc": now(), "runtime_seconds": time.monotonic() - start,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "n_cases": len(cases), "n_methods": len(METHOD_SLUGS), "n_folds": 5,
            "n_method_fold_embeddings": len(completed), "labels_read": False,
            "embedding_dimensions": {row["method"] + f"/fold{row['fold']}": row["embedding_dim"] for row in completed},
            "method_fold_file_hashes": completed,
            "embeddings_npz_sha256": sha256(combined_path),
            "patient_index_sha256": sha256(OUT_DIR / "patient_index.csv"),
            "protocol_sha256": sha256(protocol_path),
            "claim_boundary": "These are frozen WSI-only patient representations exported for downstream linear probes; no molecular labels were opened during extraction.",
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": summary["status"], "finished_at_utc": summary["finished_at_utc"],
                                 "runtime_seconds": summary["runtime_seconds"],
                                 "gpu_peak_allocated_bytes": summary["gpu_peak_allocated_bytes"],
                                 "labels_read": False, "n_method_fold_embeddings": len(completed),
                                 "embeddings_npz_sha256": summary["embeddings_npz_sha256"],
                                 "protocol_sha256": summary["protocol_sha256"]})
        print(json.dumps({key: summary[key] for key in ["status", "runtime_seconds", "gpu_peak_allocated_bytes",
                                                        "n_cases", "n_method_fold_embeddings", "embedding_dimensions"]},
                         indent=2), flush=True)
    except Exception:
        write_json(status_path, {"status": "FAILED_TCGA_FROZEN_IMAGE_EMBEDDINGS", "failed_at_utc": now(),
                                 "labels_read": False, "completed_method_folds": completed,
                                 "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
