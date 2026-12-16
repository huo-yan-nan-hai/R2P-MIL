#!/usr/bin/env python3
"""Frozen-checkpoint sensitivity of region-to-pathway routing to cosine temperature."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
REVISION = ROOT / "results/jbhi_major_revision_20261214"
SCRIPTS = REVISION / "scripts"
OUT_DIR = REVISION / "wave2_zero_shot/W2_1_cosine_route_sensitivity"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
SEED = 20260715
TEMPERATURES = (0.1, 0.2)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, frame):
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def gpu_snapshot():
    query = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                            "--query-gpu=index,uuid,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    fields = [x.strip() for x in query.stdout.strip().split(",")]
    result = {"index": int(fields[0]), "uuid": fields[1],
              "memory_used_mib": int(fields[2]), "utilization_percent": int(fields[3])}
    if result["index"] != GPU_INDEX or result["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 identity mismatch: {result}")
    if result["memory_used_mib"] >= 500 or result["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not idle enough: {result}")
    apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                           "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    if apps.stdout.strip():
        raise RuntimeError(f"GPU4 has active compute applications: {apps.stdout.strip()}")
    return result


def pathway_routes(model, x, region_id, n_regions, centers, region_slide, local, regional):
    h = model.instance(x)
    if model.position_encoder is not None:
        if local is None:
            raise ValueError("Patch-local coordinates missing for the locked Fourier position encoder")
        pos = model.patch_pos_norm(model.position_encoder(local)).to(h.dtype)
        h = h + model.patch_pos_gamma.to(h.dtype) * pos
    p_logit = model.p_w(torch.tanh(model.p_v(h)) * torch.sigmoid(model.p_u(h))).squeeze(-1)
    p_attn = regional.segment_softmax(p_logit, region_id, n_regions)
    region = regional.segment_sum(p_attn[:, None] * h, region_id, n_regions)
    region = model.region_norm(region)
    region = model._apply_region_attention(region, centers, region_slide)
    source = region.detach() if model.detach_pathway_head else region
    projected = model.pathway_key(source)
    prototype = model.pathway_proto

    base_logits = (projected @ prototype.t()) / model.pathway_temp
    base_region_weights = torch.softmax(base_logits, dim=0)
    base_region_readout = base_region_weights.t() @ source
    base_pathway = (base_region_readout * prototype).sum(dim=-1) + model.pathway_bias
    base_patch_weights = p_attn[:, None] * base_region_weights[region_id]
    outputs = {"learned_dot": (base_patch_weights, base_pathway)}

    cosine = F.normalize(projected.float(), dim=-1) @ F.normalize(prototype.float(), dim=-1).t()
    for temperature in TEMPERATURES:
        region_weights = torch.softmax(cosine / temperature, dim=0)
        region_readout = region_weights.t() @ source.float()
        pathway = (region_readout * prototype.float()).sum(dim=-1) + model.pathway_bias.float()
        patch_weights = p_attn.float()[:, None] * region_weights[region_id]
        outputs[f"cosine_tau_{temperature:.1f}"] = (patch_weights, pathway)
    return outputs


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
    sys.path.insert(0, str(SCRIPTS))
    import run_1b4_tcga_crossmodal_retrieval as retrieval
    import run_1b6_routing_diagnostics as w1b6

    trainer = retrieval.imports()
    assets = w1b6.validate_inputs(retrieval, trainer)
    if args.preflight_only:
        print(json.dumps({"status": "W2_1_PREFLIGHT_PASS", "n_tcga_cases": len(assets["tcga"]),
                          "n_folds": int(assets["folds"]["fold"].nunique()),
                          "n_pathways": len(assets["pathway_names"]), "outcome_labels_read": False,
                          "target_rna_read": False}, indent=2), flush=True)
        return
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite W2-1 output: {OUT_DIR}")
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("CUDA environment is not explicitly gated to the approved GPU4")
    gpu_before = gpu_snapshot()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    helper = SCRIPTS / "run_1b4_tcga_crossmodal_retrieval.py"
    base_diagnostic = SCRIPTS / "run_1b6_routing_diagnostics.py"
    fold_file = w1b6.TCGA_FOLDS
    feature_manifest = w1b6.TCGA_FEATURE_MANIFEST
    source_hashes = {"tcga_folds": sha256(fold_file), "tcga_feature_manifest": sha256(feature_manifest),
                     "retrieval_helper": sha256(helper), "wave1b6_diagnostic_script": sha256(base_diagnostic)}
    for fold, paths in assets["checkpoints"].items():
        source_hashes[f"r2p_fold{fold}_checkpoint"] = paths["checkpoint_sha256"]
        source_hashes[f"r2p_fold{fold}_protocol"] = sha256(paths["protocol"])
        source_hashes[f"r2p_fold{fold}_gene_manifest"] = paths["source_gene_manifest_sha256"]
    protocol = {
        "status": "LOCKED_BEFORE_LABEL_FREE_ROUTE_INFERENCE", "locked_at_utc": started,
        "analysis": "Post-hoc routing sensitivity on frozen R2P-MIL checkpoints; no model retraining",
        "outer_case_rule": "Each TCGA patient is processed only by the source-fold checkpoint whose outer test set contains that patient.",
        "baseline_route": "Original unnormalized projected-region/prototype dot product divided by sqrt(embedding_dim).",
        "cosine_route": "L2-normalize projected region keys and pathway prototypes, compute cosine similarity, divide by temperature, then softmax over regions independently for each pathway.",
        "temperatures": list(TEMPERATURES),
        "readout": "Apply the route weights to the same region representations and original pathway readout weights; only the routing affinity/temperature changes.",
        "cohort": "TCGA held-out outer-fold patients only; CPTAC is not included in this sensitivity run.",
        "target_rna_read": False, "outcome_labels_read": False,
        "HEST": "Excluded from Project II per project scope.",
        "interpretation_boundary": "Post-hoc route sensitivity is not a retrained model comparison and does not establish spatial pathway activity.",
        "n_cases": len(assets["tcga"]), "pathway_names": assets["pathway_names"],
        "outer_fold_sha256": w1b6.EXPECTED_FOLD_SHA256, "source_sha256": source_hashes,
        "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID, "gpu_prelaunch_snapshot": gpu_before,
    }
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                             "target_rna_read": False, "outcome_labels_read": False,
                             "completed_folds": [], "protocol_sha256": sha256(protocol_path)})

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    feature_store = trainer.PatientFeatures(assets["combined_manifest"])
    feature_store.region_cache = trainer.regional.RegionFeatureCache(
        assets["combined_manifest"], "uni2h", 0, SEED, resample_each_epoch=False
    )
    fold_cases = {fold: sorted(assets["folds"].loc[assets["folds"]["fold"].eq(fold), "case_id"].astype(str).tolist())
                  for fold in range(5)}
    case_manifest = assets["tcga"].set_index("case_id")
    patient_rows, pathway_rows = [], []
    try:
        for fold in range(5):
            paths = assets["checkpoints"][fold]
            payload = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
            model, gene_encoder = retrieval.build_r2p(trainer, payload, "full", device)
            model.eval()
            del gene_encoder
            fold_patient_rows, fold_pathway_rows = [], []
            with torch.inference_mode():
                for index, case_id in enumerate(fold_cases[fold], start=1):
                    x, region_id, n_regions, centers, region_slide, local, coords, _ = trainer.regional.prepare_case_region(
                        feature_store.region_cache, case_id, GRID_SIZE, device, resample=False
                    )
                    outputs = pathway_routes(model, x, region_id, n_regions, centers, region_slide, local, trainer.regional)
                    if index == 1:
                        reference = model(x, region_id, n_regions, centers, region_slide, local, want_heatmap=True)
                        base_patch, base_pathway = outputs["learned_dot"]
                        if not torch.allclose(base_pathway, reference["pathway"], atol=2e-5, rtol=2e-5):
                            raise ValueError(f"Fold {fold} reconstructed baseline pathway readout differs from model.forward")
                        if not torch.allclose(base_patch, reference["patch_pathway"], atol=2e-5, rtol=2e-5):
                            raise ValueError(f"Fold {fold} reconstructed baseline route differs from model.forward")
                        del reference
                    region_ids_np = region_id.detach().cpu().numpy()
                    n_slides = int(case_manifest.loc[case_id, "n_slides"])
                    for variant, (patch_weights, pathway_score) in outputs.items():
                        patient_row, per_pathway, _ = w1b6.summarize_route(
                            patch_weights.detach().float().cpu().numpy(), region_ids_np, n_regions,
                            assets["pathway_names"], pathway_score.detach().float().cpu().numpy(),
                            "TCGA", case_id, case_id, fold, n_slides
                        )
                        patient_row["route_variant"] = variant
                        fold_patient_rows.append(patient_row)
                        for row in per_pathway:
                            row.update({"route_variant": variant, "cohort": "TCGA", "case_id": case_id,
                                        "patient_id": case_id, "fold": fold})
                        fold_pathway_rows.extend(per_pathway)
                    retrieval.clear_region_case(feature_store.region_cache, case_id)
                    feature_store.cache.pop(case_id, None)
                    del x, region_id, centers, region_slide, local, coords, outputs, region_ids_np
                    if index % 20 == 0:
                        print(f"fold{fold}: {index}/{len(fold_cases[fold])} held-out cases", flush=True)
            write_csv(OUT_DIR / f"routing_patient_fold{fold}.csv", pd.DataFrame(fold_patient_rows))
            write_csv(OUT_DIR / f"routing_pathway_fold{fold}.csv", pd.DataFrame(fold_pathway_rows))
            patient_rows.extend(fold_patient_rows)
            pathway_rows.extend(fold_pathway_rows)
            write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                                     "target_rna_read": False, "outcome_labels_read": False,
                                     "completed_folds": list(range(fold + 1)),
                                     "protocol_sha256": sha256(protocol_path)})
            del model, payload
            torch.cuda.empty_cache()

        patient_frame = pd.DataFrame(patient_rows)
        pathway_frame = pd.DataFrame(pathway_rows)
        if len(patient_frame) != 344 * 3 or len(pathway_frame) != 344 * 20 * 3:
            raise ValueError("W2-1 route output row counts differ from locked TCGA coverage")
        if patient_frame.duplicated(["case_id", "fold", "route_variant"]).any():
            raise ValueError("Duplicate patient/fold/route rows")
        if pathway_frame.duplicated(["case_id", "fold", "pathway", "route_variant"]).any():
            raise ValueError("Duplicate pathway route rows")
        write_csv(OUT_DIR / "routing_patient_fold_metrics.csv", patient_frame)
        write_csv(OUT_DIR / "routing_pathway_fold_metrics.csv", pathway_frame)
        output_hashes = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                         if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_1_COSINE_ROUTE_INFERENCE_COMPLETE", "finished_at_utc": now(),
                   "runtime_seconds": None, "n_cases": 344, "n_routes": 3,
                   "n_patient_route_rows": len(patient_frame), "n_pathway_route_rows": len(pathway_frame),
                   "baseline_reproduced_in_each_fold": True,
                   "target_rna_read": False, "outcome_labels_read": False,
                   "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "output_sha256": output_hashes}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "protocol_sha256": sha256(protocol_path),
                                 "started_at_utc": started})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                                 "failed_at_utc": now(), "completed_folds": [],
                                 "target_rna_read": False, "outcome_labels_read": False,
                                 "protocol_sha256": sha256(protocol_path)})
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
