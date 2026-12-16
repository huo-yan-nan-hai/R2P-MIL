#!/usr/bin/env python3
"""Compare frozen source-fold binary models on CPTAC without target adaptation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import finalize_foldlocal_jbhi_evidence as evidence
import train_foldlocal_jbhi_models as training


METHODS = {
    "R2P-MIL": "r2p_foldlocal",
    "TANGLE": "tangle_official_foldlocal",
    "ABMIL": "abmil",
    "WSI-only": "wsi_only_matched",
}
GENES = ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]
TASKS = [
    ("msi_mantis", "msi_status_label", "MSI", 105, 24),
    *[(task, label, gene, 106, positives) for task, label, gene, positives in [
        ("mutation_apc", "mutation_apc_label", "APC", 80),
        ("mutation_braf", "mutation_braf_label", "BRAF", 16),
        ("mutation_kras", "mutation_kras_label", "KRAS", 35),
        ("mutation_pik3ca", "mutation_pik3ca_label", "PIK3CA", 23),
        ("mutation_smad4", "mutation_smad4_label", "SMAD4", 15),
        ("mutation_tp53", "mutation_tp53_label", "TP53", 57),
    ]],
]
R2P_EXISTING = evidence.RESULTS / "cptac_binary_frozen_20261012"


def task_dir(method: str, task: str) -> Path:
    folder = METHODS[method]
    if task.startswith("mutation_"):
        return evidence.RESULTS / "mutations" / folder
    return evidence.RESULTS / folder


def verify_existing_r2p() -> pd.DataFrame:
    completion_path = R2P_EXISTING / "completion.json"
    completion = json.loads(completion_path.read_text())
    if completion.get("status") != "completed" or completion.get("n_endpoints") != 7:
        raise ValueError("Existing R2P CPTAC binary evaluation is not complete")
    for name, digest in completion["outputs"].items():
        path = R2P_EXISTING / name
        if training.sha256(path) != digest:
            raise ValueError(f"Existing R2P output hash mismatch: {path}")
    protocol = json.loads((R2P_EXISTING / "protocol.json").read_text())
    if protocol.get("method") != "R2P-MIL" or protocol.get("target_training") is not False:
        raise ValueError("Existing R2P CPTAC protocol does not match")
    return pd.read_csv(R2P_EXISTING / "predictions_patient_average.csv")


def verify_checkpoints(cptac_cases: list[str]) -> list[dict]:
    records = []
    r2p_protocol = json.loads((R2P_EXISTING / "protocol.json").read_text())
    r2p_hashes = {(item["task"], item["fold"]): item["sha256"]
                  for item in r2p_protocol["checkpoints"]}
    partitions_by_task_fold = {}
    for task, _, endpoint, _, _ in TASKS:
        for method in METHODS:
            directory = task_dir(method, task)
            for fold in range(5):
                checkpoint = directory / "fold_checkpoints" / f"{task}_fold{fold}.pt"
                marker = directory / "fold_outputs" / f"{task}_fold{fold}_completion.json"
                info = json.loads(marker.read_text())
                digest = training.sha256(checkpoint)
                if info.get("status") != "completed" or digest != info.get("sha256"):
                    raise ValueError(f"Invalid completion/hash: {method}/{task}/fold{fold}")
                if method == "R2P-MIL" and r2p_hashes.get((task, fold)) != digest:
                    raise ValueError(f"R2P checkpoint differs from the existing CPTAC evaluation: {task}/fold{fold}")
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if (payload.get("task"), payload.get("fold")) != (task, fold):
                    raise ValueError(f"Checkpoint task/fold mismatch: {checkpoint}")
                train = set(payload["train_cases"])
                validation = set(payload["validation_cases"])
                heldout = set(payload["test_cases"])
                if train & validation or (train | validation) & heldout:
                    raise ValueError(f"Overlapping source partitions: {checkpoint}")
                if (train | validation | heldout) & set(cptac_cases):
                    raise ValueError(f"CPTAC patient appears in source partitions: {checkpoint}")
                partition_key = (task, fold)
                current = (train, validation, heldout)
                if partition_key in partitions_by_task_fold:
                    previous = partitions_by_task_fold[partition_key]
                    if current != previous:
                        raise ValueError(f"Source partitions differ across methods: {task}/fold{fold}")
                else:
                    partitions_by_task_fold[partition_key] = current
                records.append({
                    "method": method,
                    "endpoint": endpoint,
                    "task": task,
                    "fold": fold,
                    "path": str(checkpoint),
                    "sha256": digest,
                    "protocol_id": payload["protocol_id"],
                    "n_source_train": len(train),
                    "n_source_validation": len(validation),
                    "n_source_test": len(heldout),
                })
                del payload
    if len(records) != 4 * 7 * 5:
        raise ValueError(f"Expected 140 verified classifiers, found {len(records)}")
    return records


def build_model(method: str, payload: dict, device: torch.device) -> torch.nn.Module:
    args = argparse.Namespace(seed=20260715, r2p_variant="full", n_tokens=2048)
    if method in {"R2P-MIL", "WSI-only"}:
        trunk = {key[len("trunk."):]: value for key, value in payload["state_dict"].items()
                 if key.startswith("trunk.")}
        if not trunk:
            raise ValueError(f"Missing region trunk in {method} checkpoint")
        model = training.R2PTaskModel(args, {"state_dict": trunk}, device).to(device)
    elif method == "TANGLE":
        model = training.OfficialTaskModel(training.official_config(args)).to(device)
    else:
        cfg = argparse.Namespace(hidden_dim=512, embed_dim=256, dropout=0.25)
        model = training.baselines.make_model(cfg, "abmil", 1536, device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model


def stratified_bootstrap(truth: np.ndarray, scores: dict[str, np.ndarray], repeats: int,
                         rng: np.random.Generator, task: str):
    positive = np.flatnonzero(truth == 1)
    negative = np.flatnonzero(truth == 0)
    if not len(positive) or not len(negative):
        raise ValueError(f"Both classes are required for {task}")
    auc_draws = {method: np.empty(repeats, dtype=float) for method in METHODS}
    delta_draws = {method: np.empty(repeats, dtype=float) for method in METHODS if method != "R2P-MIL"}
    for index in range(repeats):
        take = np.concatenate([
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ])
        for method, prediction in scores.items():
            auc_draws[method][index] = roc_auc_score(truth[take], prediction[take])
        for method in delta_draws:
            delta_draws[method][index] = auc_draws["R2P-MIL"][index] - auc_draws[method][index]
    if any(not np.isfinite(values).all() for values in [*auc_draws.values(), *delta_draws.values()]):
        raise ValueError(f"Nonfinite bootstrap estimate in {task}")
    return auc_draws, delta_draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--audit_only", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 1000:
        raise ValueError("Use at least 1000 bootstrap replicates")
    args.out_dir = args.out_dir.resolve()
    if not args.out_dir.is_relative_to(evidence.RESULTS.resolve()):
        raise ValueError("Output must remain under the CRC JBHI result directory")
    if (args.out_dir / "completion.json").exists():
        raise ValueError("Completed result exists; refusing to overwrite it")

    torch.set_num_threads(4)
    training.molecular.set_seed(20260715)
    manifest = evidence.cptac.build_case_manifest(
        pd.read_csv(evidence.LABELS / "cptac_coad_wsi_task_manifest.csv"))
    labels_path = evidence.LABELS / "cptac_coad_patient_labels.csv"
    labels = pd.read_csv(labels_path).set_index("patient_id")
    cases = sorted(set(manifest.case_id) & set(labels.index))
    if len(cases) != 106 or labels.index.duplicated().any() or manifest.case_id.duplicated().any():
        raise ValueError("Expected 106 unique feature-matched CPTAC patients")
    records = verify_checkpoints(cases)
    r2p_predictions = verify_existing_r2p()
    if args.audit_only:
        print(json.dumps({"audit": "passed", "patients": len(cases), "checkpoints": len(records),
                          "existing_r2p_rows": len(r2p_predictions)}), flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "analysis": "CPTAC binary descriptive zero-shot comparison",
        "methods": list(METHODS),
        "encoder": "frozen public UNI2-h features",
        "models_per_method_endpoint": 5,
        "patient_prediction": "arithmetic mean of five source-fold sigmoid probabilities",
        "target_training": False,
        "target_checkpoint_selection": False,
        "target_calibration": False,
        "target_threshold_selection": False,
        "bootstrap_unit": "patient",
        "bootstrap_stratification": "binary class within endpoint; shared resamples for paired AUC differences",
        "bootstrap_repeats": args.bootstrap,
        "bootstrap_seed": args.seed,
        "interval": "ordinary percentile 95%, descriptive, conditional on fixed fitted models",
        "labels_path": str(labels_path),
        "labels_sha256": training.sha256(labels_path),
        "script_sha256": training.sha256(Path(__file__)),
        "checkpoints": records,
        "R2P_prediction_source": str(R2P_EXISTING / "predictions_patient_average.csv"),
        "R2P_source_completion_sha256": training.sha256(R2P_EXISTING / "completion.json"),
    }
    training.write_json(protocol, args.out_dir / "protocol.json")
    training.write_csv(pd.DataFrame(records), args.out_dir / "checkpoint_manifest.csv")

    features = training.PatientFeatures(manifest)
    features.region_cache = training.regional.RegionFeatureCache(manifest, "uni2h", 0, 20260715)
    for paths in features.paths.values():
        if any(not Path(path).is_file() for path in paths):
            raise FileNotFoundError("Missing CPTAC UNI2-h feature file")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old_r2p_by_fold = pd.read_csv(R2P_EXISTING / "predictions_by_fold.csv")
    predictions_by_fold = old_r2p_by_fold.assign(method="R2P-MIL").to_dict("records")
    ensemble_rows, summary_rows, paired_rows, bootstrap_rows = [], [], [], []
    for task_index, (task, label_column, endpoint, expected_n, expected_positive) in enumerate(TASKS):
        target = pd.to_numeric(labels.loc[cases, label_column], errors="coerce")
        valid = target.notna().to_numpy()
        task_cases = np.asarray(cases, dtype=object)[valid].tolist()
        truth = target.to_numpy()[valid].astype(int)
        if len(truth) != expected_n or not np.isin(truth, [0, 1]).all():
            raise ValueError(f"Unexpected target set for {endpoint}: n={len(truth)}")
        if expected_positive is not None and int(truth.sum()) != expected_positive:
            raise ValueError(f"Unexpected positive count for {endpoint}: {int(truth.sum())}")

        endpoint_scores: dict[str, np.ndarray] = {}
        r2p_frame = r2p_predictions.loc[r2p_predictions.task == task].set_index("patient_id")
        if (len(r2p_frame) != len(task_cases) or r2p_frame.index.duplicated().any()
                or set(r2p_frame.index) != set(task_cases)):
            raise ValueError(f"R2P patient mismatch for {endpoint}")
        r2p_frame = r2p_frame.loc[task_cases]
        if not np.array_equal(r2p_frame.y_true.to_numpy(dtype=int), truth):
            raise ValueError(f"R2P labels mismatch for {endpoint}")
        endpoint_scores["R2P-MIL"] = r2p_frame.probability.to_numpy(dtype=float)

        for method in ["TANGLE", "ABMIL", "WSI-only"]:
            fold_predictions = []
            for fold in range(5):
                checkpoint = task_dir(method, task) / "fold_checkpoints" / f"{task}_fold{fold}.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model = build_model(method, payload, device)
                with torch.inference_mode():
                    scores = training.predict(model, features, task_cases, device)
                if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                    raise ValueError(f"Invalid probabilities: {method}/{endpoint}/fold{fold}")
                fold_predictions.append(scores)
                predictions_by_fold.extend({
                    "method": method, "endpoint": endpoint, "task": task, "fold": fold,
                    "patient_id": case, "y_true": int(y), "probability": float(probability),
                } for case, y, probability in zip(task_cases, truth, scores))
                print(f"INFERENCE {method} {endpoint} fold{fold} n={len(truth)} "
                      f"AUC={roc_auc_score(truth, scores):.6f}", flush=True)
                del model, payload
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            endpoint_scores[method] = np.mean(fold_predictions, axis=0)

        if any(not np.isfinite(values).all() for values in endpoint_scores.values()):
            raise ValueError(f"Nonfinite predictions for {endpoint}")
        rng = np.random.default_rng(args.seed + task_index)
        auc_draws, delta_draws = stratified_bootstrap(truth, endpoint_scores, args.bootstrap, rng, task)
        observed = {method: float(roc_auc_score(truth, score)) for method, score in endpoint_scores.items()}
        for method, score in endpoint_scores.items():
            limits = np.quantile(auc_draws[method], [0.025, 0.975])
            summary_rows.append({
                "endpoint": endpoint, "task": task, "method": method,
                "n_patients": len(truth), "n_positive": int(truth.sum()),
                "n_negative": int((truth == 0).sum()), "auc": observed[method],
                "ci95_low": float(limits[0]), "ci95_high": float(limits[1]),
                "n_bootstrap": args.bootstrap,
            })
            ensemble_rows.extend({
                "method": method, "endpoint": endpoint, "task": task,
                "patient_id": case, "y_true": int(y), "probability": float(p),
            } for case, y, p in zip(task_cases, truth, score))
        for method, draws in delta_draws.items():
            limits = np.quantile(draws, [0.025, 0.975])
            paired_rows.append({
                "endpoint": endpoint, "task": task, "comparator": method,
                "n_patients": len(truth), "delta_auc_r2p_minus_comparator": observed["R2P-MIL"] - observed[method],
                "ci95_low": float(limits[0]), "ci95_high": float(limits[1]),
                "n_bootstrap": args.bootstrap,
            })
        bootstrap_rows.extend({
            "endpoint": endpoint, "task": task, "replicate": index,
            **{f"auc_{method.lower().replace('-', '_')}": float(values[index])
               for method, values in auc_draws.items()},
            **{f"delta_r2p_minus_{method.lower().replace('-', '_')}": float(values[index])
               for method, values in delta_draws.items()},
        } for index in range(args.bootstrap))
        print(f"RESULT {endpoint}: " + ", ".join(
            f"{method}={observed[method]:.3f}" for method in METHODS), flush=True)

        training.write_csv(pd.DataFrame(summary_rows), args.out_dir / "auc_summary.csv")
        training.write_csv(pd.DataFrame(paired_rows), args.out_dir / "paired_auc_differences.csv")
        training.write_csv(pd.DataFrame(ensemble_rows), args.out_dir / "predictions_patient_average.csv")

    outputs = {
        "protocol.json": training.sha256(args.out_dir / "protocol.json"),
        "checkpoint_manifest.csv": training.sha256(args.out_dir / "checkpoint_manifest.csv"),
        "auc_summary.csv": training.sha256(args.out_dir / "auc_summary.csv"),
        "paired_auc_differences.csv": training.sha256(args.out_dir / "paired_auc_differences.csv"),
        "predictions_patient_average.csv": training.sha256(args.out_dir / "predictions_patient_average.csv"),
    }
    training.write_csv(pd.DataFrame(predictions_by_fold), args.out_dir / "predictions_by_fold.csv")
    training.write_csv(pd.DataFrame(bootstrap_rows), args.out_dir / "bootstrap_replicates.csv")
    outputs["predictions_by_fold.csv"] = training.sha256(args.out_dir / "predictions_by_fold.csv")
    outputs["bootstrap_replicates.csv"] = training.sha256(args.out_dir / "bootstrap_replicates.csv")
    training.write_json({
        "status": "completed", "n_endpoints": len(TASKS), "n_methods": len(METHODS),
        "n_checkpoints_verified": len(records), "target_training": False, "outputs": outputs,
    }, args.out_dir / "completion.json")
    print("COMPLETE: 7 endpoints, 4 methods, 140 verified checkpoints, no CPTAC fitting", flush=True)


if __name__ == "__main__":
    main()
