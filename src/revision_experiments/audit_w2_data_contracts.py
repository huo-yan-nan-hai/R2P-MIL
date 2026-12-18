#!/usr/bin/env python3
"""Read-only source audit for W2 HEST spot annotations and subtype labels."""
from __future__ import annotations
import os

import hashlib
import json
import re
import zipfile
from pathlib import Path

import h5py
import pandas as pd


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
OUT = REVISION / "wave2_zero_shot/W2_data_contract_audit_retry5_20261215"
HEST = Path("/home/datasets/public_datasets/CRC_public_dataset/multimodal/HEST_CRC")
FEATURES = ROOT / "wsi_features/HEST_CRC_UNI2H_20x224"
ANNOTATIONS = HEST / "source_annotations/ZEN/Pathology_SpotAnnotations.zip"
MASTER = ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv"
FOLD_FILE = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sample(sample_id: str) -> str:
    value = str(sample_id)
    value = re.sub(r"^Count_", "", value)
    value = re.sub(r"_X$", "", value)
    return value


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    if hasattr(value, "item"):
        return json_clean(value.item())
    return value


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked outer fold hash mismatch")
    OUT.mkdir(parents=True, exist_ok=False)

    metadata_by_sample = {}
    for path in sorted((HEST / "metadata").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sample_id = canonical_sample(payload.get("Sample ID", ""))
        if sample_id:
            metadata_by_sample.setdefault(sample_id, []).append({
                "hest_id": path.stem, "metadata_path": str(path),
                "sample_id_raw": payload.get("Sample ID"),
                "disease_state": payload.get("disease_state"),
                "oncotree_code": payload.get("oncotree_code"),
                "subseries": payload.get("subseries"),
                "n_spots_under_tissue": payload.get("spots_under_tissue"),
                "license": payload.get("license"),
            })

    annotation_rows = []
    with zipfile.ZipFile(ANNOTATIONS) as archive:
        csv_members = sorted(name for name in archive.namelist() if name.endswith(".csv"))
        for member in csv_members:
            frame = pd.read_csv(archive.open(member), dtype=str)
            annotation_col = next((c for c in frame.columns
                                   if c.strip().lower().startswith("pathologist annotation")), None)
            if annotation_col is None and len(frame.columns) == 2 and frame.columns[0].strip().lower() == "barcode":
                annotation_col = frame.columns[1]
            if frame.columns[0].strip().lower() != "barcode" or annotation_col is None:
                raise ValueError(f"Unexpected annotation schema: {member}")
            frame = frame.rename(columns={annotation_col: "annotation"})
            match = re.search(r"Pathologist_Annotations_(.+)\.csv$", member)
            if not match:
                raise ValueError(f"Cannot parse annotated sample ID: {member}")
            sample_id = canonical_sample(match.group(1))
            matches = metadata_by_sample.get(sample_id, [])
            annotation_counts = frame["annotation"].fillna("<missing>").value_counts()
            for metadata in matches or [None]:
                hest_id = metadata["hest_id"] if metadata else None
                feature_path = FEATURES / f"{hest_id}.h5" if hest_id else None
                h5_keys, feature_shape, coord_shape, barcode_shape = None, None, None, None
                barcode_match = None
                feature_sha = None
                if feature_path and feature_path.is_file():
                    feature_sha = sha256(feature_path)
                    with h5py.File(feature_path, "r") as handle:
                        h5_keys = sorted(handle.keys())
                        feature_shape = list(handle["features"].shape) if "features" in handle else None
                        coord_key = next((k for k in ("coords", "coords_level0", "coordinates") if k in handle), None)
                        coord_shape = list(handle[coord_key].shape) if coord_key else None
                        barcode_shape = list(handle["barcode"].shape) if "barcode" in handle else None
                        if "barcode" in handle:
                            feature_barcodes = [x.decode() if isinstance(x, bytes) else str(x)
                                                for x in handle["barcode"][:]]
                            annotation_barcodes = frame["Barcode"].astype(str).tolist()
                            feature_set = set(feature_barcodes)
                            annotation_set = set(annotation_barcodes)
                            barcode_match = {
                                "feature_n": len(feature_barcodes), "annotation_n": len(annotation_barcodes),
                                "feature_unique": len(feature_set), "annotation_unique": len(annotation_set),
                                "intersection": len(feature_set & annotation_set),
                                "annotation_coverage": len(feature_set & annotation_set) / max(1, len(annotation_set)),
                                "feature_coverage": len(feature_set & annotation_set) / max(1, len(feature_set)),
                            }
                annotation_rows.append({
                    "annotation_member": member, "annotation_sample_id": sample_id,
                    "annotation_rows": len(frame),
                    "annotation_label_counts": json.dumps(annotation_counts.to_dict(), sort_keys=True),
                    "metadata_match_count": len(matches), "hest_id": hest_id,
                    "metadata": json.dumps(json_clean(metadata), sort_keys=True) if metadata else None,
                    "feature_path": str(feature_path) if feature_path else None,
                    "feature_exists": bool(feature_path and feature_path.is_file()),
                    "feature_sha256": feature_sha, "h5_keys": json.dumps(h5_keys),
                    "feature_shape": json.dumps(feature_shape), "coord_shape": json.dumps(coord_shape),
                    "barcode_shape": json.dumps(barcode_shape),
                    "barcode_match": json.dumps(barcode_match, sort_keys=True),
                })

    annotation_frame = pd.DataFrame(annotation_rows)
    annotation_frame.to_csv(OUT / "hest_annotation_feature_mapping.csv", index=False)

    master = pd.read_csv(MASTER, dtype={"case_id": str})
    subtype_col = "cbio_merged_subtype_label_name"
    counts = master[subtype_col].fillna("<missing>").value_counts(dropna=False).to_dict()
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    master = master.merge(folds, on="case_id", how="inner", validate="one_to_one")
    fold_support = (master.groupby(["fold", subtype_col], dropna=False).size()
                    .rename("n").reset_index())
    fold_support.to_csv(OUT / "cbio_subtype_support_by_fold.csv", index=False)
    summary = {
        "status": "W2_DATA_CONTRACT_AUDIT_COMPLETE",
        "outer_fold_sha256": sha256(FOLD_FILE),
        "hest_annotation_csv_count": int(annotation_frame["annotation_member"].nunique()),
        "hest_unique_annotation_sample_ids": int(annotation_frame["annotation_sample_id"].nunique()),
        "hest_annotation_mapping_rows": int(len(annotation_frame)),
        "hest_matched_metadata_and_feature_rows": int((annotation_frame["feature_exists"] == True).sum()),
        "hest_annotation_mapping": annotation_frame.to_dict(orient="records"),
        "cbio_subtype_counts_master": {str(k): int(v) for k, v in counts.items()},
        "cbio_subtype_counts_fold_subset": fold_support.to_dict(orient="records"),
        "source_sha256": {"annotation_zip": sha256(ANNOTATIONS), "master": sha256(MASTER),
                          "fold_file": sha256(FOLD_FILE)},
    }
    summary = json_clean(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "hest_annotation_mapping"},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
