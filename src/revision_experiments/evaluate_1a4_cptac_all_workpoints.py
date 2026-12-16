#!/usr/bin/env python3
"""Join CPTAC labels only after locked frozen inference; report both workpoints."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from infer_1a4_cptac_missing_msi import ROOT, REV, BASE, OUT, sha

DEST = REV / "wave1_local_stats/1A_4_cptac_all_workpoints_20261216_attempt1"


def point(y, p, threshold):
    pred = p >= threshold
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    tn, fn = int((~pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    return dict(threshold=threshold, sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                npv=tn/(tn+fn) if tn+fn else np.nan, tp=tp, fp=fp, tn=tn, fn=fn)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert protocol["status"] == "PASS" and protocol["target_labels_read"] is False
    for name, h in protocol["output_sha256"].items():
        assert sha(OUT / name) == h
    extra = pd.read_csv(OUT / "predictions.csv")
    manifest_path = ROOT / "data/cptac_coad_downstream_20260801/cptac_coad_wsi_task_manifest.csv"
    manifest = pd.read_csv(manifest_path)[["case_id", "patient_id"]].drop_duplicates()
    assert len(manifest) == 106 and not manifest.case_id.duplicated().any()
    extra = extra.merge(manifest, on="case_id", validate="many_to_one")
    extra = extra.drop(columns="case_id").rename(columns={"patient_id": "case_id"})
    old_path = BASE / "cptac_binary_comparator_eval_20261013/predictions_patient_average.csv"
    old = pd.read_csv(old_path).query("task == 'msi_mantis'")
    labels = old[["patient_id", "y_true"]].drop_duplicates().rename(columns={"patient_id": "case_id"})
    assert len(labels) == 105 and not labels.case_id.duplicated().any()
    extra = extra.merge(labels, on="case_id", how="inner", validate="many_to_one")
    assert len(extra) == 210
    from run_1b1_paip_zero_shot import source_threshold
    records = []
    for method in sorted(set(old.method) | set(extra.method)):
        if method in set(extra.method):
            frame = extra[extra.method == method]
            y, p = frame.y_true.to_numpy(int), frame.probability.to_numpy(float)
            threshold = float(frame.source_threshold.iloc[0])
        else:
            frame = old[old.method == method]
            y, p = frame.y_true.to_numpy(int), frame.probability.to_numpy(float)
            relative = {"R2P-MIL": "r2p_foldlocal", "TANGLE": "tangle_official_foldlocal",
                        "ABMIL": "abmil", "WSI-only": "wsi_only_matched"}[method]
            threshold, _ = source_threshold(relative)
        assert len(y) == 105 and y.sum() == 24
        _, tpr, th = roc_curve(y, p, drop_intermediate=False)
        target = float(th[(tpr >= .95) & np.isfinite(th)].max())
        for kind, cutoff in [("fixed_source", threshold), ("cohort_descriptive_95sens", target)]:
            records.append(dict(method=method, workpoint=kind, n=len(y), positive=int(y.sum()),
                                auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                                **point(y, p, cutoff)))
    DEST.mkdir(parents=True)
    pd.DataFrame(records).to_csv(DEST / "workpoints.csv", index=False)
    (DEST / "protocol.json").write_text(json.dumps(dict(status="PASS", input_sha256={
        str(old_path): sha(old_path), str(manifest_path): sha(manifest_path),
        str(OUT / "protocol.json"): sha(OUT / "protocol.json")},
        rule="Source threshold is fixed from TCGA OOF. Target ROC point is descriptive only, not a deployable threshold.",
        output_sha256=sha(DEST / "workpoints.csv")), indent=2) + "\n")


if __name__ == "__main__":
    main()
