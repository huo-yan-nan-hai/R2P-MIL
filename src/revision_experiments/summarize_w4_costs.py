#!/usr/bin/env python3
"""Account for measured training time without inventing missing phase timings."""
import hashlib
import json
from pathlib import Path

import pandas as pd

REV = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214")
OUT = REV / "wave4/compute_accounting_20261216_attempt1"
RUNS = {
    20260716: ["r2p_mil_attempt2", "w_o_pathway_attempt1", "tangle_attempt1",
               "abmil_attempt1", "wsi_only_attempt1"],
    20260717: ["r2p_mil_attempt1", "w_o_pathway_attempt1", "tangle_attempt1",
               "abmil_attempt1", "wsi_only_attempt1"],
}
METHODS = ["R2P-MIL", "w/o Pathway", "TANGLE", "ABMIL", "WSI-only"]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    rows, hashes = [], {}
    def read(path):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)
    for seed, suffixes in RUNS.items():
        for method, suffix in zip(METHODS, suffixes):
            root = REV / "wave4/W4_1" / f"seed_{seed}_{suffix}"
            costs = read(root / "compute_costs.csv")
            assert len(costs) == 5 and costs.fold_status.eq("completed").all()
            for row in costs.itertuples():
                fold = row.fold
                fine = sum(read(root / f"fold{fold}/fold_outputs/{task}_fold{fold}_history.csv")
                           .elapsed_seconds.sum() for task in ("msi_mantis", "tmb_continuous"))
                pre_path = root / f"fold{fold}/pretraining/fold{fold}_history.csv"
                pre = read(pre_path).elapsed_seconds.sum() if pre_path.exists() else None
                if method in ("ABMIL", "WSI-only"):
                    pre = 0.0
                rows.append(dict(method=method, seed=seed, fold=fold,
                                 combined_slot_seconds=row.elapsed_seconds,
                                 finetune_epoch_seconds=fine, pretrain_epoch_seconds=pre,
                                 pretrain_plus_overhead_seconds=row.elapsed_seconds - fine
                                 if pre is None else None,
                                 peak_allocated_gib=row.peak_gpu_allocated_bytes / 2**30))
    frame = pd.DataFrame(rows)
    assert (frame.combined_slot_seconds >= frame.finetune_epoch_seconds).all()
    OUT.mkdir(parents=True)
    frame.to_csv(OUT / "by_fold.csv", index=False)
    summary = frame.groupby(["method", "seed"], as_index=False).agg(
        combined_slot_seconds=("combined_slot_seconds", "sum"),
        finetune_epoch_seconds=("finetune_epoch_seconds", "sum"),
        pretrain_epoch_seconds=("pretrain_epoch_seconds", lambda x: x.sum(min_count=5)),
        pretrain_plus_overhead_seconds=("pretrain_plus_overhead_seconds", lambda x: x.sum(min_count=5)),
        peak_allocated_gib=("peak_allocated_gib", "max"))
    summary.to_csv(OUT / "by_seed.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps({
        "status": "PASS", "scope": "5 folds, MSI and continuous TMB; seeds 20260716/17",
        "timing": "Combined wall time includes concurrent GPU contention and IO. Epoch time sums omit setup and checkpoint overhead. Missing pretraining histories are not imputed; residual includes overhead.",
        "memory": "Peak PyTorch allocated memory, not total GPU memory.",
        "input_sha256": hashes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
