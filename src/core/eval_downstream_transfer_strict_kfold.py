#!/usr/bin/env python3
from __future__ import annotations
import os

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
except Exception:
    CoxPHSurvivalAnalysis = None
    concordance_index_censored = None

import train_molecular_guided_repr as mol


CRC_ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
DEFAULT_OUT = CRC_ROOT / "results" / "tcga_downstream_transfer_strict_kfold_allpatch_20260710"
EXPECTED_HALLMARK_N = int(os.environ.get("TCGA_CRC_EXPECTED_HALLMARK_N", "50"))

BINARY_TASKS = {
    "msi_mantis": "msi_mantis_label",
    "ajcc_early_late": "ajcc_early_late_label",
    "tmb_tertile": "tmb_tertile_label",
    "mutation_apc": "mutation_apc_label",
    "mutation_kras": "mutation_kras_label",
    "mutation_tp53": "mutation_tp53_label",
    "mutation_pik3ca": "mutation_pik3ca_label",
    "mutation_braf": "mutation_braf_label",
    "mutation_smad4": "mutation_smad4_label",
    "cbio_cin_vs_non_cin": "cbio_cin_vs_non_cin_label",
    "cbio_msi_vs_non_msi": "cbio_msi_vs_non_msi_label",
    "cbio_gs_vs_cin": "cbio_gs_vs_cin_label",
}
SURV_TIME = "overall_survival_os_days_num"
SURV_EVENT = "overall_survival_os_event_num"



def load_pathway_targets(case_ids: list[str]) -> pd.DataFrame:
    path = STEP2 / "pathway_targets_paired_raw.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Hallmark pathway target file not found: {path}. "
            "Set TCGA_CRC_STEP2_DIR to the Hallmark/HVG step2 directory."
        )
    df = pd.read_csv(path)
    if "case_id" in df.columns:
        df = df.set_index("case_id")
    missing = [cid for cid in case_ids if cid not in df.index]
    if missing:
        raise KeyError(f"{len(missing)} case_ids missing from Hallmark pathway targets, first={missing[:5]}")
    if df.shape[1] != EXPECTED_HALLMARK_N or not all(str(c).startswith("HALLMARK_") for c in df.columns):
        raise ValueError(
            f"Expected {EXPECTED_HALLMARK_N} MSigDB Hallmark columns, got shape={df.shape}, "
            f"first_cols={list(df.columns[:5])}"
        )
    return df.loc[case_ids]

def pearson_by_col(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    out = []
    for j in range(y_true.shape[1]):
        a = y_true[:, j] - y_true[:, j].mean()
        b = y_pred[:, j] - y_pred[:, j].mean()
        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
        out.append(float(np.sum(a * b) / denom) if denom > 0 else 0.0)
    return np.asarray(out, dtype=np.float64)


def split_inner_train_val(cases: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    if val_fraction <= 0:
        return list(cases), []
    rng = np.random.default_rng(seed)
    shuffled = np.array(list(cases), dtype=object)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    n_val = max(1, min(len(shuffled) - 1, n_val))
    val_cases = sorted(str(x) for x in shuffled[:n_val])
    train_cases = sorted(str(x) for x in shuffled[n_val:])
    return train_cases, val_cases


def fit_fold_encoder(args, encoder: str, method: str, fold: int, device: torch.device) -> dict:
    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    paired_cases = fold_df["case_id"].tolist()
    pathway_raw = load_pathway_targets(paired_cases)
    gene_raw = pd.read_csv(STEP2 / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", index_col=0)
    gene_raw = gene_raw.loc[paired_cases]

    outer_train_cases = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
    test_cases = fold_df.loc[fold_df["fold"] == fold, "case_id"].tolist()
    if args.no_early_stopping:
        inner_train_cases, val_cases = list(outer_train_cases), []
    else:
        inner_train_cases, val_cases = split_inner_train_val(
            outer_train_cases,
            float(args.inner_val_fraction),
            int(args.seed + 1009 * fold),
        )

    norm_cases = inner_train_cases if val_cases else outer_train_cases
    p_mean, p_std = mol.zscore_fit(pathway_raw.loc[norm_cases].to_numpy(np.float64))
    g_mean, g_std = mol.zscore_fit(gene_raw.loc[norm_cases].to_numpy(np.float64))

    p_train = ((pathway_raw.loc[inner_train_cases].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)
    g_train = ((gene_raw.loc[inner_train_cases].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)
    p_val = ((pathway_raw.loc[val_cases].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32) if val_cases else None
    g_val = ((gene_raw.loc[val_cases].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32) if val_cases else None
    p_test = ((pathway_raw.loc[test_cases].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)

    cache = mol.CaseFeatureCache(manifest, encoder, args.max_patches, args.seed + fold, resample_each_epoch=not bool(args.no_resample_patches_each_epoch))
    sample_path = [p for p in str(manifest.iloc[0][mol.FEATURE_KEYS[encoder]]).split(";") if p][0]
    import h5py

    with h5py.File(sample_path, "r") as f:
        in_dim = int(f["features"].shape[1])

    local_args = argparse.Namespace(**vars(args))
    local_args.encoder = encoder
    local_args.method = method
    local_args.early_stopping = not bool(args.no_early_stopping)
    model, gene_enc, opt = mol.build_models(
        local_args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device
    )
    train_info = mol.train_loop(
        local_args,
        model,
        gene_enc,
        opt,
        cache,
        inner_train_cases,
        torch.from_numpy(p_train).to(device),
        torch.from_numpy(g_train).to(device),
        device,
        args.seed + fold,
        {
            "stage": "strict_kfold",
            "fold": int(fold),
            "source": f"{encoder}_{method}",
            "n_outer_train": int(len(outer_train_cases)),
            "n_inner_train": int(len(inner_train_cases)),
            "n_inner_val": int(len(val_cases)),
        },
        val_cases=val_cases,
        p_val=torch.from_numpy(p_val).to(device) if p_val is not None else None,
        g_val=torch.from_numpy(g_val).to(device) if g_val is not None else None,
    )

    train_emb, train_pred = mol.embed_cases(model, cache, outer_train_cases, device)
    test_emb, test_pred = mol.embed_cases(model, cache, test_cases, device)
    fold_pearson = pearson_by_col(p_test, test_pred)
    return {
        "train_cases": outer_train_cases,
        "test_cases": test_cases,
        "train_embedding": train_emb,
        "test_embedding": test_emb,
        "fold_pathway_mean_pearson": float(fold_pearson.mean()),
        "fold_pathway_pearson": fold_pearson.tolist(),
        "n_inner_train": int(len(inner_train_cases)),
        "n_inner_val": int(len(val_cases)),
        "train_info": train_info,
    }


def append_fold_metrics(rows, source, fold, xtr, xte, train_cases, test_cases, meta):
    """Fit the same light heads on train-fold embeddings, score the held-out fold.
    Shared by molecular-guided encoders and the raw mean-pool baseline so the only
    thing that differs across sources is the slide representation."""
    for task, col in BINARY_TASKS.items():
        ytr = meta.loc[train_cases, col]
        yte = meta.loc[test_cases, col]
        tr_mask, te_mask = ytr.notna().values, yte.notna().values
        auc = eval_binary_fold(
            xtr[tr_mask], xte[te_mask],
            ytr[tr_mask].astype(int).values, yte[te_mask].astype(int).values,
        )
        if auc is not None:
            rows.append({
                "source": source, "task": task, "metric": "auc", "fold": int(fold),
                "value": auc, "n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum()),
                "n_pos_train": int(ytr[tr_mask].astype(int).sum()),
                "n_pos_test": int(yte[te_mask].astype(int).sum()),
            })

    ttr, tte = meta.loc[train_cases, SURV_TIME], meta.loc[test_cases, SURV_TIME]
    etr, ete = meta.loc[train_cases, SURV_EVENT], meta.loc[test_cases, SURV_EVENT]
    tr_mask = (ttr.notna() & etr.notna()).values
    te_mask = (tte.notna() & ete.notna()).values
    cidx = eval_survival_fold(
        xtr[tr_mask], xte[te_mask],
        ttr[tr_mask].astype(float).values, tte[te_mask].astype(float).values,
        etr[tr_mask].astype(int).values, ete[te_mask].astype(int).values,
    )
    if cidx is not None:
        rows.append({
            "source": source, "task": "overall_survival", "metric": "c_index",
            "fold": int(fold), "value": cidx,
            "n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum()),
            "n_event_train": int(etr[tr_mask].astype(int).sum()),
            "n_event_test": int(ete[te_mask].astype(int).sum()),
        })


def eval_raw_baseline(encoder, fold_df, meta, rows):
    """Raw mean-pooled patch features (no encoder training) evaluated under the
    exact same fold split and light heads as the molecular-guided encoders."""
    data = np.load(STEP1 / f"wsi_case_mean_embedding_{encoder}.npz", allow_pickle=True)
    cids = [str(x) for x in data["case_id"]]
    row = {c: i for i, c in enumerate(cids)}
    emb = data["embedding"].astype(np.float64)
    source = f"raw_{encoder}_strict"
    for fold in sorted(fold_df["fold"].unique()):
        train_cases = [c for c in fold_df.loc[fold_df["fold"] != fold, "case_id"] if c in row]
        test_cases = [c for c in fold_df.loc[fold_df["fold"] == fold, "case_id"] if c in row]
        xtr = np.vstack([emb[row[c]] for c in train_cases])
        xte = np.vstack([emb[row[c]] for c in test_cases])
        append_fold_metrics(rows, source, int(fold), xtr, xte, train_cases, test_cases, meta)


def eval_binary_fold(xtr, xte, ytr, yte) -> float | None:
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    scaler = StandardScaler().fit(xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(xtr), ytr)
    prob = clf.predict_proba(scaler.transform(xte))[:, 1]
    return float(roc_auc_score(yte, prob))


def eval_survival_fold(xtr, xte, ttr, tte, etr, ete, n_pca: int = 16) -> float | None:
    if CoxPHSurvivalAnalysis is None or concordance_index_censored is None:
        return None
    if etr.sum() == 0 or ete.sum() == 0:
        return None
    scaler = StandardScaler().fit(xtr)
    xtr = scaler.transform(xtr)
    xte = scaler.transform(xte)
    comps = min(n_pca, xtr.shape[1], xtr.shape[0] - 1)
    if comps < 1:
        return None
    pca = PCA(n_components=comps).fit(xtr)
    xtr = pca.transform(xtr)
    xte = pca.transform(xte)
    y_tr = np.array([(bool(ev), tt) for ev, tt in zip(etr, ttr)], dtype=[("event", bool), ("time", float)])
    try:
        model = CoxPHSurvivalAnalysis(alpha=1.0).fit(xtr, y_tr)
        risk = model.predict(xte)
        return float(concordance_index_censored(ete.astype(bool), tte, risk)[0])
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoders", nargs="+", default=["crc_dsp", "uni2h"], choices=["crc_dsp", "uni2h"])
    parser.add_argument("--methods", nargs="+", default=["both"], choices=["pathway", "align", "both", "hier"])
    parser.add_argument("--include_raw", action="store_true", help="also evaluate raw mean-pool baseline under the same folds")
    parser.add_argument("--raw_only", action="store_true", help="only evaluate raw baseline, skip encoder training")
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_patches", type=int, default=0, help="0 means all patches")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--align_weight", type=float, default=1.0)
    parser.add_argument("--align_queue_size", type=int, default=0, help="memory-bank negatives for InfoNCE; 0 disables the queue")
    parser.add_argument("--pathway_aware_infonce", action="store_true", help="mask highly pathway-similar in-batch cases as false negatives in InfoNCE")
    parser.add_argument("--pathway_false_negative_threshold", type=float, default=0.9, help="cosine threshold on normalized pathway targets for false-negative masking")
    parser.add_argument("--pathway_min_negatives", type=int, default=2, help="minimum in-batch negatives kept per case after pathway-aware masking")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--progress", action="store_true", help="show tqdm progress bars for molecular-guided training folds")
    parser.add_argument("--inner_val_fraction", type=float, default=0.15, help="fraction of each outer-train fold reserved for validation")
    parser.add_argument("--patience", type=int, default=8, help="early stopping patience on inner validation molecular loss")
    parser.add_argument("--min_delta", type=float, default=1e-4, help="minimum validation-loss improvement for early stopping")
    parser.add_argument("--no_early_stopping", action="store_true", help="disable inner validation early stopping")
    parser.add_argument("--no_resample_patches_each_epoch", action="store_true", help="disable epoch-wise random patch bag resampling during training")
    args = parser.parse_args()

    mol.set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_df = pd.read_csv(FOLD_FILE)
    master = pd.read_csv(STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    label_cols = list(BINARY_TASKS.values()) + [SURV_TIME, SURV_EVENT]
    meta = fold_df[["case_id", "fold"]].join(master[label_cols], on="case_id").set_index("case_id")

    rows = []
    fold_details = []

    if args.include_raw or args.raw_only:
        for encoder in args.encoders:
            eval_raw_baseline(encoder, fold_df, meta, rows)
            print(f"raw/{encoder} done", flush=True)

    if not args.raw_only:
        for encoder in args.encoders:
            for method in args.methods:
                source = f"{encoder}_{method}_strict_allpatch"
                for fold in sorted(fold_df["fold"].unique()):
                    res = fit_fold_encoder(args, encoder, method, int(fold), device)
                    train_cases, test_cases = res["train_cases"], res["test_cases"]
                    xtr, xte = res["train_embedding"], res["test_embedding"]
                    fold_details.append({
                        "source": source,
                        "fold": int(fold),
                        "pathway_mean_pearson": res["fold_pathway_mean_pearson"],
                    })
                    print(
                        f"{encoder}/{method} fold-{int(fold) + 1} downstream done: "
                        f"pathway_pearson={mol.fmt_float(res['fold_pathway_mean_pearson'])}",
                        flush=True,
                    )
                    append_fold_metrics(rows, source, int(fold), xtr, xte, train_cases, test_cases, meta)

    detail = pd.DataFrame(rows)
    detail.to_csv(out_dir / "strict_downstream_detail.csv", index=False)
    pd.DataFrame(fold_details).to_csv(out_dir / "strict_pathway_fold_detail.csv", index=False)
    summary = (
        detail.groupby(["source", "task", "metric"])["value"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values(["source", "task"])
    )
    summary.to_csv(out_dir / "strict_downstream_summary.csv", index=False)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args) | {"device": str(device)}, indent=2))
    print(summary.to_string(index=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
