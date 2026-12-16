#!/usr/bin/env python3
"""Independent patient/label, fold, probability and metric audit for CMS probes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/datasets/public_datasets/zyb_data/CRC')
REV = ROOT / 'results/jbhi_major_revision_20261214'
FOLDS = ROOT / 'data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv'
SOURCE = REV / 'wave2_subtypes_source_20261216/cms_labels_public_all.txt'
LABEL_HASH = '9ab613c855f0e31dfdcf417fd5c6f4dfb064cb482132855025e7e3eae7a881b1'
FOLD_HASH = '7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589'
LABEL_COL = 'CMS_final_network_plus_RFclassifier_in_nonconsensus_samples'
CLASSES = ['CMS1', 'CMS2', 'CMS3', 'CMS4']
METHODS = {'R2P-MIL (bag)', 'R2P-MIL (bag+20-pathway)', 'w/o Pathway', 'TANGLE', 'Shuffled RNA'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    check(np.isfinite(a) and np.isfinite(b) and abs(a - b) < 1e-9, f'Metric mismatch: {a} != {b}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    check(not a.output.exists(), 'Refusing to overwrite audit')
    root = a.run_root
    check(sha(SOURCE) == LABEL_HASH and sha(FOLDS) == FOLD_HASH, 'Source or fold hash mismatch')
    status = json.loads((root / 'run_status.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    check(status['status'] == summary['status'] == 'COMPLETED' and
          status['summary_sha256'] == sha(root / 'summary.json'), 'Incomplete or changed summary')
    for name, digest in summary['output_sha256'].items():
        check(sha(root / name) == digest, f'Hash mismatch: {name}')
    folds = pd.read_csv(FOLDS, dtype={'case_id': str})
    labels = pd.read_csv(SOURCE, sep='\t', dtype=str, keep_default_na=False)
    labels = labels.loc[labels.dataset.eq('tcga'), ['sample', LABEL_COL]]
    joined = folds.merge(labels, left_on='case_id', right_on='sample', how='left', validate='one_to_one')
    valid = joined.loc[joined[LABEL_COL].isin(CLASSES)].set_index('case_id')
    excluded = joined.loc[~joined[LABEL_COL].isin(CLASSES)]
    reported_excluded = pd.read_csv(root / 'excluded_patients.csv')
    check(set(excluded.case_id) == set(reported_excluded.case_id), 'Exclusion mismatch')
    pred = pd.read_csv(root / 'oof_predictions.csv')
    metrics = pd.read_csv(root / 'fold_metrics.csv')
    means = pd.read_csv(root / 'summary.csv').set_index('method')
    check(set(pred.method) == METHODS and set(means.index) == METHODS and len(metrics) == 25,
          'Method or fold count mismatch')
    check(not pred.duplicated(['method', 'case_id']).any(), 'Duplicate OOF patient')
    for method in METHODS:
        part = pred.loc[pred.method.eq(method)].set_index('case_id')
        check(set(part.index) == set(valid.index), f'OOF coverage mismatch: {method}')
        check(part.y_true.eq(valid.loc[part.index, LABEL_COL]).all() and
              part.fold.eq(valid.loc[part.index, 'fold']).all(), f'Label/fold mismatch: {method}')
        probs = part[[f'p_{c}' for c in CLASSES]].to_numpy(float)
        check(np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all() and
              np.allclose(probs.sum(axis=1), 1, atol=1e-9), 'Invalid probabilities')
        for fold in range(5):
            f = part.loc[part.fold.eq(fold)]
            row = metrics.loc[metrics.method.eq(method) & metrics.fold.eq(fold)]
            check(len(row) == 1 and int(row.iloc[0].n_test) == len(f), 'Fold metric coverage mismatch')
            aucs = []
            for c in CLASSES:
                auc = roc_auc_score(f.y_true.eq(c), f[f'p_{c}'])
                close(auc, row.iloc[0][f'auc_{c}'])
                aucs.append(auc)
            close(np.mean(aucs), row.iloc[0].macro_auroc)
        group = metrics.loc[metrics.method.eq(method)]
        for metric in ['macro_auroc', *[f'auc_{c}' for c in CLASSES]]:
            close(group[metric].mean(), means.loc[method, metric + '_fold_mean'])
            close(group[metric].std(ddof=1), means.loc[method, metric + '_fold_sd'])
        pooled = [roc_auc_score(part.y_true.eq(c), part[f'p_{c}']) for c in CLASSES]
        close(np.mean(pooled), means.loc[method, 'macro_auroc_pooled_oof'])
        for c, value in zip(CLASSES, pooled):
            close(value, means.loc[method, f'auc_{c}_pooled_oof'])
    result = {'status': 'PASS_W2_2_OFFICIAL_CMS_AUDIT', 'n_paired': len(folds), 'n_labeled': len(valid),
              'n_excluded': len(excluded), 'n_oof_rows': len(pred), 'n_fold_method_rows': len(metrics),
              'n_hashes_verified': len(summary['output_sha256']), 'summary_sha256': sha(root / 'summary.json'),
              'label_sha256': LABEL_HASH, 'fold_sha256': FOLD_HASH, 'script_sha256': sha(Path(__file__))}
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
