#!/usr/bin/env python3
"""Official TCGA CMS labels: fold-local frozen-feature nested linear probes."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/datasets/public_datasets/zyb_data/CRC')
REV = ROOT / 'results/jbhi_major_revision_20261214'
FOLDS = ROOT / 'data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv'
LABELS = REV / 'wave2_subtypes_source_20261216/cms_labels_public_all.txt'
EMBED = REV / 'wave1_zero_shot/1B_5_tcga_frozen_embeddings'
ROUTE = REV / 'wave2_zero_shot/W2_1_tcga_route_probe_features_20261215'
FOLD_HASH = '7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589'
LABEL_HASH = '9ab613c855f0e31dfdcf417fd5c6f4dfb064cb482132855025e7e3eae7a881b1'
LABEL_COL = 'CMS_final_network_plus_RFclassifier_in_nonconsensus_samples'
CLASSES = ['CMS1', 'CMS2', 'CMS3', 'CMS4']
METHODS = {'R2P-MIL (bag)': 'r2p_mil', 'R2P-MIL (bag+20-pathway)': 'r2p_mil',
           'w/o Pathway': 'wo_pathway', 'TANGLE': 'tangle', 'Shuffled RNA': 'shuffled_rna'}
CS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def verify_status(root, expected_status):
    status = json.loads((root / 'run_status.json').read_text())
    require(status['status'] == expected_status, f'Incomplete features: {root}')
    require(status.get('target_data_read') is False if root == ROUTE else status.get('labels_read') is False,
            f'Feature generation read labels: {root}')
    hashes = status.get('output_sha256', {})
    if root == EMBED:
        hashes = {'embeddings.npz': status['embeddings_npz_sha256']}
    require(hashes, f'Missing feature hashes: {root}')
    for name, digest in hashes.items():
        require(sha256(root / name) == digest, f'Feature hash mismatch: {name}')
    return sha256(root / 'run_status.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-root', required=True, type=Path)
    args = parser.parse_args()
    out = args.out_root
    require(not out.exists(), 'Refusing to overwrite existing run')
    require(sha256(FOLDS) == FOLD_HASH and sha256(LABELS) == LABEL_HASH, 'Locked input hash mismatch')
    feature_hashes = [verify_status(EMBED, 'TCGA_FROZEN_IMAGE_EMBEDDINGS_COMPLETE'),
                      verify_status(ROUTE, 'W2_1_TCGAROUTE_FEATURES_COMPLETE')]
    out.mkdir(parents=True)
    protocol = {'status': 'LOCKED_BEFORE_LABEL_JOIN', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'source': 'Guinney et al. 2015; Synapse syn4978511 version 1',
                'label_sha256': LABEL_HASH, 'fold_sha256': FOLD_HASH, 'feature_status_sha256': feature_hashes,
                'label_column': LABEL_COL, 'dataset': 'tcga', 'matching': 'exact case_id; no imputation',
                'methods': list(METHODS), 'classes': CLASSES, 'seed': 20260715,
                'probe': 'StandardScaler + balanced L2 logistic regression, inner stratified 3-fold macro OvR AUC',
                'C_grid': CS, 'feature_scope': 'model fold f for both train and test; scaler and C fit only on outer train',
                'primary_estimator': 'unweighted outer-fold mean and sample SD of class OvR AUC and macro AUC',
                'secondary_estimator': 'raw pooled OOF OvR AUC; no test calibration',
                'script_sha256': sha256(Path(__file__))}
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'run_status.json', {'status': 'running'})
    try:
        folds = pd.read_csv(FOLDS, dtype={'case_id': str})
        require(len(folds) == 344 and not folds.case_id.duplicated().any() and set(folds.fold) == set(range(5)),
                'Malformed locked folds')
        ids = folds.case_id.tolist()
        labels = pd.read_csv(LABELS, sep='\t', dtype=str, keep_default_na=False)
        labels = labels.loc[labels.dataset.eq('tcga'), ['sample', LABEL_COL]].copy()
        require(not labels['sample'].duplicated().any(), 'Duplicate TCGA sample IDs')
        matched = folds.merge(labels, left_on='case_id', right_on='sample', how='left', validate='one_to_one')
        matched['label'] = matched[LABEL_COL].fillna('')
        matched['exclusion_reason'] = np.where(matched['label'].isin(CLASSES), '',
                                               np.where(matched['label'].eq(''), 'unmatched_or_missing', matched['label']))
        matched.to_csv(out / 'patient_label_audit.csv', index=False)
        matched.loc[matched.exclusion_reason.ne('')].to_csv(out / 'excluded_patients.csv', index=False)
        valid = matched.loc[matched.label.isin(CLASSES)].copy().set_index('case_id')
        require(set(valid.label) == set(CLASSES), 'Missing CMS class')
        archive = np.load(EMBED / 'embeddings.npz', allow_pickle=False)
        embed_ids = list(map(str, archive['case_ids'].tolist()))
        require(len(embed_ids) == len(ids) and set(embed_ids) == set(ids), 'Embedding roster mismatch')
        index = {case: i for i, case in enumerate(embed_ids)}
        order = [index[c] for c in ids]
        rows, predictions, support = [], [], []
        for fold in range(5):
            train = valid.loc[valid.fold.ne(fold)]
            test = valid.loc[valid.fold.eq(fold)]
            require(not (set(train.index) & set(test.index)), 'Outer fold overlap')
            require(train.label.value_counts().reindex(CLASSES).min() >= 3 and
                    test.label.value_counts().reindex(CLASSES).fillna(0).min() > 0, 'Insufficient class support')
            for cls in CLASSES:
                support.append({'fold': fold, 'class': cls, 'n_train': int(train.label.eq(cls).sum()),
                                'n_test': int(test.label.eq(cls).sum())})
            route = pd.read_csv(ROUTE / f'pathway_readouts_model_fold{fold}.csv')
            route = route.loc[route.route_variant.eq('learned_dot')]
            wide = route.pivot(index='case_id', columns='pathway', values='pathway_readout').reindex(ids)
            require(wide.shape == (344, 20) and np.isfinite(wide.to_numpy(float)).all(), 'Invalid route features')
            for method, prefix in METHODS.items():
                matrix = np.asarray(archive[f'{prefix}_fold{fold}'], dtype=np.float32)[order]
                if method == 'R2P-MIL (bag+20-pathway)':
                    matrix = np.concatenate([matrix, wide.to_numpy(np.float32)], axis=1)
                require(np.isfinite(matrix).all(), f'Nonfinite features: {method}/{fold}')
                X = pd.DataFrame(matrix, index=ids)
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
                pipe = Pipeline([('scale', StandardScaler()), ('model', LogisticRegression(
                    class_weight='balanced', solver='lbfgs', max_iter=5000, random_state=20260715 + fold))])
                search = GridSearchCV(pipe, {'model__C': CS}, cv=cv, scoring='roc_auc_ovr', n_jobs=1, error_score='raise')
                search.fit(X.loc[train.index].to_numpy(), train.label.to_numpy())
                classes = search.best_estimator_.named_steps['model'].classes_.tolist()
                require(set(classes) == set(CLASSES), 'Class order mismatch')
                probs = search.predict_proba(X.loc[test.index].to_numpy())
                scores = {f'auc_{cls}': float(roc_auc_score(test.label.eq(cls), probs[:, classes.index(cls)]))
                          for cls in CLASSES}
                rows.append({'method': method, 'fold': fold, 'n_train': len(train), 'n_test': len(test),
                             'best_C': float(search.best_params_['model__C']),
                             'macro_auroc': float(np.mean(list(scores.values()))), **scores})
                for i, case in enumerate(test.index):
                    predictions.append({'method': method, 'fold': fold, 'case_id': case, 'y_true': test.loc[case, 'label'],
                                        **{f'p_{cls}': float(probs[i, classes.index(cls)]) for cls in CLASSES}})
                print(f'Completed fold={fold} method={method}', flush=True)
        fm, pred = pd.DataFrame(rows), pd.DataFrame(predictions)
        require(not pred.duplicated(['method', 'case_id']).any(), 'Duplicate OOF predictions')
        summaries = []
        for method, group in fm.groupby('method', sort=False):
            subset = pred.loc[pred.method.eq(method)]
            record = {'method': method, 'n_folds': len(group), 'n_patients': len(subset)}
            for metric in ['macro_auroc', *[f'auc_{c}' for c in CLASSES]]:
                record[metric + '_fold_mean'] = float(group[metric].mean())
                record[metric + '_fold_sd'] = float(group[metric].std(ddof=1))
            pooled = [float(roc_auc_score(subset.y_true.eq(c), subset[f'p_{c}'])) for c in CLASSES]
            record['macro_auroc_pooled_oof'] = float(np.mean(pooled))
            for cls, auc in zip(CLASSES, pooled):
                record[f'auc_{cls}_pooled_oof'] = auc
            summaries.append(record)
        for name, frame in [('fold_metrics.csv', fm), ('oof_predictions.csv', pred),
                            ('class_support_by_fold.csv', pd.DataFrame(support)), ('summary.csv', pd.DataFrame(summaries))]:
            frame.to_csv(out / name, index=False, float_format='%.12g')
        hashes = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != 'run_status.json'}
        write_json(out / 'summary.json', {'status': 'COMPLETED', 'n_paired': len(folds), 'n_labeled': len(valid),
                   'class_counts': {c: int(valid.label.eq(c).sum()) for c in CLASSES},
                   'exclusion_counts': matched.loc[matched.exclusion_reason.ne(''), 'exclusion_reason'].value_counts().to_dict(),
                   'output_sha256': hashes, 'summary': summaries})
        write_json(out / 'run_status.json', {'status': 'COMPLETED', 'summary_sha256': sha256(out / 'summary.json')})
    except Exception as exc:
        write_json(out / 'run_status.json', {'status': 'FAILED', 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()
