"""Compare our model setups using training data and fixed validation choices."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from analysis.prepare_data import build_preprocessor

SEED = 42
CV_ROWS = 20000
CV_FOLDS = 5
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)
ORDER = ['Core L2', 'Extended L2', 'Extended balanced L2',
         'Extended balanced L1', 'Extended balanced RF']



def logistic(l1=False, balanced=False):
    """Support both the established and newer sklearn penalty interfaces."""
    settings = dict(C=1.0, solver='saga' if l1 else 'lbfgs',
                    max_iter=2000, tol=1e-4 if l1 else 1e-6,
                    class_weight='balanced' if balanced else None,
                    random_state=SEED)
    signature = inspect.signature(LogisticRegression)
    if signature.parameters['penalty'].default == 'deprecated':
        settings['l1_ratio'] = 1.0 if l1 else 0.0
    else:
        settings['penalty'] = 'l1' if l1 else 'l2'
    return LogisticRegression(**settings)


def make_models():
    estimators = [logistic(), logistic(), logistic(balanced=True),
                  logistic(l1=True, balanced=True),
                  RandomForestClassifier(n_estimators=100, max_depth=10,
                                         class_weight='balanced', random_state=SEED,
                                         n_jobs=4)]
    return {
        name: Pipeline([('preprocess', build_preprocessor('core' if i == 0 else 'extended')),
                        ('model', estimator)])
        for i, (name, estimator) in enumerate(zip(ORDER, estimators))
    }


def as_records(frame):
    return json.loads(frame.to_json(orient='records', double_precision=15))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def score_predictions(labels, probability, threshold):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), accuracy=float(accuracy_score(labels, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                precision=float(precision_score(labels, predicted, zero_division=0)),
                recall=float(recall_score(labels, predicted, zero_division=0)),
                f1=float(f1_score(labels, predicted, zero_division=0)),
                average_precision=float(average_precision_score(labels, probability)),
                roc_auc=float(roc_auc_score(labels, probability)),
                brier=float(brier_score_loss(labels, probability)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def select_threshold(labels, probability):
    rows = [{'threshold': float(t),
             'precision': float(precision_score(labels, probability >= t, zero_division=0)),
             'recall': float(recall_score(labels, probability >= t, zero_division=0)),
             'f1': float(f1_score(labels, probability >= t, zero_division=0))}
            for t in THRESHOLDS]
    table = pd.DataFrame(rows)
    selected = table.sort_values(['f1', 'threshold'], ascending=[False, False]).iloc[0]
    return float(selected.threshold), table


def cv_benchmark(models, training):
    X_train, y_train = training
    if len(X_train) > CV_ROWS:
        X_cv, _, y_cv, _ = train_test_split(X_train, y_train, train_size=CV_ROWS,
                                           stratify=y_train, random_state=SEED)
    else:
        X_cv, y_cv = X_train, y_train
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, pipeline in models.items():
        print(f'Cross-validation: {name} ({len(X_cv):,} training-only rows)', flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            result = cross_validate(clone(pipeline), X_cv, y_cv, cv=cv, n_jobs=1,
                                    scoring={'ap': 'average_precision', 'roc_auc': 'roc_auc',
                                             'accuracy': 'accuracy'}, error_score='raise')
        row = {'model': name, 'cv_rows': len(X_cv), 'cv_folds': CV_FOLDS}
        for metric in ['ap', 'roc_auc', 'accuracy']:
            row[f'{metric}_mean'] = float(np.mean(result[f'test_{metric}']))
            row[f'{metric}_std'] = float(np.std(result[f'test_{metric}'], ddof=1))
            row[f'{metric}_folds'] = result[f'test_{metric}'].tolist()
        rows.append(row)
    return pd.DataFrame(rows), {'n': len(X_cv), 'positives': int(y_cv.sum()),
        'index_sha256': hashlib.sha256(np.asarray(X_cv.index, dtype='<i8').tobytes()).hexdigest()}


def fit_and_validate(models, splits):
    X_train, y_train = splits['train']
    X_val, y_val = splits['validation']
    fitted, validation_probabilities, threshold_tables, rows = {}, {}, {}, []
    for name, pipeline in models.items():
        print(f'Full training fit: {name} ({len(X_train):,} rows)', flush=True)
        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_val)[:, 1]
        threshold, table = select_threshold(y_val, probability)
        row = {'model': name, **score_predictions(y_val, probability, threshold),
               'fit_and_validation_seconds': perf_counter() - start}
        fitted[name] = pipeline
        validation_probabilities[name] = probability
        threshold_tables[name] = table
        rows.append(row)
    validation = pd.DataFrame(rows)
    # Stable sorting preserves ORDER for an exact AP tie. No test scores are used.
    champion = validation.sort_values('average_precision', ascending=False,
                                      kind='stable').iloc[0]['model']
    print(f'Validation AP selected: {champion}', flush=True)
    return fitted, validation_probabilities, threshold_tables, validation, champion


def evaluate_test(fitted, validation, splits):
    X_test, y_test = splits['test']
    probabilities, rows = {}, []
    for name in ORDER:
        probability = fitted[name].predict_proba(X_test)[:, 1]
        threshold = float(validation.set_index('model').loc[name, 'threshold'])
        probabilities[name] = probability
        for operating_point, value in [('default 0.50', 0.5), ('validation F1', threshold)]:
            rows.append({'model': name, 'operating_point': operating_point,
                         **score_predictions(y_test, probability, value)})
    constant = np.zeros(len(y_test), dtype=float)
    probabilities['Always negative'] = constant
    rows.append({'model': 'Always negative', 'operating_point': 'constant negative',
                 **score_predictions(y_test, constant, .5)})
    return pd.DataFrame(rows), probabilities
