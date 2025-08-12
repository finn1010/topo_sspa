import argparse
import os
import logging
import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, matthews_corrcoef,
    precision_recall_curve, f1_score
)
from joblib import Parallel, delayed, Memory, parallel_backend

import sys
sys.path.append('/Users/finnkane/Desktop/topo_sspa_finn')
import topo_sspa
import sspa

def best_f1_threshold(y_true, y_pred_probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    return thresholds[np.argmax(f1_scores)]

def get_scores(y_true, y_pred_probs):
    threshold = best_f1_threshold(y_true, y_pred_probs)
    y_pred = (y_pred_probs > threshold).astype(int)
    return {
        'roc_auc': roc_auc_score(y_true, y_pred_probs),
        'average_precision': average_precision_score(y_true, y_pred_probs),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'mcc': matthews_corrcoef(y_true, y_pred)
    }

def evaluate_pipeline(name, pipeline, X, y, cv_seed, k_cv):
    kf = KFold(n_splits=k_cv, shuffle=True, random_state=cv_seed)
    all_importances = []

    with parallel_backend("loky", n_jobs=1):
        for train_idx, test_idx in kf.split(X):
            X_train, y_train = X.iloc[train_idx], y[train_idx]

            pipeline.fit(X_train, y_train)

            scorer_step = pipeline.named_steps['pathway_scorer']
            X_features = scorer_step.transform(X_train)
            feature_names = X_features.columns

            classifier = pipeline.named_steps['classifier']
            coefs = np.abs(classifier.coef_).flatten()

            pathway_importance = {}
            for coef, feature_name in zip(coefs, feature_names):
                pathway_importance[feature_name] = pathway_importance.get(feature_name, 0) + coef

            all_importances.append(pathway_importance)

    if all_importances:
        importance_df = pd.DataFrame(all_importances).fillna(0)
        mean_importance = importance_df.mean().to_dict()
    else:
        mean_importance = {}

    probs = cross_val_predict(
        pipeline, X, y,
        cv=kf,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    return name, get_scores(y, probs), mean_importance



def main():
    parser = argparse.ArgumentParser(description="Run cross-validation with specified parameters.")
    parser.add_argument("--dataset_name", type=str, default="covid19")
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--k_cv", type=int, default=5)
    parser.add_argument("--network_method", type=str, default="structure")
    parser.add_argument("--min_entity", type=int, default=5)
    parser.add_argument("--dr_method", type=str, default="pca")
    parser.add_argument("--save_path", type=str, default="./results")
    parser.add_argument("--save_name", type=str, default="results")
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--phenotype", type=str)

    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)

    logging.basicConfig(
        filename=os.path.join(args.save_path, f'log_{args.dataset_name}_{args.save_name}_{args.min_entity}.log'),
        filemode='w', level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info(f"Arguments: {args}")

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_dir = os.path.join(base_dir, 'data', 'final_study_data')
    df = pd.read_csv(os.path.join(data_dir, f'{args.dataset_name}_data_df.csv'), index_col=0)
    meta_df = pd.read_csv(os.path.join(data_dir, f'{args.dataset_name}_meta_df.csv'), index_col=0)
    smiles_df = pd.read_csv(os.path.join(data_dir, f'{args.dataset_name}_chebi2smiles.csv'), index_col=0, dtype='object')
    id2smiles = dict(zip(smiles_df['ChEBI'], smiles_df['SMILES']))

    le = LabelEncoder()
    y = le.fit_transform(meta_df[args.phenotype].values)

    preprocessing_pipeline = Pipeline([
        ('imputer', KNNImputer()),
        ('log_transform', FunctionTransformer(lambda x: np.log2(np.where(x > 0, x, 1e-6)), validate=False)),
        ('scaler', StandardScaler())
    ])
    col_thresh = df.shape[0] * 0.5
    row_thresh = df.shape[1] * 0.5
    X_masked = df.mask(df == 0, np.nan)
    X_filtered = X_masked.dropna(axis=1, thresh=int(col_thresh))
    valid_rows = X_filtered.notna().sum(axis=1) >= int(row_thresh)
    # X_proc = pd.DataFrame(
    #     preprocessing_pipeline.fit_transform(X_filtered[valid_rows]),
    #     index=X_filtered[valid_rows].index,
    #     columns=X_filtered[valid_rows].columns
    # )
    X_proc = X_filtered[valid_rows]

    y_filtered = y[valid_rows]

    pathway_df = sspa.process_reactome(organism='Homo sapiens')

    memory = Memory(os.path.join(args.save_path, "joblib_cache"), verbose=0)

    def make_pipeline(mode_method, num_modes):
        estimator = topo_sspa.CvCompatEstTopo(
            prs_pipeline=preprocessing_pipeline,
            network_method=args.network_method,
            pathway_df=pathway_df,
            dr_method=args.dr_method,
            min_entity=args.min_entity,
            destroy_topology=False,
            id2smiles=id2smiles,
            num_mode_method=mode_method,
            global_num_modes=num_modes
        )
        return Pipeline([
            ('pathway_scorer', estimator),
            ('classifier', LogisticRegression(penalty='l1', solver='saga', max_iter=1000))
        ])

    pipelines = {
        'sspa': Pipeline([
            ('pathway_scorer', topo_sspa.CvCompatEstSspa(
                prs_pipeline=preprocessing_pipeline,
                pathway_df=pathway_df,
                dr_method=args.dr_method,
                min_entity=args.min_entity
            )),
            ('classifier', LogisticRegression(penalty='l1', solver='saga', max_iter=1000))
        ])
    }

    mode_variants = {
        'all': ('all', 0),
        'knee': ('knee', 0),
        '1_mode': ('set_amount', 1),
        '2_mode': ('set_amount', 2),
        '3_mode': ('set_amount', 3),
        '4_mode': ('set_amount', 4)
    }

    for name, (mode_method, num_modes) in mode_variants.items():
        pipelines[name] = make_pipeline(mode_method, num_modes)

    results = Parallel(n_jobs=3, backend="loky", max_nbytes=None)(
        delayed(evaluate_pipeline)(
            name, pipe, X_proc, y_filtered, args.base_seed + trial, args.k_cv
        )
        for trial in range(args.n_trials)
        for name, pipe in pipelines.items()
    )

    results_df = pd.DataFrame([
        dict(trial=trial, method=name, **scores)
        for trial in range(args.n_trials)
        for name, scores, importance in results[trial * len(pipelines):(trial + 1) * len(pipelines)]
    ])

    importance_dicts = [
        dict(trial=trial, method=name, **importance)
        for trial in range(args.n_trials)
        for name, scores, importance in results[trial * len(pipelines):(trial + 1) * len(pipelines)]
    ]

    importance_df = pd.DataFrame(importance_dicts)


    results_df.to_csv(os.path.join(args.save_path, f"{args.save_name}_scores.csv"), index=False)
    importance_df.to_csv(os.path.join(args.save_path, f"{args.save_name}_pathway_importance.csv"), index=False)

    print(f"\nSaved results to {args.save_path}")


    out_path = os.path.join(args.save_path, f"{args.save_name}.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")

if __name__ == "__main__":
    main()
