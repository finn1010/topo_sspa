import json
import requests
from tqdm import tqdm
import pickle

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    f1_score,make_scorer, balanced_accuracy_score, precision_score,
    recall_score, classification_report, confusion_matrix,
    make_scorer, roc_auc_score, adjusted_rand_score)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.impute import KNNImputer

from sklearn.utils import shuffle
from scipy import stats
import math

import sspa
import gseapy

import seaborn as sns
import matplotlib.pyplot as plt
from utils import parse_factors, sort_pathways, effect_sizes, top_components

refmet = pd.read_csv('/Users/finnkane/Desktop/topo_sspa_finn/data/QmDiab/refmet.csv')

with open('/Users/finnkane/Desktop/topo_sspa_finn/workbench/metabs_intersect.json', 'r') as f:
    st_id_intersect = json.load(f)

with open("/Users/finnkane/Desktop/topo_sspa_finn/workbench/study_ids.pkl", "rb") as f:
    study_ids = pickle.load(f)

results = {}
sspa_results = {}


for i in range(len(study_ids)):
    study_id = study_ids[i]
    print(study_id)

    #factors
    url = f"https://www.metabolomicsworkbench.org/rest/study/study_id/{study_ids[i]}/factors"
    response = requests.get(url)
    factors = pd.DataFrame(response.json()).T

    pheno_df = parse_factors(factors)

    #data
    url = f"https://www.metabolomicsworkbench.org/rest/study/study_id/{study_ids[i]}/data"
    response = requests.get(url)
    study = pd.DataFrame(response.json()).T


    rows = list(study['DATA'].iloc[0].keys())

    vals = []
    cols = []

    for j in range(len(study['DATA'])):
        vals.append(list(study['DATA'].iloc[j].values())) 
        cols.append(study['refmet_name'].iloc[j])         

    df = pd.DataFrame(list(zip(*vals)), index=rows, columns=cols)

    missing_mask = (df == 0) | df.isna()
    df_col_filtered = df.loc[:, missing_mask.mean() < 0.5]
    missing_mask_filtered = (df_col_filtered == 0) | df_col_filtered.isna()
    df_filt = df_col_filtered.loc[missing_mask_filtered.mean(axis=1) < 0.5]


    data_numeric = df_filt.apply(pd.to_numeric, errors='coerce')


    knn_imputer = KNNImputer(n_neighbors=5)
    imputed_mat = pd.DataFrame(
        knn_imputer.fit_transform(data_numeric),
        columns=data_numeric.columns,
        index=data_numeric.index
    )

    imputed_mat_no_neg = imputed_mat.mask(imputed_mat < 0, np.nan)
    row_sums = imputed_mat_no_neg.sum(axis=1)
    normalised_mat = imputed_mat_no_neg.div(row_sums, axis=0)
    log2_mat = np.log2(normalised_mat + 1e-6)
    log2_mat = log2_mat.fillna(log2_mat.median())
    processed_data = pd.DataFrame(
        StandardScaler().fit_transform(log2_mat),
        columns=log2_mat.columns,
        index=log2_mat.index
    )

    df_comb = pheno_df.merge(processed_data, left_on='local_sample_id', right_index=True)

    if processed_data.isna().any().any():
        idx = next(i for i, bl in enumerate(processed_data.isna().any(axis=1)) if bl)
        processed_data = processed_data.drop(processed_data.index[idx], axis=0)
        df_comb = df_comb.drop(df_comb.index[idx], axis=0)

    #metabolites in study
    metabs = sort_pathways(study_id)

    reactome_pathways  = sspa.process_reactome(organism="Homo sapiens")
    kegg_human_pathways  = sspa.process_kegg(organism="hsa")

    name_to_chebi = metabs.dropna(subset=['chebi_id']).set_index('refmet_name')['chebi_id'].astype(int).astype(str).to_dict()
    processed_data_chebi = processed_data.rename(columns=name_to_chebi)
    processed_data_chebi = processed_data_chebi.loc[:, processed_data_chebi.columns.notnull()]


    kpca_scores = sspa.sspa_KPCA(reactome_pathways).fit_transform(processed_data_chebi)

    kpca_scores_norm = pd.DataFrame(
        StandardScaler().fit_transform(kpca_scores),
        index=kpca_scores.index,
        columns=kpca_scores.columns
    )

    pca_pathways = PCA(n_components=8)
    pca_res = pca_pathways.fit_transform(kpca_scores_norm)

    sspa_scores = pd.DataFrame(
        pca_pathways.fit_transform(kpca_scores_norm),
        columns=[f'ssPC{i+1}' for i in range(pca_res.shape[1])],
        index=kpca_scores.index
    )

    PCA_data = PCA(n_components=8)
    PCA_scores = pd.DataFrame(
        PCA_data.fit_transform(processed_data),
        columns=[f'PC{i+1}' for i in range(8)],
        index=processed_data.index
    )

    for col in pheno_df.columns:
        if col != 'local_sample_id':
            PCA_scores[col] = df_comb[col].values
            sspa_scores[col] = df_comb[col].values

    pheno_cols = list(pheno_df.columns)
    if 'local_sample_id' in pheno_cols:
        pheno_cols.remove('local_sample_id')

    def effect_sizes(score_df, pheno_cols, prefix="PC", n_components=8):

        effect_sizes = {}

        valid_cols = [col for col in pheno_cols if col in score_df.columns]

        for col in valid_cols:
            unique_vals = score_df[col].dropna().unique()
            if len(unique_vals) == 2:
                group1, group2 = unique_vals
                print(unique_vals,'asdfadsf')
                effect_sizes[col] = {}

                for i in range(1, n_components + 1):
                    comp = f'{prefix}{i}'
                    if comp not in score_df.columns:
                        continue

                    values1 = score_df[score_df[col] == group1][comp]
                    values2 = score_df[score_df[col] == group2][comp]

                    pooled_std = np.sqrt((values1.std(ddof=1)**2 + values2.std(ddof=1)**2) / 2)
                    effect_size = np.nan if pooled_std == 0 else (values1.mean() - values2.mean()) / pooled_std

                    effect_sizes[col][comp] = effect_size

        return effect_sizes
    pca_effects = effect_sizes(PCA_scores, pheno_cols, prefix="PC", n_components=8)
    sspa_effects = effect_sizes(sspa_scores, pheno_cols, prefix="ssPC", n_components=8)
    print('adsfads', pca_effects)

    for type in pca_effects.keys():

        top_names = top_components(pca_effects, type)
        X = PCA_scores[top_names]
        y = LabelEncoder().fit_transform(PCA_scores[type]) 

        param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
        clf = LogisticRegression(penalty='l2', max_iter=1000)
        grid = GridSearchCV(clf, param_grid, cv=5, scoring='accuracy')
        grid.fit(X, y)

        best_clf = grid.best_estimator_

        kmeans = KMeans(n_clusters=len(set(y)), random_state=42)
        cluster_labels = kmeans.fit_predict(X)
        ari = adjusted_rand_score(y, cluster_labels)

        f1 = cross_val_score(best_clf, X, y, cv=5, scoring='f1_macro').mean()
        precision = cross_val_score(best_clf, X, y, cv=5, scoring='precision_macro').mean()
        recall = cross_val_score(best_clf, X, y, cv=5, scoring='recall_macro').mean()
        roc_auc = cross_val_score(best_clf, X, y, cv=5, scoring='roc_auc_ovr').mean()

        if study_id not in results:
            results[study_id] = {}

        results[study_id][type] = {
            'sub_types': list(set(PCA_scores[type].values)),
            "top_features": top_names,
            "best_C": grid.best_params_['C'],
            "accuracy": grid.best_score_,
            "ARI": ari,
            "f1_macro": f1,
            "precision_macro": precision,
            "recall_macro": recall,
            "roc_auc_ovr": roc_auc
        }

    for study_id, type_dict in results.items():
        print(f"\nResults for study_id {study_id}:")
        for type, res in type_dict.items():
            print(f"  Type: {type}")
            for key, value in res.items():
                print(f"    {key}: {value}")



    for type in sspa_effects.keys():

        top_names = top_components(sspa_effects, type)
        X = sspa_scores[top_names]
        y = LabelEncoder().fit_transform(sspa_scores[type])


        param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
        clf = LogisticRegression(penalty='l2', max_iter=1000)
        grid = GridSearchCV(clf, param_grid, cv=5, scoring='accuracy')
        grid.fit(X, y)

        best_clf = grid.best_estimator_

        kmeans = KMeans(n_clusters=len(set(y)), random_state=42)
        cluster_labels = kmeans.fit_predict(X)
        ari = adjusted_rand_score(y, cluster_labels)

        f1 = cross_val_score(best_clf, X, y, cv=5, scoring='f1_macro').mean()
        precision = cross_val_score(best_clf, X, y, cv=5, scoring='precision_macro').mean()
        recall = cross_val_score(best_clf, X, y, cv=5, scoring='recall_macro').mean()
        roc_auc = cross_val_score(best_clf, X, y, cv=5, scoring='roc_auc_ovr').mean()

        if study_id not in sspa_results:
            sspa_results[study_id] = {}

        sspa_results[study_id][type] = {
            'sub_types': list(set(PCA_scores[type].values)),
            "top_features": top_names,
            "best_C": grid.best_params_['C'],
            "accuracy": grid.best_score_,
            "ARI": ari,
            "f1_macro": f1,
            "precision_macro": precision,
            "recall_macro": recall,
            "roc_auc_ovr": roc_auc
        }

    for study_id, type_dict in sspa_results.items():
        print(f"\nResults for study_id {study_id}:")
        for type, res in type_dict.items():
            print(f"  Type: {type}")
            for key, value in res.items():
                print(f"    {key}: {value}")



    with open("pca_results.json", 'w') as f:
        json.dump(results, f, indent=2)


    with open("sspa_results.json","w") as f:
        json.dump(sspa_results, f, indent=2)
