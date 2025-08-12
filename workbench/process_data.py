import requests
import json
import numpy as np
import pandas as pd
import pickle

import scipy.stats as stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils import shuffle

import sspa

with open("/Users/finnkane/Desktop/topo_sspa_finn/workbench/study_ids.pkl", "rb") as f:
    study_ids = pickle.load(f)

with open("/Users/finnkane/Desktop/topo_sspa_finn/workbench/metabs.pkl", "rb") as f:
    metabs = pickle.load(f)

refmet = pd.read_csv('/Users/finnkane/Desktop/topo_sspa_finn/data/QmDiab/refmet.csv')


def parse_factors(factors):

    split_data = [row.split(' | ') for row in factors['factors']]
    headers = [item.split(':')[0] for item in split_data[0]]
    rows = [[item.split(':')[1] for item in row] for row in split_data]
    df = pd.DataFrame(rows, columns=headers)
    df.insert(0, 'local_sample_id', factors['local_sample_id'].values)
    
    return df

def sort_pathways(study):
    metabs = pd.DataFrame(requests.get(f"https://www.metabolomicsworkbench.org/rest/study/study_id/{study}/metabolites").json()).T

    if 'refmet_name' not in metabs.columns:
        print(f"Skipping study {study}: no 'refmet_name' column")

    metabs = pd.merge(metabs, refmet, on='refmet_name')

    if 'chebi_id' not in metabs.columns:
        print(f"Skipping study {study}: no 'chebi_id' column after merge")
   
    metabs = metabs.dropna(subset=['chebi_id'])
    metabs['chebi_id'] = metabs['chebi_id'].astype(int).astype(str)
    return metabs


results = []
effect_sizes = [] 

def cohen_d(x1, x2):
    nx1, nx2 = len(x1), len(x2)
    pooled_std = np.sqrt(((nx1 - 1) * np.var(x1, ddof=1) + (nx2 - 1) * np.var(x2, ddof=1)) / (nx1 + nx2 - 2))
    return (np.mean(x1) - np.mean(x2)) / pooled_std if pooled_std > 0 else np.nan

def permutation_test_logistic(study, PCA_scores, kpca_scores, df_comb, cols, n_permutations=1000, n_pca_components=2):
    global results, effect_sizes  
    df_comb = df_comb.copy()
    PCA_scores = PCA_scores.reset_index(drop=True)
    kpca_scores = kpca_scores.reset_index(drop=True)
    df_comb = df_comb.reset_index(drop=True)

    kpca_scores_norm = pd.DataFrame(
        StandardScaler().fit_transform(kpca_scores),
        index=kpca_scores.index,
        columns=kpca_scores.columns
    )

    for col in cols:
        df_comb[col] = df_comb[col].astype(str)
        y = df_comb[col]
        le = LabelEncoder()
        y_enc = le.fit_transform(y)

        if len(np.unique(y_enc)) != 2:
            print(f"Skipping {col}: does not have exactly two classes.")
            continue

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        class_counts = np.bincount(y_enc)
        if np.any(class_counts < cv.get_n_splits()):
            print(f"Skipping {col}: not enough samples in one or more classes.")
            continue

        X_pca = PCA_scores.iloc[:, :n_pca_components].to_numpy()
        clf_pca = LogisticRegression(solver='lbfgs', max_iter=1000)
        acc_pca_real = cross_val_score(clf_pca, X_pca, y_enc, cv=cv).mean()

        X_kpca = kpca_scores_norm.iloc[:, :n_pca_components].to_numpy()
        clf_kpca = LogisticRegression(solver='lbfgs', max_iter=1000)
        acc_kpca_real = cross_val_score(clf_kpca, X_kpca, y_enc, cv=cv).mean()

        pca_scores_perm = []
        kpca_scores_perm = []
        for _ in range(n_permutations):
            y_perm = shuffle(y_enc, random_state=None)
            if len(np.unique(y_perm)) < 2:
                continue

            pca_score = cross_val_score(clf_pca, X_pca, y_perm, cv=cv).mean()
            kpca_score = cross_val_score(clf_kpca, X_kpca, y_perm, cv=cv).mean()
            pca_scores_perm.append(pca_score)
            kpca_scores_perm.append(kpca_score)


        pval_pca = np.mean(np.array(pca_scores_perm) >= acc_pca_real)
        pval_kpca = np.mean(np.array(kpca_scores_perm) >= acc_kpca_real)

        results.append({
            'study': study,
            'column': col,
            'pca_acc': acc_pca_real,
            'kpca_acc': acc_kpca_real,
            'pval_pca': pval_pca,
            'pval_kpca': pval_kpca
        })

        pc1_scores = PCA_scores['PC1']
        kpca1_scores = kpca_scores_norm.iloc[:, 0]

        group1_idx = np.where(y_enc == 0)[0]
        group2_idx = np.where(y_enc == 1)[0]

        d_pc1 = cohen_d(pc1_scores.iloc[group1_idx], pc1_scores.iloc[group2_idx])
        d_kpca1 = cohen_d(kpca1_scores.iloc[group1_idx], kpca1_scores.iloc[group2_idx])

        effect_sizes.append({
            'study': study,
            'column': col,
            'cohen_d_pc1': d_pc1,
            'cohen_d_kpca1': d_kpca1
        })

        print(f"\n[{col}]")
        print(f"PCA accuracy: {acc_pca_real:.3f} | p-value: {pval_pca:.3f} | Cohen's d (PC1): {d_pc1:.3f}")
        print(f"kPCA accuracy: {acc_kpca_real:.3f} | p-value: {pval_kpca:.3f} | Cohen's d (kPCA1): {d_kpca1:.3f}")


for i in range(len(study_ids)):
    study_id = study_ids[i]
    print(study_id)
    url = f"https://www.metabolomicsworkbench.org/rest/study/study_id/{study_ids[i]}/factors"
    response = requests.get(url)
    factors = pd.DataFrame(response.json()).T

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
    data_filt = df.loc[:, missing_mask.mean() < 0.5]
    data_numeric = data_filt.apply(pd.to_numeric, errors='coerce')
    imputed_mat = data_numeric.fillna(data_numeric.median())
    log2_mat = np.log2(imputed_mat)
    processed_data = pd.DataFrame(StandardScaler().fit_transform(log2_mat), columns=imputed_mat.columns, index=imputed_mat.index)

    pheno_df = parse_factors(factors)
    df_comb = pheno_df.merge(processed_data, left_on='local_sample_id', right_index=True)

    nan_rows = processed_data[processed_data.isna().any(axis=1)].index
    processed_data = processed_data.drop(index=nan_rows)
    df_comb = df_comb[df_comb['local_sample_id'].isin(nan_rows) == False]

    metabs = sort_pathways(study_ids[i])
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

    cols = list(pheno_df.columns)
    cols.pop(cols.index('local_sample_id'))
    
    permutation_test_logistic(study_id, PCA_scores, kpca_scores, df_comb, cols, n_permutations=1000, n_pca_components=3)

with open("permutation_results.pkl", "wb") as f:
    pickle.dump(results, f)