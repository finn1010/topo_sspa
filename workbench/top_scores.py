import sys, os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    f1_score,make_scorer, balanced_accuracy_score, precision_score,
    recall_score, classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.impute import KNNImputer
from sklearn.utils import shuffle
from scipy import stats
import math
from sklearn.decomposition import PCA


from rdkit import Chem
from rdkit.Chem import inchi

import requests
import time  
import pickle
import json
import sspa
import sys
sys.path.append('/Users/finnkane/Desktop/topo_sspa_finn/') # change this to wherever you have the topo_pckg_1 folder and whatever the name of the folder is
import topo_sspa

exp_params = {
    "dataset_name": "T2D", # covid19
    "dr_method": "kpca",  # kpca
    "min_entity": 5, 
    "network_method": "abundance" # abundance
}
with open('/Users/finnkane/Desktop/topo_sspa_finn/data/study_screening/norm/short_list_ids.pkl',"rb") as f:
    study_id_list = pickle.load(f)
print(study_id_list)

sspa_results = {}
top_results = {}

for i in range(len(study_id_list)):
    study_id = study_id_list[i]
    std_number = study_id_list.index(study_id)

    refmet = pd.read_csv('/Users/finnkane/Desktop/topo_sspa_finn/data/QmDiab/refmet.csv')

    with open('/Users/finnkane/Desktop/topo_sspa_finn/workbench/metabs_intersect.json', 'r') as f:
        st_id_intersect = json.load(f)




    def load_metabolomicswb_dataset(std_number, refmet, study_ids, smiles=False):

        st_id = study_ids[std_number]
        url = f"https://www.metabolomicsworkbench.org/rest/study/study_id/{st_id}/factors"
        response = requests.get(url)
        factors = pd.DataFrame(response.json()).T

        def parse_factors(factors):
            split_data = [row.split(' | ') for row in factors['factors']]
            headers = [item.split(':')[0] for item in split_data[0]]
            rows = [[item.split(':')[1] for item in row] for row in split_data]
            df = pd.DataFrame(rows, columns=headers)
            df.insert(0, 'local_sample_id', factors['local_sample_id'].values)
            return df

        pheno_df = parse_factors(factors)

        url = f"https://www.metabolomicsworkbench.org/rest/study/study_id/{st_id}/data"
        response = requests.get(url)
        study = pd.DataFrame(response.json()).T

        rows = list(study['DATA'].iloc[0].keys())
        vals = [list(study['DATA'].iloc[i].values()) for i in range(len(study['DATA']))]
        cols = [study['refmet_name'].iloc[i] for i in range(len(study['DATA']))]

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
        raw_sample_sums = imputed_mat_no_neg.sum(axis=1)
        threshold = 0
        keep_idx = raw_sample_sums[raw_sample_sums > threshold].index
        filtered_data = imputed_mat_no_neg.loc[keep_idx]

        pheno_df = pheno_df[pheno_df['local_sample_id'].isin(filtered_data.index)]
        pheno_cols = list(pheno_df.columns)
        if 'local_sample_id' in pheno_cols:
            pheno_cols.remove('local_sample_id')

        row_sums = filtered_data.sum(axis=1)
        normalised_mat = filtered_data.div(row_sums, axis=0)

        log2_mat = np.log2(normalised_mat + 1e-6)
        log2_mat = log2_mat.fillna(log2_mat.median())

        processed_data = pd.DataFrame(
            StandardScaler().fit_transform(log2_mat),
            columns=log2_mat.columns,
            index=log2_mat.index
        )

        df_comb = pheno_df.merge(processed_data, left_on='local_sample_id', right_index=True)

        if processed_data.isna().any().any():
            na_rows = processed_data.index[processed_data.isna().any(axis=1)]
            processed_data = processed_data.drop(na_rows)
            df_comb = df_comb[~df_comb['local_sample_id'].isin(na_rows)]

        # meta_df = df_comb.iloc[:, :pheno_df.shape[1]]
        data_df = processed_data

        def inchikey_to_inchi(inchikey):
            url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{inchikey}/property/InChI/TXT'
            response = requests.get(url)
            if response.status_code == 200:
                return response.text.strip()
            return None

        chebi2smiles = None
        if smiles:

            refmet_subset = refmet[refmet['refmet_name'].isin(data_df.columns) & refmet['inchi_key'].notna()]
            key2smiles = {}

            for _, row in refmet_subset.iterrows():
                inchikey = row['inchi_key']
                try:
                    inchi = inchikey_to_inchi(inchikey)
                    if inchi:
                        mol = Chem.MolFromInchi(inchi)
                        if mol:
                            key2smiles[row['refmet_name']] = Chem.MolToSmiles(mol)
                    time.sleep(0.2)  
                except Exception:
                    continue 

            data_df = data_df[list(key2smiles.keys())]
            chebi2smiles = key2smiles  
            print(set(data_df.columns) - set(key2smiles.keys()))
            print(f"data_df columns: {len(data_df.columns)}, key2smiles: {len(key2smiles)}")

        return data_df, pheno_df, chebi2smiles, df_comb, pheno_cols

    data_df, meta_df, inchi2smiles, df_comb, pheno_cols = load_metabolomicswb_dataset(std_number, refmet, study_id_list, smiles=True)

    def sort_data(st_id):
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

        st_id = study_id_list[std_number]

        #metabolites in study
        metabs = sort_pathways(st_id)

        reactome_pathways  = sspa.process_reactome(organism="Homo sapiens")
        kegg_human_pathways  = sspa.process_kegg(organism="hsa")

        name_to_chebi = metabs.dropna(subset=['chebi_id']).set_index('refmet_name')['chebi_id'].astype(int).astype(str).to_dict()
        processed_data_chebi = data_df.rename(columns=name_to_chebi)
        processed_data_chebi = processed_data_chebi.loc[:, processed_data_chebi.columns.notnull()]
        return processed_data_chebi

    processed_data_chebi = sort_data(study_id_list[std_number])

    reactome_pathways  = sspa.process_reactome(organism="Homo sapiens")
    kegg_human_pathways  = sspa.process_kegg(organism="hsa")
    ph = topo_sspa.PathwayHandler(processed_data_chebi, reactome_pathways, min_entity=5)

    if exp_params['network_method'] == 'abundance':
        nxs = topo_sspa.AbundanceNx(ph)
    elif exp_params['network_method'] == 'structure':
        nxs = topo_sspa.TanimotoNx(ph, inchi2smiles, knn=True)

    valid_paths = [k for k, v in reactome_pathways.items() if len(set(v).intersection(data_df.columns)) >= exp_params['min_entity']]

    from topo_sspa.models import TopoSspa_SVD, TopoSspa_KPCA 

    exp_params['dr_method'] == 'kpca'

    if exp_params['dr_method'] == 'pca':
        tm = TopoSspa_SVD(
            networks=nxs.adj_mx_dict,
            global_num_modes=1,
            num_mode_method='set_amount'
        ).fit(ph.pathway_mx_dict)

        top_score_df = tm.transform(ph.pathway_mx_dict)

        sspa_score_df = sspa.sspa_SVD(
            reactome_pathways,
            min_entity=2,
            random_state=0
        ).fit_transform(processed_data_chebi)

    elif exp_params['dr_method'] == 'kpca':
        tm = TopoSspa_KPCA(
            networks=nxs.adj_mx_dict,  
            global_num_modes=1,
            num_mode_method='set_amount'
        ).fit(ph.pathway_mx_dict)

        top_score_df = tm.transform(ph.pathway_mx_dict)

        sspa_score_df = sspa.sspa_KPCA(
            reactome_pathways,
            min_entity=2,
            random_state=0
        ).fit_transform(processed_data_chebi)

    kpca_scores_norm = pd.DataFrame(
        StandardScaler().fit_transform(sspa_score_df),
        index=sspa_score_df.index,
        columns=sspa_score_df.columns
    )
    pca_pathways = PCA(n_components=8)
    pca_res = pca_pathways.fit_transform(kpca_scores_norm)

    sspa_scores = pd.DataFrame(
        pca_pathways.fit_transform(kpca_scores_norm),
        columns=[f'ssPC{i+1}' for i in range(pca_res.shape[1])],
        index=sspa_score_df.index
    )

    pca_top = PCA(n_components=8)
    top_scores = pd.DataFrame(
        pca_top.fit_transform(top_score_df),
        columns=[f'topPC{i+1}' for i in range(8)],
        index=top_score_df.index
    )

    for col in meta_df.columns:
        if col != 'local_sample_id':
            sspa_scores[col] = meta_df[col].values
            top_scores[col] = meta_df[col].values
            

    def effect_sizes(score_df, pheno_cols, prefix="PC", n_components=8):

        effect_sizes = {}

        valid_cols = [col for col in pheno_cols if col in score_df.columns]

        for col in valid_cols:
            unique_vals = score_df[col].dropna().unique()
            if len(unique_vals) == 2:
                group1, group2 = unique_vals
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

    def top_components(effects,type,num_components=4):
        top_components = sorted(
            effects[type].items(),
            key=lambda x: abs(x[1]),
            reverse=True
            )[:num_components]
        top_names = [comp for comp, _ in top_components]
        return top_names

    sspa_effects = effect_sizes(sspa_scores, meta_df.columns, prefix="ssPC", n_components=8)
    top_effects = effect_sizes(top_scores, meta_df.columns, prefix="topPC", n_components=8)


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

        if study_id not in sspa_results:
            sspa_results[study_id] = {}

        sspa_results[study_id][type] = {
            'sub_types': list(set(sspa_scores[type].values)),
            "top_features": top_names,
            "best_C": grid.best_params_['C'],
            "accuracy": grid.best_score_,
            "ARI": ari,
            "f1_macro": f1,
            "precision_macro": precision
        }

    for study_id, type_dict in sspa_results.items():
        print(f"\nResults for study_id {study_id}:")
        for type, res in type_dict.items():
            print(f"  Type: {type}")
            for key, value in res.items():
                print(f"    {key}: {value}")



    for type in top_effects.keys():

        top_names = top_components(top_effects, type)
        X = top_scores[top_names]
        y = LabelEncoder().fit_transform(top_scores[type])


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

        if study_id not in top_results:
            top_results[study_id] = {}

        top_results[study_id][type] = {
            'sub_types': list(set(top_scores[type].values)),
            "top_features": top_names,
            "best_C": grid.best_params_['C'],
            "accuracy": grid.best_score_,
            "ARI": ari,
            "f1_macro": f1,
            "precision_macro": precision
        }

    for study_id, type_dict in top_results.items():
        print(f"\nResults for study_id {study_id}:")
        for type, res in type_dict.items():
            print(f"  Type: {type}")
            for key, value in res.items():
                print(f"    {key}: {value}")



    with open("sspa_m1KPCA.json", 'w') as f:
        json.dump(sspa_results, f, indent=2)


    with open("top_m1KPCA.json","w") as f:
        json.dump(top_results, f, indent=2)

