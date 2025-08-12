import numpy as np
import pandas as pd
import requests
refmet = pd.read_csv('/Users/finnkane/Desktop/topo_sspa_finn/data/QmDiab/refmet.csv')

def parse_factors(factors):

    split_data = [row.split(' | ') for row in factors['factors']]
    headers = [item.split(':')[0] for item in split_data[0]]
    rows = [[item.split(':')[1] for item in row] for row in split_data]
    df = pd.DataFrame(rows, columns=headers)
    df.insert(0, 'local_sample_id', factors['local_sample_id'].values)
    
    return df

# matches the metabolites in the study to their according refmet_id 's 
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