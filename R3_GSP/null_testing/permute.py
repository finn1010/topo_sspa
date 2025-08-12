import networkx as nx
from tqdm import tqdm
import pandas as pd
import numpy as np
import sys
import os
import sspa
import json
from joblib import Parallel, delayed
sys.path.append('/Users/finnkane/Desktop/topo_sspa_finn/')
import topo_sspa
import topo_sspa_PPR
from smoothness_metrics import SmoothMetrics


def cliffs_delta(group1, group2):
    n1, n2 = len(group1), len(group2)
    if n1 == 0 or n2 == 0:
        return 0.0
    greater = sum(x > y for x in group1 for y in group2)
    less = sum(x < y for x in group1 for y in group2)
    return (greater - less) / (n1 * n2)


def compute_fiedler_projection(adj_matrix, signal):
    sm = SmoothMetrics(adj_matrix)
    return sm.fiedler_projection(signal.flatten())


def compute_single_node_mapping_permutation(pathway_data_filtered, adj_matrix, group1_indices, group2_indices, seed):
    np.random.seed(seed)
    perm_projections = []
    for idx in range(len(pathway_data_filtered)):
        original_signal = pathway_data_filtered.iloc[idx].values
        shuffled_signal = np.random.permutation(original_signal).reshape(-1, 1)
        projection = compute_fiedler_projection(adj_matrix, shuffled_signal)
        perm_projections.append(projection)
    perm_projections = np.array(perm_projections)
    perm_group1 = perm_projections[group1_indices]
    perm_group2 = perm_projections[group2_indices]
    return cliffs_delta(perm_group1, perm_group2)


def compute_single_signal_permutation(observed_projections, sample_labels, group1_label, group2_label, seed):
    np.random.seed(seed)
    shuffled_labels = np.random.permutation(sample_labels)
    shuffled_group1_indices = [i for i, label in enumerate(shuffled_labels) if label == group1_label]
    shuffled_group2_indices = [i for i, label in enumerate(shuffled_labels) if label == group2_label]
    shuffled_group1_projections = observed_projections[shuffled_group1_indices]
    shuffled_group2_projections = observed_projections[shuffled_group2_indices]
    return cliffs_delta(shuffled_group1_projections, shuffled_group2_projections)


def process_single_pathway(pathway_id, pathway_data, adj_matrix, node_order, sample_phenotypes,
                           group1_label, group2_label, n_permutations, metrics, n_jobs):
    print(f"\nProcessing pathway {pathway_id}")
    available_samples = [idx for idx in pathway_data.index if idx in sample_phenotypes]
    if not available_samples:
        return pathway_id, None

    pathway_data_filtered = pathway_data.loc[available_samples]
    sample_labels = [sample_phenotypes[idx] for idx in available_samples]

    if node_order is None:
        return pathway_id, None
    pathway_data_filtered = pathway_data_filtered[node_order]

    group1_indices = [i for i, label in enumerate(sample_labels) if label == group1_label]
    group2_indices = [i for i, label in enumerate(sample_labels) if label == group2_label]
    if not group1_indices or not group2_indices:
        return pathway_id, None

    pathway_results = {}
    for metric in metrics:
        if metric == "fiedler_proj":
            observed_projections = []
            for idx in range(len(pathway_data_filtered)):
                signal = pathway_data_filtered.iloc[idx].values.reshape(-1, 1)
                projection = compute_fiedler_projection(adj_matrix, signal)
                observed_projections.append(projection)
            observed_projections = np.array(observed_projections)
            group1_projections = observed_projections[group1_indices]
            group2_projections = observed_projections[group2_indices]
            delta_obs = cliffs_delta(group1_projections, group2_projections)

            seeds = np.random.randint(0, 2**32 - 1, size=n_permutations)
            null_deltas_node_mapping = Parallel(n_jobs=n_jobs)(
                delayed(compute_single_node_mapping_permutation)(
                    pathway_data_filtered, adj_matrix, group1_indices, group2_indices, seed
                ) for seed in tqdm(seeds, desc="Node mapping permutations")
            )
            p_val_node_mapping = (np.sum(np.abs(null_deltas_node_mapping) >= np.abs(delta_obs)) + 1) / (n_permutations + 1)

            seeds = np.random.randint(0, 2**32 - 1, size=n_permutations)
            null_deltas_signal_permutation = Parallel(n_jobs=n_jobs)(
                delayed(compute_single_signal_permutation)(
                    observed_projections, sample_labels, group1_label, group2_label, seed
                ) for seed in tqdm(seeds, desc="Signal permutations")
            )
            p_val_signal_permutation = (np.sum(np.abs(null_deltas_signal_permutation) >= np.abs(delta_obs)) + 1) / (n_permutations + 1)

            pathway_results[metric] = {
                "observed_cliffs_delta": float(delta_obs),
                "p_value_node_mapping": float(p_val_node_mapping),
                "p_value_signal_permutation": float(p_val_signal_permutation),
                "null_deltas_node_mapping": [float(x) for x in null_deltas_node_mapping],
                "null_deltas_signal_permutation": [float(x) for x in null_deltas_signal_permutation],
                "group1_size": len(group1_indices),
                "group2_size": len(group2_indices),
                "group1_mean_projection": float(np.mean(group1_projections)),
                "group2_mean_projection": float(np.mean(group2_projections)),
                "group1_std_projection": float(np.std(group1_projections)),
                "group2_std_projection": float(np.std(group2_projections))
            }
    return pathway_id, pathway_results


def phenotype_separation_analysis(ph, nxs, meta_df, phenotype_col, group1_label, group2_label,
                                  n_permutations=1000, metrics=["fiedler_proj"], n_jobs=3):
    sample_phenotypes = dict(zip(meta_df.index, meta_df[phenotype_col]))
    pathway_tasks = [
        (
            pathway_id,
            ph.pathway_mx_dict[pathway_id],
            nxs.adj_mx_dict[pathway_id],
            nxs.node_order.get(pathway_id),
            sample_phenotypes,
            group1_label,
            group2_label,
            n_permutations,
            metrics,
            n_jobs
        )
        for pathway_id in ph.pathway_mx_dict.keys() if pathway_id in nxs.adj_mx_dict
    ]
    print(f"Processing {len(pathway_tasks)} pathways...")
    all_results = {}
    for args in tqdm(pathway_tasks, desc="Processing pathways"):
        pathway_id, pathway_results = process_single_pathway(*args)
        if pathway_results is not None:
            all_results[pathway_id] = pathway_results
    return all_results


def build_global_node_index(studies):
    global_node_ids = set()
    for study in studies:
        study_id = study['study_id']
        df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_data_df.csv')
        reactome = sspa.process_reactome(organism='Homo sapiens')
        ph = topo_sspa.PathwayHandler(df, reactome, min_entity=5)
        for X in ph.pathway_mx_dict.values():
            global_node_ids.update(map(str, X.columns))
    return {node_id: idx for idx, node_id in enumerate(sorted(global_node_ids), start=1)}


def build_network(method, ph, chebi2smiles, global_node_index):
    if method == 'abundance':
        return topo_sspa.AbundanceNx(ph, global_node_index=global_node_index)
    elif method == 'structure':
        return topo_sspa.TanimotoNx(ph, chebi2smiles, global_node_index=global_node_index, knn=True)
    elif method == 'partial_correlation_knn':
        return topo_sspa.PartialCorrelationKNNNx(ph, auto_alpha=True, global_node_index=global_node_index, threshold=0, knn=True)
    elif method == 'reaction':
        network_path = "/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/combined_network.pkl"
        return topo_sspa_PPR.ReactionNx(ph, network_path=network_path, alpha='cv')


def main():
    studies = [
        {'study_id': 'ST002500', 'phenotypes': 'Treatment', 'group1': 'TBI', 'group2': 'Control'},
    ]
    metrics = ['fiedler_proj']
    n_permutations = 1000
    n_jobs = 3
    exp_params = {
        "dr_method": "pca",
        "min_entity": 5,
        "network_method": "partial_correlation_knn",
        "num_modes": 1,
        "num_mode_method": "set_amount"
    }
    print("Building global node index...")
    global_node_index = build_global_node_index(studies)
    for study in studies:
        study_id = study['study_id']
        phenotypes = study['phenotypes']
        group1 = study['group1']
        group2 = study['group2']

        df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_data_df.csv')
        df.set_index(df.columns[0], inplace=True)
        meta_df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_meta_df.csv')
        chebi2smiles = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_chebi2smiles.csv')
        meta_df.set_index(meta_df.columns[0], inplace=True)
        meta_df.set_index("local_sample_id", inplace=True)
        chebi2smiles.columns = ['chebi_id', 'smiles']
        chebi2smiles['chebi_id'] = chebi2smiles['chebi_id'].astype(str)
        chebi2smiles = dict(zip(chebi2smiles['chebi_id'], chebi2smiles['smiles']))

        reactome = sspa.process_reactome(organism='Homo sapiens')
        ph = topo_sspa.PathwayHandler(df, reactome, min_entity=exp_params['min_entity'])
        nxs = build_network(exp_params['network_method'], ph, chebi2smiles, global_node_index)

        results = phenotype_separation_analysis(
            ph=ph,
            nxs=nxs,
            meta_df=meta_df,
            phenotype_col=phenotypes,
            group1_label=group1,
            group2_label=group2,
            n_permutations=n_permutations,
            metrics=metrics,
            n_jobs=n_jobs
        )

     
        output_dir = f"/Users/finnkane/Desktop/topo_sspa_finn/R3_GSP/phenotype_separation/{exp_params['network_method']}/{study_id}/"
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'phenotype_separation_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        summary_stats = []
        for pathway_id, pathway_results in results.items():
            for metric, metric_results in pathway_results.items():
                summary_stats.append({
                    'pathway_id': pathway_id,
                    'metric': metric,
                    'observed_cliffs_delta': metric_results['observed_cliffs_delta'],
                    'p_value_node_mapping': metric_results['p_value_node_mapping'],
                    'p_value_signal_permutation': metric_results['p_value_signal_permutation'],
                    'group1_size': metric_results['group1_size'],
                    'group2_size': metric_results['group2_size'],
                    'group1_mean_projection': metric_results['group1_mean_projection'],
                    'group2_mean_projection': metric_results['group2_mean_projection'],
                    'significant_node_mapping': metric_results['p_value_node_mapping'] < 0.05,
                    'significant_signal_permutation': metric_results['p_value_signal_permutation'] < 0.05
                })

        summary_df = pd.DataFrame(summary_stats)
        summary_df.to_csv(os.path.join(output_dir, 'phenotype_separation_summary.csv'), index=False)

        print(f"Significant pathways (node mapping): {summary_df['significant_node_mapping'].sum()}/{len(summary_df)}")
        print(f"Significant pathways (signal permutation): {summary_df['significant_signal_permutation'].sum()}/{len(summary_df)}")


if __name__ == "__main__":
    main()
