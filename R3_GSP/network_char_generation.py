
import pandas as pd
import numpy as np
from collections import defaultdict
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import pygsp
from pygsp import filters
import matplotlib.pyplot as plt     
import networkx as nx
from scipy.stats import spearmanr
import sys
import os
import sspa
import seaborn as sns
sys.path.append('/Users/finnkane/Desktop/topo_sspa_finn/')
import topo_sspa
from topo_sspa.models import TopoHandler
from scipy.stats import entropy
from networkx.algorithms import community
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from rdkit import Chem
from rdkit.Chem import DataStructs
from rdkit.Chem import rdFingerprintGenerator
import community as community_louvain
import networkx as nx
import pandas as pd
import numpy as np

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities, modularity


studies = [
    {'study_id': 'ST000041', 'phenotypes': 'Group', 'group1': 'NAFLD', 'group2': 'Control'},
    {'study_id': 'ST000105', 'phenotypes': 'OSA', 'group1': 'Positive', 'group2': 'Negative'},
    {'study_id': 'ST000450', 'phenotypes': 'gender', 'group1': 'Female', 'group2': 'Male'},
    {'study_id': 'ST000552', 'phenotypes': 'VTE', 'group1': 'yes', 'group2': 'no'},
    {'study_id': 'ST000695', 'phenotypes': 'CASE_CONTROL', 'group1': 'Case', 'group2': 'Control'},
    {'study_id': 'ST002500', 'phenotypes': 'Treatment', 'group1': 'TBI', 'group2': 'Control'},
]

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

global_node_index = build_global_node_index(studies)

class CommunityMetrics:
    def __init__(self, A):
        self.A = A
        self.G = nx.from_numpy_array(A)
        self.communities = list(greedy_modularity_communities(self.G))
        self.labels = {}
        for comm_id, nodes in enumerate(self.communities):
            for node in nodes:
                self.labels[node] = comm_id

    def n_communities(self):
        return len(self.communities)

    def modularity(self):
        return modularity(self.G, self.communities)

    def largest_community_fraction(self):
        sizes = [len(nodes) for nodes in self.communities]
        return max(sizes) / sum(sizes)

    def community_entropy(self):
        sizes = np.array([len(nodes) for nodes in self.communities])
        p = sizes / sizes.sum()
        entropy_val = -np.sum(p * np.log2(p + 1e-16))
        return float(entropy_val / np.log2(len(sizes))) 

    def summary(self):
        return {
            "n_communities": self.n_communities(),
            "modularity": self.modularity(),
            "largest_community_fraction": self.largest_community_fraction(),
            "community_entropy": self.community_entropy()
        }


def extract_and_save_topo_qualities(study, base_data_dir, output_dir, network_method="abundance"):
    study_id = study['study_id']
    phenotype_col = study['phenotypes']
    group1 = study['group1']

    print(f"Processing {study_id} for topological quality extraction using network method: {network_method}...")

    
    df = pd.read_csv(f"{base_data_dir}/{study_id}_data_df.csv")
    meta_df = pd.read_csv(f"{base_data_dir}/{study_id}_meta_df.csv")
    chebi2smiles = pd.read_csv(f"{base_data_dir}/{study_id}_chebi2smiles.csv")


    chebi2smiles.columns = ['chebi_id', 'smiles']
    chebi2smiles['chebi_id'] = chebi2smiles['chebi_id'].astype(str)
    chebi2smiles = dict(zip(chebi2smiles['chebi_id'], chebi2smiles['smiles']))

    reactome = sspa.process_reactome(organism='Homo sapiens')
    ph = topo_sspa.PathwayHandler(df, reactome, min_entity=5)
    
    if not ph.pathway_mx_dict:
        print(f"No pathways found for {study_id}.")
        return

    network_path = "/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/combined_network.pkl"
    if network_method == "abundance":
        nxs = topo_sspa.AbundanceNx(ph, global_node_index=global_node_index)
    elif network_method == "structure":
        nxs = topo_sspa.TanimotoNx(ph, chebi2smiles,global_node_index=global_node_index, knn=True)
    elif network_method == "partial_correlation":
        nxs = topo_sspa.PartialCorrelationNx(ph,global_node_index=global_node_index, auto_alpha=True, threshold=0)
    elif network_method == "partial_correlation_knn":
        nxs = topo_sspa.PartialCorrelationKNNNx(ph, auto_alpha=True,global_node_index=global_node_index, threshold=0, knn=True)
    # elif network_method == "reaction":
    #     nxs = topo_sspa.ReactionNx(ph,network_path=network_path)

    results = []
    for pid, A in nxs.adj_mx_dict.items():
        G = nx.from_numpy_array(A)
        degs = [d for _, d in G.degree()]
        try:
            if not nx.is_connected(G):
                G_sub = G.subgraph(max(nx.connected_components(G), key=len)).copy()
            else:
                G_sub = G

            avg_path_len = nx.average_shortest_path_length(G_sub)
            diameter = nx.diameter(G_sub)
        except:
            avg_path_len = diameter = float('nan')

        is_tree = nx.is_tree(G)
        num_triangles = sum(nx.triangles(G).values()) // 3

        try:
            lap_spec = nx.laplacian_spectrum(G)
            spectral_gap = lap_spec[1] if len(lap_spec) > 1 else float('nan')
            largest_eig = max(lap_spec)
            laplacian_spread = np.std(lap_spec)
        except:
            spectral_gap = largest_eig = laplacian_spread = float('nan')

        num_components = nx.number_connected_components(G)
        cyclomatic = G.number_of_edges() - G.number_of_nodes() + num_components
        components = list(nx.connected_components(G))
        lcc_size = max([len(c) for c in components])
        lcc_ratio = lcc_size / G.number_of_nodes()

        cm = CommunityMetrics(A)
        community_summary = cm.summary()

        results.append({
            "study_id": study_id,
            "pathway_id": pid,
            "network_method": network_method,
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "density": nx.density(G),
            "avg_degree": np.mean(degs),
            "degree_std": np.std(degs),
            "max_degree": np.max(degs),
            "min_degree": np.min(degs),
            "degree_skew": pd.Series(degs).skew(),
            "n_components": num_components,
            "lcc_ratio": lcc_ratio,
            "avg_clustering": nx.average_clustering(G),
            "transitivity": nx.transitivity(G),
            "degree_centralization": max(nx.degree_centrality(G).values()) - np.mean(list(nx.degree_centrality(G).values())),
            "betweenness_centralization": max(nx.betweenness_centrality(G).values()) - np.mean(list(nx.betweenness_centrality(G).values())),
            "spectral_gap": spectral_gap,
            "largest_laplacian_eigval": largest_eig,
            "laplacian_spread": laplacian_spread,
            "algebraic_connectivity": nx.algebraic_connectivity(G),
            "assortativity": nx.degree_assortativity_coefficient(G),
            "avg_path_len": avg_path_len,
            "diameter": diameter,
            "is_tree": is_tree,
            "num_triangles": num_triangles,
            "cyclomatic": cyclomatic,
            # community metrics:
            "modularity": community_summary["modularity"],
            "n_communities": community_summary["n_communities"],
            "largest_community_fraction": community_summary["largest_community_fraction"],
            "community_entropy": community_summary["community_entropy"]
        })

        pos = nx.spring_layout(G, seed=42)
        plt.figure(figsize=(6, 5))

        node_mapping = nxs.node_mapping[pid]  
        node_order = nxs.node_order[pid]      

        labels = {index: str(node_mapping[node_id]) for index, node_id in enumerate(node_order)}

        nx.draw_networkx_nodes(
            G, pos,
            node_size=300,
            node_color='cornflowerblue',
            edgecolors='black',
            linewidths=0.8,
            alpha=0.9
        )

        nx.draw_networkx_edges(
            G, pos,
            edge_color='gray',
            width=1.0,
            alpha=0.5
        )

        nx.draw_networkx_labels(
            G, pos,
            labels=labels,
            font_size=9
        )

        plt.title(f"{network_method} - {pid}")
        plt.axis('off')


        output_path = os.path.join(output_dir, 'graphs')
        os.makedirs(output_path, exist_ok=True)

        plt.savefig(os.path.join(output_path, f"{pid}_{study_id}_{network_method}.png"), dpi=300)
        plt.close()




    df_result = pd.DataFrame(results)
    output_path = os.path.join(output_dir, network_method)
    print(network_method)
    os.makedirs(output_path, exist_ok=True)
    df_result.to_csv(os.path.join(output_path, f"{study_id}_topo_qualities.csv"), index=False)
    print(f"Saved topology metrics for {study_id} ({network_method}).")


def main(run_global_comparison=False, run_topo_metrics=True):
    # run_analysis(analysis)

    if run_topo_metrics:
        base_data_dir = "/Users/finnkane/Desktop/topo_sspa_finn/data/single_df"
        topo_output_dir = "/Users/finnkane/Desktop/topo_sspa_finn/R1_topo_qualities"
        for method in ["abundance","structure","partial_correlation_knn","reaction"]:
            for study in studies:
                extract_and_save_topo_qualities(study, base_data_dir, topo_output_dir, network_method=method)



if __name__ == "__main__":
    main(run_global_comparison=False) 