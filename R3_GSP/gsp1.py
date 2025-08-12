import os
import pandas as pd
import numpy as np
from collections import defaultdict
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import pygsp
from pygsp import filters
import sspa
import topo_sspa
from topo_sspa.models import TopoHandler
import topo_sspa_PPR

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

class SmoothMetrics:


    def __init__(self, A):
        self.A = A
        self.G = self._decompose_laplacian()

    def _decompose_laplacian(self):
        G = pygsp.graphs.Graph(self.A)
        G.compute_fourier_basis()
        return G   
    
    def dirichlet(self, signal, norm=True):
        L = self.G.L.toarray()
        energy = signal.T @ L @ signal  
        if norm:
            edge_sum = self.G.W.toarray().sum()
            return float((energy/edge_sum).item())
        else:
            return float(energy)
    
    def power_spectrum(self, signal):
        U = self.G.U
        x_hat = U.T @ signal
        power = np.abs(x_hat)**2 
        return power.flatten()

    def spectral_centroid(self, signal):
        power = self.power_spectrum(signal)
        eigenvalues = self.G.e
        return  np.sum(eigenvalues * power) / np.sum(power)
    
    def centroid_spread(self, signal):
        power = self.power_spectrum(signal)
        eigenvalues = self.G.e
        centroid = self.spectral_centroid(signal)
        return np.sum(((eigenvalues - centroid)** 2) * power)/ np.sum(power)
    
    def spectral_entropy(self, signal):
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        p = power / total_energy
        entropy = -np.sum(p * np.log2(p + 1e-16))
        entropy = entropy / np.log2(len(power))
        return entropy
    
    def variance(self, signal):
        n = len(signal)
        var = np.var(signal)
        abs_z_sum = np.sum(np.abs(signal))/n 
        z_sum = np.sum(signal)/n
        return var, abs_z_sum, z_sum
    
    def energy_of_modes(self, signal):
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        energy_fiedler = power[1] / total_energy 
        energy_first3 = np.sum(power[1:4]) / total_energy 
        th = TopoHandler()
        knee = th.knee_method(self.G.e)
        energy_knee = np.sum(power[1:knee]) / total_energy 
        return energy_fiedler, energy_first3, energy_knee

    def fiedler_projection_ratio(self, signal):
        fiedler = self.G.U[:, 1].reshape(-1, 1) 
        projection = float(signal.T @ fiedler)  
        norm_proj = projection**2
        energy = self.dirichlet(signal, norm=False)

        if np.isnan(energy) or np.isnan(norm_proj):
            return np.nan
        if energy <= 1e-8 or norm_proj <= 1e-10:
            return np.nan

        return float(norm_proj / energy)
    
    def fiedler_projection(self, signal):
        fiedler = self.G.U[:, 1].reshape(-1, 1)  
        return float((signal.T @ fiedler).item())

    def fiedler_cosine_similarity(self, signal):
        fiedler = self.G.U[:, 1].reshape(-1, 1)
        signal = signal - signal.mean()  
        f_norm = np.linalg.norm(fiedler)
        s_norm = np.linalg.norm(signal)
        
        if f_norm < 1e-8 or s_norm < 1e-8:
            return np.nan
        
        return float((signal.T @ fiedler) / (s_norm * f_norm)) 
    def spectral_skewness(self, signal):
        power = self.power_spectrum(signal)
        eigenvalues = self.G.e
        mean = np.sum(eigenvalues * power) / np.sum(power)
        centered = eigenvalues - mean
        skewness = np.sum((centered ** 3) * power) / (np.sum(power) * (np.std(centered) ** 3) + 1e-12)
        return skewness

    def spectral_kurtosis(self, signal):
        power = self.power_spectrum(signal)
        eigenvalues = self.G.e
        mean = np.sum(eigenvalues * power) / np.sum(power)
        centered = eigenvalues - mean
        kurtosis = np.sum((centered ** 4) * power) / (np.sum(power) * (np.std(centered) ** 4) + 1e-12)
        return kurtosis

    def high_mode_energy_fraction(self, signal, knee=None):
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        if knee is None:
            th = TopoHandler()
            knee = th.knee_method(self.G.e)
        high_mode_energy = np.sum(power[knee:]) / total_energy
        return high_mode_energy

    def gft_sparsity(self, signal, threshold=0.01):
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        sparse_modes = np.sum(power / total_energy < threshold)
        return sparse_modes / len(power)

    def signal_topk_concentration(self, signal, k=5):
        signal_flat = signal.flatten()
        topk_sum = np.sum(np.sort(np.abs(signal_flat))[-k:])
        total_sum = np.sum(np.abs(signal_flat)) + 1e-12
        return topk_sum / total_sum
    

    def signal_smoothness(self, signal):
        W = self.G.W.toarray()
        diff_matrix = signal - signal.T
        squared_diffs = (diff_matrix ** 2)
        smoothness = 0.5 * np.sum(W * squared_diffs)
        return float(smoothness)

    def graph_total_variation(self, signal):
        W = self.G.W.toarray()
        diff_matrix = np.abs(signal - signal.T)
        gtv = 0.5 * np.sum(W * diff_matrix)
        return float(gtv)

    def dirichlet_norm_variance(self, signal):
        L = self.G.L.toarray()
        energy = float((signal.T @ L @ signal).item())
        variance = np.var(signal)
        if variance < 1e-10:
            return np.nan
        return energy / variance

    def spectral_flatness(self, signal):
        U = self.G.U
        x_hat = U.T @ signal
        power = np.abs(x_hat.flatten()) ** 2 + 1e-12  
        geometric_mean = np.exp(np.mean(np.log(power)))
        arithmetic_mean = np.mean(power)
        return float(geometric_mean / arithmetic_mean)
    
    def mode_energy_fraction(self, signal, num_modes=1, skip_zero=True):
        """
        Compute the cumulative energy fraction of the first num_modes modes.
        If skip_zero is True, mode counting starts from the first non-zero mode.
        """
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        if skip_zero:
            mode_start = 1
        else:
            mode_start = 0
        end = mode_start + num_modes
        energy_fraction = np.sum(power[mode_start:end]) / total_energy
        return energy_fraction

    def energy_first_mode(self, signal):
        return self.mode_energy_fraction(signal, num_modes=1)

    def energy_first2_modes(self, signal):
        return self.mode_energy_fraction(signal, num_modes=2)

    def energy_first3_modes(self, signal):
        return self.mode_energy_fraction(signal, num_modes=3)

    def energy_first4_modes(self, signal):
        return self.mode_energy_fraction(signal, num_modes=4)

    def energy_per_mode(self, signal, modes=[1, 2, 3, 4]):
        """
        Compute the proportion of total signal energy in specified modes.

        Parameters:
            signal: (n, 1) shaped numpy array
            modes: list of mode indices (1-indexed)

        Returns:
            Dictionary of {mode_index: energy_fraction}
        """
        power = self.power_spectrum(signal)
        total_energy = np.sum(power)
        mode_energies = {}

        for mode in modes:
            if mode >= len(power):
                mode_energies[f"mode_{mode}_energy"] = np.nan
            else:
                mode_energies[f"mode_{mode}_energy"] = power[mode] / total_energy

        return mode_energies
    

def calc_cliffs_delta(group1, group2):
    n1, n2 = group1.size, group2.size
    comp = group1[:, None] - group2
    return (np.sum(comp > 0) - np.sum(comp < 0)) / (n1 * n2)


class DatasetSmoothness:
    def __init__(self, ph, nxs, y, study_id):
        self.ph = ph
        self.nxs = nxs
        self.y = y
        self.study_id = study_id
        self.sample_metrics = self._sample_level_metrics()
        self.sum_dfs = self._compute_summary_metrics()

    def _sample_level_metrics(self):
        results = defaultdict(lambda: defaultdict(list))

        for pathway_id, signal_df in self.ph.pathway_mx_dict.items():
            if pathway_id not in self.nxs.adj_mx_dict:
                continue

            A = self.nxs.adj_mx_dict[pathway_id]
            node_order = self.nxs.node_order[pathway_id]
            if not all(n in signal_df.columns for n in node_order):
                continue

            signal_df = signal_df[node_order]
            sm = SmoothMetrics(A)

            for _, signal in signal_df.iterrows():
                signal = signal.values.reshape(-1, 1)

                results['dirichlet_energy'][pathway_id].append(sm.dirichlet(signal))
                # results['centroid'][pathway_id].append(sm.spectral_centroid(signal))
                # results['centroid_spread'][pathway_id].append(sm.centroid_spread(signal))
                # results['spectral_entropy'][pathway_id].append(sm.spectral_entropy(signal))
                # ef, ef3, ek = sm.energy_of_modes(signal)
                # results['energy_fiedler'][pathway_id].append(ef)
                # results['energy_first3'][pathway_id].append(ef3)
                # results['energy_knee'][pathway_id].append(ek)
                v, abs_z, z = sm.variance(signal)
                # results['variance'][pathway_id].append(v)
                # results['abs_z_sum'][pathway_id].append(abs_z)
                results['z_sum'][pathway_id].append(z)
                # results['fiedler_proj_ratio'][pathway_id].append(sm.fiedler_projection_ratio(signal))
                results['fiedler_projection'][pathway_id].append(sm.fiedler_projection(signal))
                # results['fiedler_cosine'][pathway_id].append(sm.fiedler_cosine_similarity(signal))
                smoothness = sm.signal_smoothness(signal)
                gtv = sm.graph_total_variation(signal)
                dirichlet_norm_var = sm.dirichlet_norm_variance(signal)
                spectral_flat = sm.spectral_flatness(signal)

                # results['signal_smoothness'][pathway_id].append(smoothness)
                results['graph_total_variation'][pathway_id].append(gtv)
                # results['dirichlet_norm_variance'][pathway_id].append(dirichlet_norm_var)
                # results['spectral_flatness'][pathway_id].append(spectral_flat)
           
                # results['spectral_skewness'][pathway_id].append(sm.spectral_skewness(signal))
                # results['spectral_kurtosis'][pathway_id].append(sm.spectral_kurtosis(signal))
                # results['high_mode_energy'][pathway_id].append(sm.high_mode_energy_fraction(signal))
                # results['gft_sparsity'][pathway_id].append(sm.gft_sparsity(signal))
                # results['signal_concentration_top5'][pathway_id].append(sm.signal_topk_concentration(signal, k=5))
             
                # results['energy_first_mode'][pathway_id].append(sm.energy_first_mode(signal))
                # results['energy_first2_modes'][pathway_id].append(sm.energy_first2_modes(signal))
                # results['energy_first3_modes'][pathway_id].append(sm.energy_first3_modes(signal))
                # results['energy_first4_modes'][pathway_id].append(sm.energy_first4_modes(signal))
                # mode_energy_dict = sm.energy_per_mode(signal, modes=[1, 2, 3, 4])
                # for mode_key, energy_value in mode_energy_dict.items():
                #     results[mode_key][pathway_id].append(energy_value)

        return {metric: pd.DataFrame(vals, index=signal_df.index) for metric, vals in results.items()}

    def _compute_summary_metrics(self):
        summary_results = {}
        for metric, df in self.sample_metrics.items():
            summaries = []
            for pathway_id in df.columns:
                group1 = df[pathway_id][self.y].dropna()
                group2 = df[pathway_id][~self.y].dropna()
                if len(group1) < 2 or len(group2) < 2:
                    summaries.append({'pathway_id': pathway_id, 'pvalue': np.nan, 'cliffs_delta': np.nan, 'value': np.nan})
                    continue
                stat, pval = mannwhitneyu(group1, group2, alternative='two-sided')
                delta = calc_cliffs_delta(group1.values, group2.values)
                mean_value = df[pathway_id].mean()
                summaries.append({
                    'pathway_id': pathway_id,
                    'pvalue': pval,
                    'cliffs_delta': delta,
                    'value': mean_value
                })
            df_summary = pd.DataFrame(summaries)
            df_summary['qvals'] = multipletests(df_summary['pvalue'].fillna(1), method='fdr_bh')[1]
            df_summary['p_sig'] = df_summary['pvalue'] < 0.05
            df_summary['q_sig'] = df_summary['qvals'] < 0.05 
            summary_results[metric] = df_summary
        return summary_results
    
    def summarise_significant_pathways(self, fdr=True):
        summary = {}
        for metric, df in self.sum_dfs.items():
            sig_col = 'q_sig' if fdr else 'p_sig'
            num_significant = df[sig_col].sum()
            summary[metric] = num_significant
        return pd.Series(summary, name='num_significant_pathways')

    def get_significant_pathways_table(self, fdr=True):
        records = []
        sig_col = 'q_sig' if fdr else 'p_sig'
        for metric, df in self.sum_dfs.items():
            sig_df = df[df[sig_col]]
            for _, row in sig_df.iterrows():
                records.append({
                    'metric': metric,
                    'pathway_id': row['pathway_id'],
                    'cliffs_delta': row['cliffs_delta'],
                    'pvalue': row['pvalue'],
                    'qval': row['qvals']
                })
        return pd.DataFrame(records)


def save_effect_sizes(sm: DatasetSmoothness, network_method: str):
    output_dir = f"./R3_GSP/effect_sizes/{network_method}"
    os.makedirs(output_dir, exist_ok=True)

    combined_df = pd.concat([
        df.assign(metric=metric) for metric, df in sm.sum_dfs.items()
    ], ignore_index=True)

    if 'value' in combined_df.columns:
        combined_df = combined_df.rename(columns={'value': 'metric_value'})

    combined_df.to_csv(os.path.join(output_dir, f"{sm.study_id}.csv"), index=False)

    significant_df = sm.get_significant_pathways_table()
    significant_df.to_csv(os.path.join(output_dir, f"{sm.study_id}_significant_pathways.csv"), index=False)

network_path = "/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/combined_network.pkl"

def save_sample_metrics_per_study_and_network(study_id, study_metrics_dict, base_dir):

    for network_method, sm in study_metrics_dict.items():
        records = []
        for metric, df in sm.sample_metrics.items():
            for sample_id in df.index:
                for pathway_id in df.columns:
                    val = df.at[sample_id, pathway_id]
                    records.append({
                        'study_id': study_id,
                        'sample_id': sample_id,
                        'pathway_id': pathway_id,
                        'metric': metric,
                        'value': val
                    })

        df_out = pd.DataFrame(records)
        output_dir = os.path.join(base_dir, network_method)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{study_id}.csv")
        df_out.to_csv(out_path, index=False)

def build_network(method, ph, chebi2smiles, global_node_index):
    if method == 'abundance':
        return topo_sspa.AbundanceNx(ph, global_node_index=global_node_index)
    elif method == 'structure':
        return topo_sspa.TanimotoNx(ph, chebi2smiles, global_node_index=global_node_index, knn=True)
    elif method == 'partial_correlation_knn':
        return topo_sspa.PartialCorrelationKNNNx(ph, auto_alpha=True,global_node_index=global_node_index, threshold=0, knn=True)
    elif method == 'reaction':
        return topo_sspa_PPR.ReactionNx(ph,network_path=network_path,alpha='cv')
    else:
        raise ValueError(f"Unknown network method: {method}")

# def run_all_analyses():
#     network_methods = ['abundance', 'structure', 'partial_correlation_knn', 'reaction']

#     for study in studies:
#         study_id = study['study_id']
#         df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_data_df.csv')
#         meta_df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_meta_df.csv')
#         chebi2smiles_df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_chebi2smiles.csv')
#         chebi2smiles_df.columns = ['chebi_id', 'smiles']
#         chebi2smiles = dict(zip(chebi2smiles_df['chebi_id'].astype(str), chebi2smiles_df['smiles']))

#         reactome = sspa.process_reactome(organism='Homo sapiens')
#         ph = topo_sspa.PathwayHandler(df, reactome, min_entity=5)
#         y = meta_df[study['phenotypes']] == study['group1']

#         for method in network_methods:
#             nxs = build_network(method, ph, chebi2smiles, global_node_index)
#             sm = DatasetSmoothness(ph, nxs, y, study_id)
#             save_effect_sizes(sm, method)

def run_all_analyses():
    network_methods = ['abundance', 'structure','partial_correlation_knn','reaction']

    for study in studies:
        study_id = study['study_id']
        df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_data_df.csv')
        meta_df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_meta_df.csv')
        chebi2smiles_df = pd.read_csv(f'/Users/finnkane/Desktop/topo_sspa_finn/data/single_df1/{study_id}_chebi2smiles.csv')
        chebi2smiles_df.columns = ['chebi_id', 'smiles']
        chebi2smiles = dict(zip(chebi2smiles_df['chebi_id'].astype(str), chebi2smiles_df['smiles']))

        reactome = sspa.process_reactome(organism='Homo sapiens')
        ph = topo_sspa.PathwayHandler(df, reactome, min_entity=5)
        y = meta_df[study['phenotypes']] == study['group1']

        study_metrics_dict = {}

        for method in network_methods:
            nxs = build_network(method, ph, chebi2smiles, global_node_index)
            sm = DatasetSmoothness(ph, nxs, y, study_id)
            save_effect_sizes(sm, method)
            study_metrics_dict[method] = sm

        # save_sample_metrics_per_study_and_network(
        #     study_id, 
        #     study_metrics_dict, 
        #     base_dir="/Users/finnkane/Desktop/topo_sspa_finn/R3_GSP"
        # )


if __name__ == "__main__":
    run_all_analyses()
