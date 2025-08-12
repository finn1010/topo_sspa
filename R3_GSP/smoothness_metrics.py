import pygsp
import numpy as np
from topo_sspa.models import TopoHandler
from pygsp import filters
from topo_sspa.models import TopoSspa_SVD, TopoSspa_KPCA
import pandas as pd 
import sspa
import os
import pandas as pd
from topo_sspa import PathwayHandler, AbundanceNx, TanimotoNx, PartialCorrelationNx, PartialCorrelationKNNNx
import topo_sspa_PPR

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

def calc_cliffs_delta(group1, group2):
    n1, n2 = group1.size, group2.size
    comp = group1[:, None] - group2
    more_group1 = np.sum(comp > 0)
    more_group2 = np.sum(comp < 0)
    return (more_group1 - more_group2) / (n1 * n2)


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
            return (energy/edge_sum).item()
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
        entropy = entropy / np.log2(len(power)) # normalise to [0, 1]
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

        # Apply numerical stability checks
        if np.isnan(energy) or np.isnan(norm_proj):
            return np.nan
        if energy <= 1e-8 or norm_proj <= 1e-10:
            return np.nan

        return float(norm_proj / energy)
    
    def fiedler_projection(self, signal):
        fiedler = self.G.U[:, 1].reshape(-1, 1)  
        return float(signal.T @ fiedler)
    def fiedler_cosine_similarity(self, signal):
        fiedler = self.G.U[:, 1].reshape(-1, 1)
        signal = signal - signal.mean() 
        f_norm = np.linalg.norm(fiedler)
        s_norm = np.linalg.norm(signal)
        
        if f_norm < 1e-8 or s_norm < 1e-8:
            return np.nan
        
        return float((signal.T @ fiedler) / (s_norm * f_norm)) 

    def wavelet_transform(self, signal, scales=[2, 5, 10, 15, 20, 25], kernel='heat'):

        wavelet_results = {}
        signal = signal.flatten()

        for scale in scales:
            if kernel == 'heat':
                filt = filters.Heat(self.G, tau=scale)
            elif kernel == 'mexican_hat':
                filt = filters.MexicanHat(self.G, Nf=32, scale=scale)
            elif kernel == 'meyer':
                filt = filters.Meyer(self.G)
            else:
                raise ValueError(f"Unsupported kernel: {kernel}")

            filtered = filt.filter(signal)
            wavelet_results[scale] = filtered  # shape: (n,)

        return wavelet_results
    
    def wavelet_energy_summary(self, signal, scales=[2, 5, 10, 15, 20]):
        signal = signal.flatten()
        energy_dict = {}
        wavelets = self.wavelet_transform(signal, scales=scales)
        total_energy = np.sum(signal**2)
        for scale, filt_signal in wavelets.items():
            energy_dict[f'wavelet_energy_{scale}'] = np.sum(filt_signal**2) / total_energy
        return energy_dict
    

    def topo_svd_projection(self, signal, num_mode_method='set_amount', global_num_modes=2, random_state=0):
        """
        Returns the topological SVD projection score for a single sample signal.
        The signal should be a 1D array (n_metabolites,).
        """
        signal = np.asarray(signal).flatten()
        signal_df = pd.DataFrame([signal], columns=[f's{i}' for i in range(len(signal))])
        pathway_mx_dict = {'temp': signal_df}
        networks = {'temp': self.A}

        model = TopoSspa_SVD(
            networks=networks,
            num_mode_method=num_mode_method,
            global_num_modes=global_num_modes,
            random_state=random_state
        )
        model.fit(pathway_mx_dict)
        result = model.transform(pathway_mx_dict)
        return float(result.values[0][0])


    def topo_kpca_projection(self, signal, num_mode_method='set_amount', global_num_modes=2, random_state=0):
        """
        Returns the topological KPCA projection score for a single sample signal.
        The signal should be a 1D array (n_metabolites,).
        """
        signal = np.asarray(signal).flatten()
        signal_df = pd.DataFrame([signal], columns=[f's{i}' for i in range(len(signal))])
        pathway_mx_dict = {'temp': signal_df}
        networks = {'temp': self.A}

        model = TopoSspa_KPCA(
            networks=networks,
            num_mode_method=num_mode_method,
            global_num_modes=global_num_modes,
            random_state=random_state
        )
        model.fit(pathway_mx_dict)
        result = model.transform(pathway_mx_dict)
        return float(result.values[0][0])


    def summary(self, signal):
        """
        Return a summary dictionary of smoothness, spectral, wavelet, and topological projection metrics.
        """
        dirichlet_energy = self.dirichlet(signal)
        spectral_centroid = self.spectral_centroid(signal)
        centroid_spread = self.centroid_spread(signal)
        spectral_entropy = self.spectral_entropy(signal)
        var, abs_z_sum, z_sum = self.variance(signal)
        energy_fiedler, energy_first3, energy_knee = self.energy_of_modes(signal)
        fiedler_proj_ratio = self.fiedler_projection_ratio(signal)
        fiedler_proj = self.fiedler_projection(signal)
        fiedler_cos_sim = self.fiedler_cosine_similarity(signal)
        # wavelet_energy = self.wavelet_energy_summary(signal)

        # topo_svd = {}
        # topo_kpca = {}

        # for k in [1, 2, 3, 4]:
        #     topo_svd[f"topo_svd_proj_k{k}"] = self.topo_svd_projection(
        #         signal, num_mode_method="set_amount", global_num_modes=k
        #     )
        #     topo_kpca[f"topo_kpca_proj_k{k}"] = self.topo_kpca_projection(
        #         signal, num_mode_method="set_amount", global_num_modes=k
        #     )

        # topo_svd["topo_svd_proj_all"] = self.topo_svd_projection(
        #     signal, num_mode_method="all"
        # )
        # topo_kpca["topo_kpca_proj_all"] = self.topo_kpca_projection(
        #     signal, num_mode_method="all"
        # )

        return {
            "dirichlet_energy": dirichlet_energy,
            "spectral_centroid": spectral_centroid,
            "centroid_spread": centroid_spread,
            "spectral_entropy": spectral_entropy,
            "variance": var,
            "mean_abs_signal": abs_z_sum,
            "mean_signal": z_sum,
            "energy_fiedler": energy_fiedler,
            "energy_first3": energy_first3,
            "energy_knee": energy_knee,
            "fiedler_projection_ratio": fiedler_proj_ratio,
            "fiedler_projection": fiedler_proj,
            "fiedler_cosine_similarity": fiedler_cos_sim,
            # **wavelet_energy,
            # **topo_svd,
            # **topo_kpca
        }


class DatasetSmoothness:

    def __init__(self, ph, nxs, y):
        self.ph = ph
        self.nxs = nxs
        self.y = y

        self.sample_metrics = self._sample_level_metrics()
        self.sum_dfs = self._sum_dfs()
        self.cliff_df = self._cliff_delta_df()

    def _sample_level_metrics(self,wavelet=False):
        results = defaultdict(lambda: defaultdict(list))
        for pathway_id, signal_df in self.ph.pathway_mx_dict.items():
            A = self.nxs.adj_mx_dict[pathway_id]
            sm = SmoothMetrics(A)

            for _, signal in signal_df.iterrows():
                signal = signal.values.reshape(-1, 1)

                dirichlet = sm.dirichlet(signal)
                centroid = sm.spectral_centroid(signal)
                centroid_spread = sm.centroid_spread(signal)
                spectral_entropy = sm.spectral_entropy(signal)
                energy_fiedler, energy_first3, energy_knee = sm.energy_of_modes(signal)
                variance, abs_z_sum, z_sum = sm.variance(signal)
                fiedler_proj_ratio = sm.fiedler_projection_ratio(signal)
                fiedler_proj = sm.fiedler_projection(signal)
                fiedler_cosine = sm.fiedler_cosine_similarity(signal)

                results['dirichlet'][pathway_id].append(dirichlet)
                results['centroid'][pathway_id].append(centroid)
                results['centroid_spread'][pathway_id].append(centroid_spread)
                results['spectral_entropy'][pathway_id].append(spectral_entropy)
                results['energy_fiedler'][pathway_id].append(energy_fiedler)
                results['energy_first3'][pathway_id].append(energy_first3)
                results['energy_knee'][pathway_id].append(energy_knee)
                results['variance'][pathway_id].append(variance)
                results['abs_z_sum'][pathway_id].append(abs_z_sum)
                results['z_sum'][pathway_id].append(z_sum)
                results['fiedler_proj_ratio'][pathway_id].append(fiedler_proj_ratio)
                results['fiedler_projection'][pathway_id].append(fiedler_proj)
                results['fiedler_cosine'][pathway_id].append(fiedler_cosine)

                if wavelet:
                    wavelet_outputs = sm.wavelet_transform(signal, scales=[2, 5, 10, 15, 20], kernel='heat')
                    wavelet_energies = sm.wavelet_energy_summary(signal)
                    results['wavelet_outputs'][pathway_id].append(wavelet_outputs)
                    for k, v in wavelet_energies.items():
                            results[k][pathway_id].append(v)

        return {metric: pd.DataFrame(vals, index=signal_df.index) for metric, vals in results.items()} 

    def _one_metric_sum_df(self, df):
        results = []
        df = df.copy()
        
        for pathway_id in df.columns:
            group1 = df[pathway_id][self.y].dropna()
            group2 = df[pathway_id][~self.y].dropna()

            if len(group1) < 2 or len(group2) < 2:
                results.append({
                    'pathway_id': pathway_id,
                    'mwu': np.nan,
                    'pvalue': np.nan,
                    'cliffs_delta': np.nan
                })
                continue

            res = mannwhitneyu(group1, group2, alternative='two-sided')
            delta = calc_cliffs_delta(group1.values, group2.values)

            results.append({
                'pathway_id': pathway_id,
                'mwu': res.statistic,
                'pvalue': res.pvalue,
                'cliffs_delta': delta
            })

        results = pd.DataFrame(results)
        results['p_sig'] = results['pvalue'] < 0.05
        results['p_trans'] = -np.log10(results['pvalue'].replace(0, np.nan))
        qvals = multipletests(results['pvalue'].fillna(1).values, method='fdr_bh')[1]
        results['qvals'] = qvals
        results['q_sig'] = results['qvals'] < 0.05
        results['q_trans'] = -np.log10(results['qvals'].replace(0, np.nan))
        return results

    
    def _sum_dfs(self):
        results = {}
        for metric, df in self.sample_metrics.items():
            results[metric] = self._one_metric_sum_df(df)
        return results
    
    def _cliff_delta_df(self):
        results = {}
        index = None
        for metric, df in self.sum_dfs.items():
            results[metric] = df['cliffs_delta'].tolist()
            if index is None:
                index = df['pathway_id']
        return pd.DataFrame(results, index=index)
    
