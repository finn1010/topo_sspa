import typing 
from typing import Dict
from abc import ABC, abstractmethod
from topo_sspa.pathway_handler import PathwayHandler
import numpy as np
import pygsp
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV
import pandas as pd
import math
import pickle
import networkx as nx

class Networks(ABC):
    """
    Template class for pathway networks.
    """
    @property
    @abstractmethod
    def network_type(self) -> str:
        pass
    
    @abstractmethod
    def process_graphs(self) -> Dict[str, np.ndarray]:
        pass


class AbundanceNx(Networks):

    def __init__(self, pathway_handler: PathwayHandler, global_node_index, k_method: str = 'sqrt_n'):
        self.ph = pathway_handler

        if k_method == 'sqrt_n':
            self.k_method = k_method
        else:
            raise NotImplementedError(f"k_method '{k_method}' is not implemented.")
        self.global_node_index = global_node_index 
        self.node_mapping = {} 
        self.node_order = {}  
        self.adj_mx_dict = self.process_graphs()

    @property
    def network_type(self) -> str:
        return 'abundance-knn'

    def select_k(self, n: int) -> int:
        if self.k_method == 'sqrt_n':
            return round(np.sqrt(n))

    def minmax_normalise(self, adj: np.ndarray) -> np.ndarray:
        if np.max(adj) == np.min(adj):
            return np.zeros_like(adj)
        return (adj - np.min(adj)) / (np.max(adj) - np.min(adj) + 1e-6)


    def process_graphs(self) -> Dict[str, np.ndarray]:
        adj_mx_dict = {}
        for pathway_id, X in self.ph.pathway_mx_dict.items():
            self.node_mapping[pathway_id] = {str(node_id): self.global_node_index[str(node_id)] for node_id in X.columns}
            self.node_order[pathway_id] = list(X.columns)
            G = pygsp.graphs.NNGraph(X.T, k=self.select_k(X.shape[1]), dist_type='euclidean')


            adj = G.W.toarray()

            adj = self.minmax_normalise(adj)
            np.fill_diagonal(adj, 0)


            adj_mx_dict[pathway_id] = adj
        return adj_mx_dict



class TanimotoNx(Networks):
    """
    A class to compute Tanimoto similarity-based networks for molecular pathways.
    Rescales all adjacency matrices to unit mean over nonzero entries for comparability.
    """

    def __init__(self, pathway_handler: PathwayHandler, id2smiles: Dict[str, str], global_node_index, radius: int = 3, fp_size: int = 2048, knn=True):
        self.ph = pathway_handler
        self.id2smiles = id2smiles
        self.radius = radius
        self.fp_size = fp_size
        self.knn = knn
        self.global_node_index = global_node_index 
        self.node_mapping = {}  
        self.node_order = {}  
        self.adj_mx_dict = self.process_graphs()

    @property
    def network_type(self) -> str:
        return 'tanimoto'

    def calculate_tanimoto_similarity(self, smiles_list) -> np.ndarray:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, fpSize=self.fp_size)
        fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles_list]

        n = len(fps)
        similarity_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                similarity = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity
        return similarity_matrix

    def to_knn(self, adj_mx: np.ndarray) -> np.ndarray:
        n = adj_mx.shape[0]
        k = round(np.sqrt(n))
        knn_matrix = np.zeros((n, n))
        for i in range(n):
            top_k_indices = np.argsort(adj_mx[i, :])[::-1][:k]
            knn_matrix[i, top_k_indices] = adj_mx[i, top_k_indices]
        return np.maximum(knn_matrix, knn_matrix.T)  

    def minmax_normalise(self, adj: np.ndarray) -> np.ndarray:
        if np.max(adj) == np.min(adj):
            return np.zeros_like(adj)
        return (adj - np.min(adj)) / (np.max(adj) - np.min(adj) + 1e-6)


    def process_graphs(self) -> Dict[str, np.ndarray]:
        adj_mx_dict = {}
        for pathway_id, X in self.ph.pathway_mx_dict.items():
            self.node_mapping[pathway_id] = {str(node_id): self.global_node_index[str(node_id)] for node_id in X.columns}
            self.node_order[pathway_id] = list(X.columns)
            smiles_list = [self.id2smiles[mol_id] for mol_id in X.columns]
            adj = self.calculate_tanimoto_similarity(smiles_list)
            if self.knn:
                adj = self.to_knn(adj)
            adj = self.minmax_normalise(adj)
            adj_mx_dict[pathway_id] = adj
        return adj_mx_dict

class PartialCorrelationNx(Networks):
    """
    Constructs sparse partial correlation networks using Graphical Lasso.
    Supports log-transformation, thresholding of weak edges, and auto alpha selection via cross-validation.
    Adjacency matrices are rescaled to have unit mean over nonzero entries.
    """

    def __init__(self,
                 pathway_handler: PathwayHandler,
                 global_node_index,
                 alpha: float = 0.01,
                 threshold: float = 0.0,
                 log_transform: bool = False,
                 auto_alpha: bool = False):
        self.ph = pathway_handler
        self.alpha = alpha
        self.threshold = threshold
        self.log_transform = log_transform
        self.auto_alpha = auto_alpha
        self.global_node_index = global_node_index  
        self.node_mapping = {}  
        self.node_order = {}  
        self.adj_mx_dict = self.process_graphs()

    @property
    def network_type(self) -> str:
        return 'partial-correlation'

    def minmax_normalise(self, adj: np.ndarray) -> np.ndarray:
        if np.max(adj) == np.min(adj):
            return np.zeros_like(adj)
        return (adj - np.min(adj)) / (np.max(adj) - np.min(adj) + 1e-6)


    def process_graphs(self) -> Dict[str, np.ndarray]:
        adj_mx_dict = {}

        for pathway_id, X in self.ph.pathway_mx_dict.items():
            self.node_mapping[pathway_id] = {str(node_id): self.global_node_index[str(node_id)] for node_id in X.columns}
            self.node_order[pathway_id] = list(X.columns)
            X_proc = np.log1p(X) if self.log_transform else X
            X_centered = X_proc - X_proc.mean(axis=0)

            try:
                if self.auto_alpha:
                    model = GraphicalLassoCV(cv=7, alphas=np.logspace(np.log10(0.2), np.log10(0.4), 10)).fit(X_centered)
                    alpha_used = model.alpha_
                else:
                    model = GraphicalLasso(alpha=self.alpha, max_iter=1000).fit(X_centered)
                    alpha_used = self.alpha

                precision = model.precision_
                D_inv_sqrt = np.diag(1 / np.sqrt(np.diag(precision)))
                partial_corr = -D_inv_sqrt @ precision @ D_inv_sqrt
                np.fill_diagonal(partial_corr, 0)

                adj_mx = np.abs(partial_corr)
                adj_mx[adj_mx < self.threshold] = 0

                adj_mx = self.minmax_normalise(adj_mx)


                adj_mx_dict[pathway_id] = adj_mx

            except Exception as e:
                adj_mx_dict[pathway_id] = np.zeros((X.shape[1], X.shape[1]))

        return adj_mx_dict



class PartialCorrelationKNNNx(Networks):
    """
    Constructs sparse partial correlation networks using Graphical Lasso.
    Supports log-transformation, thresholding, kNN pruning, and auto alpha selection via cross-validation.
    Adjacency matrices are min-max normalised after pruning.
    """

    def __init__(self,
                 pathway_handler: PathwayHandler,
                 global_node_index,
                 alpha: float = 0.01,
                 threshold: float = 0,
                 log_transform: bool = False,
                 auto_alpha: bool = False,
                 knn: bool = False,
                 k_method: str = 'sqrt_n',
                 skip_zero_algebraic: bool = False):
        self.ph = pathway_handler
        self.alpha = alpha
        self.threshold = threshold
        self.log_transform = log_transform
        self.auto_alpha = auto_alpha
        self.knn = knn
        self.k_method = k_method
        self.skip_zero_algebraic = skip_zero_algebraic
        self.global_node_index = global_node_index
        self.node_mapping = {}
        self.node_order = {}
        self.adj_mx_dict = self.process_graphs()

    @property
    def network_type(self) -> str:
        return 'partial-correlation-knn' if self.knn else 'partial-correlation'

    def select_k(self, n: int) -> int:
        if self.k_method == 'sqrt_n':
            return round(np.sqrt(n))
        raise NotImplementedError(f"k_method '{self.k_method}' not implemented.")

    def minmax_normalise(self, adj: np.ndarray) -> np.ndarray:
        if np.max(adj) == np.min(adj):
            return np.zeros_like(adj)
        return (adj - np.min(adj)) / (np.max(adj) - np.min(adj) + 1e-6)

    def to_knn(self, adj_mx: np.ndarray) -> np.ndarray:
        n = adj_mx.shape[0]
        k = self.select_k(n)
        knn_matrix = np.zeros_like(adj_mx)

        for i in range(n):
            row = adj_mx[i, :]
            non_zero_indices = np.flatnonzero(row)
            if len(non_zero_indices) == 0:
                continue
            sorted_indices = non_zero_indices[np.argsort(row[non_zero_indices])[::-1]]
            top_k_idx = sorted_indices[:min(k, len(sorted_indices))]
            knn_matrix[i, top_k_idx] = adj_mx[i, top_k_idx]

        return np.maximum(knn_matrix, knn_matrix.T)

    def process_graphs(self) -> Dict[str, np.ndarray]:
        adj_mx_dict = {}

        for pathway_id, X in self.ph.pathway_mx_dict.items():
            self.node_mapping[pathway_id] = {str(node_id): self.global_node_index[str(node_id)] for node_id in X.columns}
            self.node_order[pathway_id] = list(X.columns)
            if X.shape[0] < 5:
                continue

            X_proc = np.log1p(X) if self.log_transform else X
            X_centered = X_proc - X_proc.mean(axis=0)

            if np.any(np.var(X_centered, axis=0) < 1e-8):
                continue

            try:
                if self.auto_alpha:
                    n_samples = X_centered.shape[0]
                    if n_samples < 20:
                        alpha_range = np.logspace(np.log10(0.1), np.log10(0.5), 8)
                    elif n_samples < 50:
                        alpha_range = np.logspace(np.log10(0.06), np.log10(0.4), 10)
                    else:
                        alpha_range = np.logspace(np.log10(0.03), np.log10(0.2), 10)

                    model = GraphicalLassoCV(
                        alphas=alpha_range,
                        cv=7,
                        max_iter=1000
                    ).fit(X_centered)
                    alpha_used = model.alpha_
                else:
                    model = GraphicalLasso(alpha=self.alpha, max_iter=1000).fit(X_centered)
                    alpha_used = self.alpha



                D_inv_sqrt = np.diag(1 / np.sqrt(np.diag(precision)))
                partial_corr = -D_inv_sqrt @ precision @ D_inv_sqrt
                np.fill_diagonal(partial_corr, 0)


                adj_mx = np.abs(partial_corr)

                if self.knn:
                    adj_mx = self.to_knn(adj_mx)

                G = nx.from_numpy_array(adj_mx)
                algebraic_conn = nx.algebraic_connectivity(G)

                if algebraic_conn == 0:
                    if self.skip_zero_algebraic:
                        continue
                    else:
                        import matplotlib.pyplot as plt
                        pos = nx.spring_layout(G, seed=42)
                        plt.figure(figsize=(6, 5), dpi=300)
                        nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='grey')
                        plt.title(f"{pathway_id} (Algebraic Connectivity = 0)")
                        plt.tight_layout()
                        # plt.savefig(f"./graphs_with_zero_algebraic_connectivity/{pathway_id}.png")

                if not nx.is_connected(G):
                    largest_cc = max(nx.connected_components(G), key=len)
                    subgraph = G.subgraph(largest_cc)
                    diameter = nx.diameter(subgraph)
                    component_size = len(largest_cc)
                else:
                    diameter = nx.diameter(G)
                    component_size = G.number_of_nodes()


                edge_count = np.count_nonzero(np.triu(adj_mx))
                adj_mx_dict[pathway_id] = adj_mx

        return adj_mx_dict


class ReactionNx:

    def __init__(self, pathway_handler, network_path: str, alpha: float | str = 0.85):
        self.ph = pathway_handler
        self.alpha = alpha  
        with open(network_path, 'rb') as f:
            self.G = pickle.load(f)['combined_graph']
        
        self.node_order = {}
        self.adj_mx_dict = self.process_graphs()

    @property
    def network_type(self) -> str:
        return 'ppr-knn'

    def run_personalised_pagerank(self, source_node: str, alpha: float) -> Dict[str, float]:
        personalization = {node: 0 for node in self.G.nodes()}
        personalization[source_node] = 1.0
        return nx.pagerank(self.G, alpha=alpha, personalization=personalization, max_iter=100)

    def evaluate_alpha(self, metabolites: list[str], alphas: list[float]) -> float:
        best_alpha, best_score = None, -np.inf

        for a in alphas:
            scores = []
            for source in metabolites:
                ppr_scores = self.run_personalised_pagerank(source, alpha=a)
                row = np.array([ppr_scores.get(t, 0.0) for t in metabolites if t != source])
                scores.append(np.mean(row))
            avg_score = np.mean(scores)
            if avg_score > best_score:
                best_score = avg_score
                best_alpha = a
        return best_alpha

    def process_graphs(self) -> Dict[str, np.ndarray]:
        adj_mx_dict = {}
        alpha_grid = [0.3, 0.5, 0.65, 0.75, 0.85, 0.95] if self.alpha == 'cv' else [self.alpha]

        for pathway_id, X in self.ph.pathway_mx_dict.items():
            observed_metabolites = [m for m in X.columns if m in self.G.nodes()]
            n = len(observed_metabolites)
            if n < 5:
                continue

            alpha_to_use = self.evaluate_alpha(observed_metabolites, alpha_grid) if self.alpha == 'cv' else self.alpha

            ppr_matrix = pd.DataFrame(index=observed_metabolites, columns=observed_metabolites, dtype=float)
            for source in observed_metabolites:
                ppr_scores = self.run_personalised_pagerank(source, alpha=alpha_to_use)
                for target in observed_metabolites:
                    ppr_matrix.loc[source, target] = ppr_scores.get(target, 0.0)

            np.fill_diagonal(ppr_matrix.values, 0.0)

            k = int(math.floor(n ** 0.5))
            adjacency_matrix = pd.DataFrame(0.0, index=observed_metabolites, columns=observed_metabolites, dtype=float)

            for source in ppr_matrix.index:
                top_k = ppr_matrix.loc[source].nlargest(k).index
                adjacency_matrix.loc[source, top_k] = ppr_matrix.loc[source, top_k]
                adjacency_matrix.loc[top_k, source] = ppr_matrix.loc[source, top_k]

            min_val = adjacency_matrix.min().min()
            max_val = adjacency_matrix.max().max()
            if max_val > min_val:
                adjacency_matrix = (adjacency_matrix - min_val) / (max_val - min_val)

            adj_mx_dict[pathway_id] = adjacency_matrix.to_numpy()
            self.node_order[pathway_id] = list(adjacency_matrix.columns)
            print('a;osdlkfals;dkfjal;dskfj')

        return adj_mx_dict