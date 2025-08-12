from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
import pygsp
import kneed
import numpy as np
import pandas as pd
from typing import Dict



class TopoHandler:
    """
    A class to handle topological operations on graphs, including computing the Graph Fourier Transform (GFT),
    analyzing eigenvalue properties, and determining the number of modes using the knee method.
    Methods
    -------
    gft(A: np.ndarray, signal: np.ndarray) -> np.ndarray:
        Computes the Graph Fourier Transform (GFT) of a signal on a graph.
    convex_or_concave(x, y) -> str:
        Determines whether a curve (eigenvalues) is increasing convex or concave.
    knee_method(eigenvalues) -> int:
        Determines the number of modes to retain based on the eigenvalues using the knee method.
    """
    @staticmethod
    def gft(A:np.ndarray, signal: np.ndarray) -> np.ndarray:
            G = pygsp.graphs.Graph(A)
            G.compute_fourier_basis()
            gft_mx = np.dot(G.U.T, signal).T 
            return gft_mx, G.e # (n samples, m modes), eigenvalues
    
    @staticmethod
    def convex_or_concave(x, y) -> str:
        """Are the eigenvalues incresing convex or concave
        """
        dy_dx = np.gradient(y, x)  
        d2y_dx2 = np.gradient(dy_dx, x) 
        if np.mean(d2y_dx2) > 0:
            return "convex"
        else:
            return  "concave"
 
    def knee_method(self, eigenvalues) -> int:
        curve_type = self.convex_or_concave(np.arange(len(eigenvalues)), eigenvalues)
        kl = kneed.KneeLocator(x=np.arange(len(eigenvalues)), y=eigenvalues, curve=curve_type, direction="increasing", online=True)
        n_modes = kl.knee
        if n_modes is None: # if there is no knee point, select all modes
            n_modes = len(eigenvalues)
        if n_modes ==0: # if the first mode is the knee point, select the fiedler mode
            n_modes +=1 # we ignore the first mode
        n_modes +=1 # python indexing
        return n_modes


class TopoSspa_SVD(TopoHandler, BaseEstimator, TransformerMixin):
    """
    A class for performing topological signal processing using Singular Value Decomposition (SVD) on pathway-specific networks.
    Parameters
    ----------
    networks : Dict[str, np.ndarray]
        A dictionary where keys are pathway IDs and values are weighted adjacency matrices representing 
        the networks for each pathway.
    random_state : int, optional, default=0
        Random seed for reproducibility in PCA.
    num_mode_method : str, optional, default='set_amount'
        Method for selecting the number of modes to retain. Options are:
        - 'set_amount': Use a fixed number of modes defined by `global_num_modes`.
        - 'all': Use all available modes.
        - 'knee': Use the "knee" method to determine the optimal number of modes.
    global_num_modes : int, optional, default=2
        The global number of modes to retain when `num_mode_method` is set to 'set_amount'. 
        Note that an additional mode is added internally to account for the first mode being ignored.
    Attributes
    ----------
    n_modes : Dict[str, int]
        A dictionary storing the number of modes retained for each pathway.
    fitted_models : Dict[str, PCA]
        A dictionary storing the fitted PCA models for each pathway.
    scalers : Dict[str, StandardScaler]
        A dictionary storing the scalers used to normalize the modes for each pathway.
    molecular_importance : Dict[str, pd.DataFrame]
        A dictionary storing the PCA loadings (importance of each molecular feature) for each pathway.
    is_fitted_ : bool
        A flag indicating whether the model has been fitted.
    Methods
    -------
    _num_mode_selection(gft_mx: np.ndarray, eigenvalues: np.ndarray) -> int
        Internal method to determine the number of modes to retain based on the selected `num_mode_method`.
    fit(pathway_mx_dict: Dict[str, pd.DataFrame]) -> TopoSspa_SVD
        Fits the model to the provided pathway-specific data matrices. Performs graph Fourier transform (GFT),
        scales the modes, and fits PCA for each pathway.
    transform(pathway_mx_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame
        Transforms the input pathway-specific data matrices using the fitted models. Returns a DataFrame
        containing the PCA scores for each pathway.
    Notes
    -----
    - The first mode in the GFT is ignored as it is assumed to be completely smooth.
    - The PCA is performed with a single principal component (n_components=1) for each pathway.
    """

    def __init__(self, networks: Dict[str, np.ndarray], random_state: int=0, num_mode_method: str='set_amount', global_num_modes: int=2):
        super().__init__()
        self.networks = networks
        self.random_state = random_state
        self.num_mode_method = num_mode_method
        self.global_num_modes = global_num_modes +1 
        self.n_modes = {}
        self.fitted_models = {}
        self.scalers = {}
        self.molecular_importance = {}

    def _num_mode_selection(self, gft_mx: np.ndarray, eigenvalues: np.ndarray) -> int:
        if self.num_mode_method == 'set_amount':
            return self.global_num_modes
        elif self.num_mode_method == 'all':
            return int(gft_mx.shape[1])
        elif self.num_mode_method == 'knee':
            return self.knee_method(eigenvalues)

    def fit(self, pathway_mx_dict: Dict[str, pd.DataFrame]):
        for pathway_id, single_pathway_matrix in pathway_mx_dict.items():

            A = self.networks[pathway_id]
            signal = single_pathway_matrix.T.values
            gft_mx, eigenvalues = self.gft(A, signal)

            n_modes = self._num_mode_selection(gft_mx, eigenvalues)
            self.n_modes[pathway_id] = n_modes
            gft_mx = gft_mx[:, 1:n_modes]

            scaler = StandardScaler().fit(gft_mx)
            self.scalers[pathway_id] = scaler  
            gft_mx = scaler.transform(gft_mx) 

            pca = PCA(n_components=1, random_state=self.random_state)
            self.fitted_models[pathway_id] = pca.fit(gft_mx)

            loadings = pca.components_[0]
            self.molecular_importance[pathway_id] = pd.DataFrame(
                loadings, columns=['PC1_Loadings'])
        self.is_fitted_ = True
        return self 
        
    def transform(self, pathway_mx_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        check_is_fitted(self, 'is_fitted_')
        scores = []
        for pathway_id, single_pathway_matrix in pathway_mx_dict.items():
            A = self.networks[pathway_id]
            signal = single_pathway_matrix.T.values

            gft_mx, _ = self.gft(A, signal)
            n_modes = self.n_modes[pathway_id]
            gft_mx = gft_mx[:, 1:n_modes]

            scaler = self.scalers[pathway_id]
            gft_mx = scaler.transform(gft_mx)

            pca = self.fitted_models[pathway_id]
            scores.append(pca.transform(gft_mx)[:, 0])

        scores_df = pd.DataFrame(scores, index=pathway_mx_dict.keys(), columns=single_pathway_matrix.index).T
        return scores_df
    


class TopoSspa_KPCA(TopoHandler, BaseEstimator, TransformerMixin):
    """
    A class for performing topological signal processing using rbf kernel PCA on pathway-specific networks.
    Parameters
    ----------
    networks : Dict[str, np.ndarray]
        A dictionary where keys are pathway IDs and values are weighted adjacency matrices representing the networks.
    random_state : int, optional, default=0
        Random seed for reproducibility in the KPCA process.
    num_mode_method : str, optional, default='set_amount'
        Method for selecting the number of modes to retain in the GFT. Options are:
        - 'set_amount': Use a fixed number of modes defined by `global_num_modes`.
        - 'all': Use all available modes.
        - 'knee': Use the "knee" method to determine the optimal number of modes.
    global_num_modes : int, optional, default=2
        The global number of modes to retain when `num_mode_method` is set to 'set_amount'. 
        Note that an additional mode is ignored as the first mode is assumed to be completely smooth.
    Attributes
    ----------
    n_modes : dict
        A dictionary storing the number of modes retained for each pathway.
    fitted_models : dict
        A dictionary storing the fitted KPCA models for each pathway.
    scalers : dict
        A dictionary storing the StandardScaler objects used to scale the GFT modes for each pathway.
    is_fitted_ : bool
        A flag indicating whether the model has been fitted.
    Methods
    -------
    fit(pathway_mx_dict: Dict[str, pd.DataFrame]) -> self
        Fits the KPCA models to the GFT-transformed data for each pathway.
    transform(pathway_mx_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame
        Transforms the input data using the fitted KPCA models and returns the transformed scores.
    _num_mode_selection(gft_mx: np.ndarray, eigenvalues: np.ndarray) -> int
        Determines the number of modes to retain based on the selected `num_mode_method`.
    Notes
    -----
    - The first mode in the GFT is ignored as it is assumed to be completely smooth.
    """

    def __init__(self, networks: Dict[str, np.ndarray], random_state: int=0, num_mode_method: str='set_amount', global_num_modes: int=2):
        super().__init__()
        self.networks = networks
        self.random_state = random_state
        self.num_mode_method = num_mode_method
        self.global_num_modes = global_num_modes +1 
        self.n_modes = {}
        self.fitted_models = {}
        self.scalers = {}

    def _num_mode_selection(self, gft_mx: np.ndarray, eigenvalues: np.ndarray) -> int:
        if self.num_mode_method == 'set_amount':
            return self.global_num_modes
        elif self.num_mode_method == 'all':
            return int(gft_mx.shape[1])
        elif self.num_mode_method == 'knee':
            return self.knee_method(eigenvalues)

    def fit(self, pathway_mx_dict: Dict[str, pd.DataFrame]):
        for pathway_id, single_pathway_matrix in pathway_mx_dict.items():

            # gft
            A = self.networks[pathway_id]
            signal = single_pathway_matrix.T.values
            gft_mx, eigenvalues = self.gft(A, signal)

            # filter modes 
            n_modes = self._num_mode_selection(gft_mx, eigenvalues)
            self.n_modes[pathway_id] = n_modes
            gft_mx = gft_mx[:, 1:n_modes]

            # scale modes for PCA
            scaler = StandardScaler().fit(gft_mx)
            self.scalers[pathway_id] = scaler  
            gft_mx = scaler.transform(gft_mx) 

            # fit kpca
            kpca = KernelPCA(n_components=1, kernel="rbf", random_state=self.random_state)
            self.fitted_models[pathway_id] = kpca.fit(gft_mx)

        self.is_fitted_ = True
        return self 
        
    def transform(self, pathway_mx_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        check_is_fitted(self, 'is_fitted_')
        # For each fitted model, transform the data
        scores = []
        for pathway_id, single_pathway_matrix in pathway_mx_dict.items():
            A = self.networks[pathway_id]
            signal = single_pathway_matrix.T.values

            gft_mx, _ = self.gft(A, signal)
            n_modes = self.n_modes[pathway_id]
            gft_mx = gft_mx[:, 1:n_modes]

            scaler = self.scalers[pathway_id]
            gft_mx = scaler.transform(gft_mx)

            kpca = self.fitted_models[pathway_id]
            scores.append(kpca.transform(gft_mx)[:, 0])

        scores_df = pd.DataFrame(scores, index=pathway_mx_dict.keys(), columns=single_pathway_matrix.index).T
        return scores_df
 