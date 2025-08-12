from sklearn.base import BaseEstimator, TransformerMixin
from topo_sspa.networks import AbundanceNx, TanimotoNx, PartialCorrelationNx, PartialCorrelationKNNNx
from topo_sspa.pathway_handler import PathwayHandler
from topo_sspa.models import TopoSspa_KPCA, TopoSspa_SVD
import sspa
import pandas as pd

network_path = '/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/combined_network.pkl'


class CvCompatEstTopo(BaseEstimator, TransformerMixin):
    def __init__(self, prs_pipeline, network_method, pathway_df, dr_method,
                 min_entity=5, destroy_topology=False, seed=0, id2smiles=None,
                 num_mode_method='set_amount', global_num_modes=2,
                 alpha_pcorr=0.01, alpha_ppr=0.85, threshold=0.05,
                 log_transform=False, auto_alpha=False,
                 network_path=network_path, adj_mx_dict=None):
        self.prs_pipeline = prs_pipeline
        self.network_method = network_method
        self.pathway_df = pathway_df
        self.dr_method = dr_method
        self.min_entity = min_entity
        self.destroy_topology = destroy_topology
        self.seed = seed
        self.id2smiles = id2smiles
        self.num_mode_method = num_mode_method
        self.global_num_modes = global_num_modes
        self.network_path = network_path
        self.alpha_pcorr = alpha_pcorr
        self.alpha_ppr = alpha_ppr
        self.threshold = threshold
        self.log_transform = log_transform
        self.auto_alpha = auto_alpha
        self.adj_mx_dict = adj_mx_dict

    def shuffle_to_destroy(self, X):
        shuffled_non_overlapping_data = pd.DataFrame()
        pathway_dict = sspa.utils.pathwaydf_to_dict(self.pathway_df)
        for pathway_id, non_overlap_set in pathway_dict.items():
            s_df = X[non_overlap_set]
            s_df_shuffled = s_df.sample(frac=1, axis=1, random_state=self.seed)
            s_df_shuffled.columns = s_df.columns
            shuffled_non_overlapping_data = pd.concat([shuffled_non_overlapping_data, s_df_shuffled], axis=1)
        return shuffled_non_overlapping_data

    def fit(self, X, y=None):
        self.preprocessor = self.prs_pipeline.fit(X)
        X_arr = self.preprocessor.transform(X)
        X = pd.DataFrame(X_arr, index=X.index, columns=X.columns)

        self.ph = PathwayHandler(X, self.pathway_df, min_entity=self.min_entity)

        if self.network_method == 'abundance':
            self.nxs = AbundanceNx(self.ph)
        elif self.network_method == 'structure':
            self.nxs = TanimotoNx(self.ph, id2smiles=self.id2smiles, knn=True)
        elif self.network_method == 'partial_corr':
            self.nxs = PartialCorrelationKNNNx(self.ph, auto_alpha=True, threshold=0, log_transform=False, knn=True)

        if self.destroy_topology:
            shuffled_non_overlapping_data = self.shuffle_to_destroy(X)
            self.ph = PathwayHandler(shuffled_non_overlapping_data, self.pathway_df, min_entity=self.min_entity)

        if self.dr_method == 'pca':
            self.model = TopoSspa_SVD(self.nxs.adj_mx_dict, num_mode_method=self.num_mode_method, global_num_modes=self.global_num_modes).fit(self.ph.pathway_mx_dict)
        elif self.dr_method == 'kpca':
            self.model = TopoSspa_KPCA(self.nxs.adj_mx_dict, num_mode_method=self.num_mode_method, global_num_modes=self.global_num_modes).fit(self.ph.pathway_mx_dict)

        pathway_scores_df = self.model.transform(self.ph.pathway_mx_dict)
        self.pathway_scores_ = pathway_scores_df.abs().sum(axis=0).to_dict()

        return self


    def transform(self, X, y=None):
        X_arr = self.preprocessor.transform(X)
        X = pd.DataFrame(X_arr, index=X.index, columns=X.columns)
        if self.destroy_topology:
            X = self.shuffle_to_destroy(X)
        self.ph = PathwayHandler(X, self.pathway_df, min_entity=self.min_entity)
        return self.model.transform(self.ph.pathway_mx_dict)


class CvCompatEstSspa(BaseEstimator, TransformerMixin):
    def __init__(self, prs_pipeline, pathway_df, dr_method, min_entity=5):
        self.prs_pipeline = prs_pipeline
        self.pathway_df = pathway_df
        self.dr_method = dr_method
        self.min_entity = min_entity

    def fit(self, X, y=None):
        self.preprocessor = self.prs_pipeline.fit(X)
        X_arr = self.preprocessor.transform(X)
        X = pd.DataFrame(X_arr, index=X.index, columns=X.columns)

        if self.dr_method == 'pca':
            self.model = sspa.sspa_SVD(self.pathway_df, min_entity=self.min_entity).fit(X)
        elif self.dr_method == 'kpca':
            self.model = sspa.sspa_KPCA(self.pathway_df, min_entity=self.min_entity).fit(X)

        transformed_df = self.model.transform(X)
        self.pathway_scores_ = transformed_df.abs().sum(axis=0).to_dict()

        return self

    def transform(self, X, y=None):
        X_arr = self.preprocessor.transform(X)
        X = pd.DataFrame(X_arr, index=X.index, columns=X.columns)
        transformed = self.model.transform(X)
        if transformed.shape[1] == 0:
            raise ValueError(f"[ERROR] No pathways passed min_entity={self.min_entity}. Try reducing it.")
        return transformed

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)
