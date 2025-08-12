import pandas as pd
import sspa



class PathwayHandler:
    """
    A class to handle pathway data and perform operations on it.

    Attributes:
        data (pd.DataFrame): A DataFrame containing the input data with entities as columns, samples as index.
            Should be preprcossed accordingly.
            The column names shuould match the entities in the pathways (same identifiers).
            The DataFrame should not contain any missing values.
            Index for sample id
            Intensities should be standard scaled.
        pathway_df (pd.DataFrame): A DataFrame containing pathway information. 
            Must have an index of pathway IDs and a column 'Pathway_name'.
        min_entity (int): Minimum number of entities required for a pathway to be considered. Default is 2.
        pathway_mx_dict (dict[str, pd.DataFrame]): A dictionary mapping pathway IDs to DataFrames 
            containing the subset of `data` corresponding to the pathway's entities.
        pathway_ids (list[str]): A list of pathway IDs that meet the `min_entity` threshold.
        mapping_entities (set[str]): A set of entities that are present in the pathways and the input data.
        pathway_coverage (dict[str, tuple[float, int, int]]): A dictionary mapping pathway IDs to a tuple:
            - Fraction of pathway entities covered by the input data.
            - Number of pathway entities present in the input data.
            - Total number of entities in the pathway.
        n_pathways (int): Total number of pathways that meet the `min_entity` threshold.
        n_mapping_entities (int): Total number of unique entities mapped across all pathways.
        id2name (dict[str, str]): A dictionary mapping pathway IDs to their names.

    Methods:
        _get_pathways() -> tuple[dict[str, pd.DataFrame], list[str], set[str], dict[str, tuple[float, int, int]]]:
            Extract pathways that contain at least `min_entity` metabolites from the input data.
        get_pathway_summary() -> pd.DataFrame:
            Returns a summary DataFrame of pathways with their coverage and entity counts.
    """
    def __init__(self, data: pd.DataFrame, pathway_df: pd.DataFrame, min_entity=2):
        self.data = data
        self.pathway_df = pathway_df
        self.min_entity = min_entity

        self.pathway_mx_dict, self.pathway_ids, self.mapping_entities, self.pathway_coverage = self._get_pathways()
        self.n_pathways = len(self.pathway_ids)
        self.n_mapping_entities = len(self.mapping_entities)
        self.id2name = {pathway_id: pathway_name for pathway_id, pathway_name in zip(pathway_df.index, pathway_df['Pathway_name'])}

    def _get_pathways(self):
        """Extract pathways that contain at least min_entity metabolites from the data."""
        pathways = sspa.utils.pathwaydf_to_dict(self.pathway_df)

        pathway_mx_dict = {
            pathway: self.data.loc[:, self.data.columns.intersection(compounds)]
            for pathway, compounds in pathways.items()
            if len(set(compounds) & set(self.data.columns)) >= self.min_entity
        }

        pathway_ids = list(pathway_mx_dict.keys())
        mapping_entities = set().union(*[df.columns for df in pathway_mx_dict.values()])

        pathway_coverage = {
            pathway: (
                len(mapping_entities.intersection(set(all_entities))) / len(all_entities),  
                len(mapping_entities.intersection(set(all_entities))), 
                len(set(all_entities)) 
            )
            for pathway, all_entities in pathways.items()
            if len(mapping_entities.intersection(set(all_entities))) >= self.min_entity
        }

        return pathway_mx_dict, pathway_ids, mapping_entities, pathway_coverage

    def get_pathway_summary(self) -> pd.DataFrame:
        """Returns a summary DataFrame of pathways with their coverage and entity counts."""
        summary_data = [
            {
                "pathway_id": pathway_id,
                "Pathway_Name": self.id2name.get(pathway_id, "Unknown"),
                "Coverage_Fraction": coverage[0],
                "Mapped_Entities": coverage[1],
                "Total_Entities": coverage[2],
            }
            for pathway_id, coverage in self.pathway_coverage.items()
        ]
        df = pd.DataFrame(summary_data)
        df.set_index("pathway_id", inplace=True)
        return df