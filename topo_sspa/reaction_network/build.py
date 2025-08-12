import os
import libsbml
import itertools
import networkx as nx
import pickle
from collections import defaultdict
from tqdm import tqdm

def get_annotations(element):
    annotations = []
    cv_terms = element.getCVTerms()
    if cv_terms is not None:
        for cv_term in cv_terms:
            for j in range(cv_term.getNumResources()):
                annotations.append(cv_term.getResourceURI(j))
    return annotations

def extract_chebi_network(sbml_path, side_compounds):
    reader = libsbml.SBMLReader()
    document = reader.readSBML(sbml_path)
    model = document.getModel()

    species2chebi = {}
    for species in model.getListOfSpecies():
        species2chebi[species.getId()] = [
            uri.split('/CHEBI:')[1] for uri in get_annotations(species) if '/CHEBI:' in uri
        ]

    G = nx.Graph()
    for reaction in model.getListOfReactions():
        reactants = [species2chebi[r.getSpecies()] for r in reaction.getListOfReactants()]
        reactants = list(itertools.chain.from_iterable(reactants))

        products = [species2chebi[p.getSpecies()] for p in reaction.getListOfProducts()]
        products = list(itertools.chain.from_iterable(products))

        edges = itertools.product(reactants, products)
        edges = [(a, b) for (a, b) in edges if a not in side_compounds and b not in side_compounds]
        G.add_edges_from(edges)
    
    G.remove_edges_from(nx.selfloop_edges(G))
    return G, set(G.nodes)

def build_combined_network(sbml_dir, side_compounds_path, output_path):
    with open(side_compounds_path, 'r') as f:
        side_compounds = set([line.strip() for line in f if line.strip()])
    
    combined_graph = nx.Graph()
    chebi_to_pathways = defaultdict(set)

    sbml_files = [fname for fname in os.listdir(sbml_dir) if fname.endswith('.sbml')]
    
    for fname in tqdm(sbml_files, desc="Processing SBML files"):
        pathway_id = fname.replace('.sbml', '')
        sbml_path = os.path.join(sbml_dir, fname)
        G, chebis = extract_chebi_network(sbml_path, side_compounds)
        
        combined_graph = nx.compose(combined_graph, G)
        for chebi in chebis:
            chebi_to_pathways[chebi].add(pathway_id)

    with open(output_path, 'wb') as f:
        pickle.dump({
            'combined_graph': combined_graph,
            'chebi_to_pathways': dict(chebi_to_pathways)
        }, f)


if __name__ == '__main__':
    sbml_dir = '/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/pathway_directory' 
    side_compounds_path = '/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/chebis_side_compounds.txt' 
    output_path = '/Users/finnkane/Desktop/topo_sspa_finn/reaction_network/combined_network.pkl'
    build_combined_network(sbml_dir, side_compounds_path, output_path)
