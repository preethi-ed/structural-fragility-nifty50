import networkx as nx
import numpy as np
import pandas as pd




def calculate_metrics(
        G,
        corr
):

    density=nx.density(G)

    clustering=nx.average_clustering(G)

    centrality=nx.degree_centrality(G)

    eig=np.linalg.eigvals(
        corr.values
    )

    largest=max(eig)

    centrality_df=pd.DataFrame({

        'Stock':
        centrality.keys(),

        'Centrality':
        centrality.values()

    })

    return {

        'density':
        density,

        'clustering':
        clustering,

        'largest_eigenvalue':
        largest,

        'centrality':
        centrality,

        'centrality_df':
        centrality_df

    }