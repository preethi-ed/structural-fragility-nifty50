"""Build networks from a correlation matrix.

  * threshold graph: edge if correlation > threshold (all stocks kept as nodes)
  * minimum spanning tree (MST) on the distance d_ij = sqrt(2 * (1 - rho_ij))
"""
import networkx as nx
import numpy as np

from src.utils.config import CORRELATION_THRESHOLD


def build_threshold_graph(corr, threshold=CORRELATION_THRESHOLD):
    """Edge wherever rho_ij > threshold. Every stock is a node, even with no edges
    (fixes last semester's bug that inflated density)."""
    G = nx.Graph()
    G.add_nodes_from(corr.columns)

    values = corr.values
    names = list(corr.columns)
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            rho = values[i, j]
            if rho > threshold:
                G.add_edge(names[i], names[j], weight=float(rho))
    return G


def build_mst(corr):
    """Minimum spanning tree on the correlation distance sqrt(2(1 - rho))."""
    dist = np.sqrt(np.clip(2.0 * (1.0 - corr.values), 0.0, None))
    names = list(corr.columns)

    G = nx.Graph()
    G.add_nodes_from(names)
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(names[i], names[j], weight=float(dist[i, j]),
                       rho=float(corr.values[i, j]))
    return nx.minimum_spanning_tree(G, weight="weight")


# Kept so last semester's notebook still runs
def build_market_graph(corr):
    return build_threshold_graph(corr, CORRELATION_THRESHOLD)