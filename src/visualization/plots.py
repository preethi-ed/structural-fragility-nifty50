import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import os


def get_project_root():

    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../../"
        )
    )


def plot_heatmap(corr):

    base_path = get_project_root()

    figure_dir = os.path.join(
        base_path,
        "figures"
    )

    os.makedirs(
        figure_dir,
        exist_ok=True
    )

    plt.figure(
        figsize=(12,8)
    )

    sns.heatmap(
        corr
    )

    plt.title(
        "Financial Asset Correlation Matrix"
    )

    plt.savefig(
        os.path.join(
            figure_dir,
            "heatmap.png"
        )
    )

    plt.show()



def plot_network(G):

    base_path = get_project_root()

    figure_dir = os.path.join(
        base_path,
        "figures"
    )

    os.makedirs(
        figure_dir,
        exist_ok=True
    )

    plt.figure(
        figsize=(12,8)
    )

    pos = nx.spring_layout(
        G,
        seed=42
    )

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=3000
    )

    plt.title(
        "Financial Market Network"
    )

    plt.savefig(
        os.path.join(
            figure_dir,
            "network.png"
        )
    )

    plt.show()