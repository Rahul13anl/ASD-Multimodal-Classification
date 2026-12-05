"""
==========================================================
create_graph.py

Convert Connectivity Matrix -> Graph

Output:
    PyTorch Geometric Data object

Nodes:
    Brain ROIs

Edges:
    Functional connectivity

==========================================================
"""

import os
import numpy as np
import torch

from torch_geometric.data import Data

from config import FMRI_DIR

##########################################################


class GraphCreator:

    def __init__(
            self,
            threshold=0.30
    ):

        self.threshold = threshold

    ######################################################

    def load_matrix(
            self,
            matrix_path
    ):

        return np.load(matrix_path)

    ######################################################

    def build_graph(
            self,
            matrix
    ):

        """
        matrix shape:

        [116,116]
        """

        num_nodes = matrix.shape[0]

        ##################################################
        # Node Features
        ##################################################

        x = torch.tensor(
            matrix,
            dtype=torch.float
        )

        ##################################################
        # Edges
        ##################################################

        edge_index = []
        edge_attr = []

        for i in range(num_nodes):

            for j in range(num_nodes):

                if i == j:
                    continue

                weight = matrix[i, j]

                if abs(weight) >= self.threshold:

                    edge_index.append([i, j])

                    edge_attr.append(weight)

        ##################################################

        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long
        ).t().contiguous()

        edge_attr = torch.tensor(
            edge_attr,
            dtype=torch.float
        )

        ##################################################

        graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr
        )

        return graph

    ######################################################

    def save_graph(
            self,
            graph,
            save_path
    ):

        torch.save(
            graph,
            save_path
        )

    ######################################################

    def process_subject(
            self,
            matrix_path,
            save_path
    ):

        matrix = self.load_matrix(
            matrix_path
        )

        graph = self.build_graph(
            matrix
        )

        self.save_graph(
            graph,
            save_path
        )

    ######################################################

    def process_directory(
            self,
            matrix_dir,
            output_dir
    ):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        files = sorted(
            os.listdir(matrix_dir)
        )

        for file in files:

            if not file.endswith(".npy"):
                continue

            print(f"Creating graph: {file}")

            matrix_path = os.path.join(
                matrix_dir,
                file
            )

            graph_name = (
                os.path.splitext(file)[0]
                + ".pt"
            )

            save_path = os.path.join(
                output_dir,
                graph_name
            )

            self.process_subject(
                matrix_path,
                save_path
            )

        print("\nGraph generation complete.")

##########################################################

if __name__ == "__main__":

    MATRIX_DIR = os.path.join(
        FMRI_DIR,
        "connectivity_matrices"
    )

    GRAPH_DIR = os.path.join(
        FMRI_DIR,
        "graphs"
    )

    creator = GraphCreator(
        threshold=0.30
    )

    creator.process_directory(
        MATRIX_DIR,
        GRAPH_DIR
    )