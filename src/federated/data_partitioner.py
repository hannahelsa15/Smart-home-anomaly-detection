"""
data_partitioner.py
===================
Dataset partitioning utility for Federated Learning in smart home environments.

Smart homes have heterogeneous (Non-IID) device distributions:
  • Client 1: High-volume streaming (smart cameras, video doorbells).
  • Client 2: Periodic sensor bursts (smart thermostats, environmental monitors).
  • Client 3: Mixed automation hubs (smart lights, smart plugs, voice assistants).

This module partitions the preprocessed training sequences across K simulated
smart home edge clients to mirror real-world federated deployments.

Author: Auto-generated for Final Year Project
"""

import logging
from typing import Dict, List, Tuple
import numpy as np

logger = logging.getLogger(__name__)


def partition_dataset_for_clients(
    X_train_seq: np.ndarray,
    num_clients: int = 3,
    partition_type: str = "heterogeneous",
    alpha: float = 0.5,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Partitions training sequences across multiple simulated smart home edge clients.

    Parameters
    ----------
    X_train_seq    : Normal training sequences (n_samples, seq_len, n_features).
    num_clients    : Number of federated clients (default: 3 smart homes).
    partition_type : 'iid' (uniform random) or 'heterogeneous' (Dirichlet Non-IID).
    alpha          : Concentration parameter for Dirichlet distribution
                     (lower alpha = higher heterogeneity across homes).
    seed           : Random seed for reproducibility.

    Returns
    -------
    List of numpy arrays, where index i contains the training sequences for client i.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(X_train_seq)

    if partition_type == "iid":
        # Uniform random partition
        shuffled_indices = rng.permutation(n_samples)
        client_splits = np.array_split(shuffled_indices, num_clients)
        client_data = [X_train_seq[split] for split in client_splits]

    elif partition_type == "heterogeneous":
        # Dirichlet distribution simulates varying smart home traffic densities
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Ensure minimum samples per client
        proportions = np.maximum(proportions, 0.15)
        proportions /= proportions.sum()

        split_points = (np.cumsum(proportions)[:-1] * n_samples).astype(int)
        indices = rng.permutation(n_samples)
        client_splits = np.split(indices, split_points)
        client_data = [X_train_seq[split] for split in client_splits]

    else:
        raise ValueError(f"Unknown partition type: {partition_type}")

    for idx, data in enumerate(client_data):
        logger.info(
            "Client %d (Smart Home %d) allocated: %d sequences (%.1f%% of total)",
            idx + 1, idx + 1, len(data), (len(data) / n_samples) * 100
        )

    return client_data
