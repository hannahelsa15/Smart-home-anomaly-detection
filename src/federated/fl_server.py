"""
fl_server.py
============
Federated Learning Aggregation Server & Strategy for Smart Home IoT.

Role
----
The central coordinator (running on the Gateway / Raspberry Pi cluster):
  1. Distributes current global GRU Autoencoder weights to participating smart homes.
  2. Collects local weight updates (parameters) from each client.
  3. Aggregates updates using Federated Averaging (FedAvg):
       w_{t+1} = ∑ (n_k / N) · w_{t+1}^k
  4. Evaluates the new global model on a held-out global validation set.
  5. Determines convergence and exports the final global model.

Author: Auto-generated for Final Year Project
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)


def federated_averaging(
    client_weights_and_counts: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """
    Computes weighted Federated Averaging (FedAvg) over client parameter updates.

    Parameters
    ----------
    client_weights_and_counts : List of tuples: [(weights_client_1, n_samples_1), ...]

    Returns
    -------
    aggregated_weights : List of aggregated NumPy weight tensors.
    """
    total_samples = sum(count for _, count in client_weights_and_counts)
    if total_samples == 0:
        raise ValueError("Total sample count across clients is zero.")

    # Initialize accumulator with zeros shaped like the first client's weights
    first_client_weights = client_weights_and_counts[0][0]
    aggregated = [np.zeros_like(w, dtype=np.float64) for w in first_client_weights]

    for weights, count in client_weights_and_counts:
        weight_factor = count / float(total_samples)
        for i, layer_w in enumerate(weights):
            aggregated[i] += layer_w.astype(np.float64) * weight_factor

    # Cast back to original float32
    return [w.astype(np.float32) for w in aggregated]


# ─────────────────────────────────────────────────────────────────────────────
# Flower Custom Strategy Integration
# ─────────────────────────────────────────────────────────────────────────────

try:
    import flwr as fl
    from flwr.server.strategy import FedAvg

    class SmartHomeFedAvgStrategy(FedAvg):
        """
        Custom Flower FedAvg strategy with round metrics logging.
        """

        def __init__(self, evaluate_fn=None, **kwargs):
            super().__init__(evaluate_fn=evaluate_fn, **kwargs)
            self.round_history = []

        def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
            failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes], BaseException]],
        ) -> Tuple[Optional[fl.common.Parameters], Dict[str, fl.common.Scalar]]:
            """Aggregates model updates and logs participating smart home nodes."""
            if not results:
                return None, {}

            logger.info("--- FL Round %d: Aggregating updates from %d clients ---", server_round, len(results))

            # Call parent FedAvg aggregation
            parameters_aggregated, metrics_aggregated = super().aggregate_fit(
                server_round, results, failures
            )

            return parameters_aggregated, metrics_aggregated

except ImportError:
    SmartHomeFedAvgStrategy = None
