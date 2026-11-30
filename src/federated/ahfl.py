# -*- coding: utf-8 -*-
"""
ahfl.py – Adaptive Hierarchical Federated Learning (AHFL)
==========================================================

Full implementation of AHFL for the smart-home anomaly-detection project.

Architecture
------------
                     ┌─────────────┐
                     │  AHFLServer │  (global aggregator)
                     └──────┬──────┘
              ┌─────────────┼─────────────┐
        ┌─────┴────┐  ┌─────┴────┐  ┌────┴─────┐
        │ Cluster0 │  │ Cluster1 │  │ Cluster2 │  (edge-gateway clusters)
        └──┬──┬────┘  └──┬──┬────┘  └──┬──┬────┘
         C0a C0b        C1a C1b        C2a C2b    (device clients)

Workflow (one federation round)
--------------------------------
1.  Server broadcasts global weights to every Cluster.
2.  Each Cluster forwards weights to its Clients.
3.  Each Client trains locally (SGD step on its own data slice) and returns
    a weight *delta* (difference from the starting weights).
4.  Each Cluster aggregates its members' deltas with FedAvg and applies them
    to produce a cluster-level model; it then reports a single delta up.
5.  Server aggregates Cluster deltas, updates the global model, and the round
    ends.

Adaptive element
----------------
After each round the Server measures each Cluster's *contribution quality*
(cosine similarity between the cluster delta and the global delta).  Clusters
with higher quality get a larger weight in the next round's aggregation
(score-weighted FedAvg).

Dependencies
------------
Only ``numpy`` — already installed by ``ml/requirements.txt``.
"""

from __future__ import annotations

import copy
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two flat vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _weighted_average(vectors: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Weighted average of a list of equal-length vectors."""
    total = sum(weights)
    if total == 0:
        raise ValueError("Sum of weights is zero")
    result = np.zeros_like(vectors[0], dtype=float)
    for v, w in zip(vectors, weights):
        result += np.array(v, dtype=float) * (w / total)
    return result


# ---------------------------------------------------------------------------
# AHFLClient – device-level node
# ---------------------------------------------------------------------------

class AHFLClient:
    """Represents a single IoT device that trains locally.

    Parameters
    ----------
    client_id : str
        Unique identifier for this client.
    initial_weights : np.ndarray
        Starting model parameters (e.g. IsolationForest leaf scores or
        GRU weight matrices flattened to a 1-D array for the demo).
    learning_rate : float
        Step size for the simulated local SGD.
    local_epochs : int
        Number of local training iterations per federation round.
    """

    def __init__(
        self,
        client_id: str,
        initial_weights: np.ndarray,
        learning_rate: float = 0.01,
        local_epochs: int = 5,
    ):
        self.client_id = client_id
        self._weights = np.array(initial_weights, dtype=float)
        self.lr = learning_rate
        self.local_epochs = local_epochs
        self._round_start_weights: Optional[np.ndarray] = None
        self.data_size: int = 1          # updated by set_data_size()

    # ------------------------------------------------------------------
    def set_data_size(self, n: int) -> None:
        """Inform the aggregator how much local data this client has."""
        self.data_size = max(1, n)

    # ------------------------------------------------------------------
    def receive_weights(self, weights: np.ndarray) -> None:
        """Accept new weights from the cluster / server."""
        self._weights = np.array(weights, dtype=float)
        self._round_start_weights = self._weights.copy()
        logger.debug("[%s] Received new weights from cluster", self.client_id)

    # ------------------------------------------------------------------
    def local_train(self, data: Optional[np.ndarray] = None) -> None:
        """Simulate local training.

        In a real system ``data`` would be the local sensor readings used to
        compute a true gradient.  Here we approximate a gradient as the
        negative mean of the data (or random noise if no data is provided).

        Parameters
        ----------
        data : np.ndarray, optional
            Local training samples of shape ``(n_samples, weight_dim)``.
        """
        for epoch in range(self.local_epochs):
            if data is not None and data.ndim == 2:
                # Simulate a mean-squared-error gradient on local data
                grad = np.mean(data - self._weights, axis=0)
            else:
                # Fallback: small random noise mimicking stochastic gradient
                grad = np.random.normal(scale=0.01, size=self._weights.shape)
            self._weights += self.lr * grad
            logger.debug("[%s] epoch %d/%d done", self.client_id, epoch + 1, self.local_epochs)

    # ------------------------------------------------------------------
    def compute_delta(self) -> np.ndarray:
        """Return the weight *change* since the last round started."""
        if self._round_start_weights is None:
            raise RuntimeError("receive_weights() must be called before compute_delta()")
        return self._weights - self._round_start_weights

    # ------------------------------------------------------------------
    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()


# ---------------------------------------------------------------------------
# AHFLCluster – mid-tier aggregator (e.g. a Raspberry Pi gateway)
# ---------------------------------------------------------------------------

class AHFLCluster:
    """Aggregates updates from a group of ``AHFLClient`` objects.

    Parameters
    ----------
    cluster_id : str
        Unique name for this cluster.
    """

    def __init__(self, cluster_id: str):
        self.cluster_id = cluster_id
        self._clients: Dict[str, AHFLClient] = {}
        self._weights: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def add_client(self, client: AHFLClient) -> None:
        self._clients[client.client_id] = client
        logger.info("[Cluster %s] Registered client %s", self.cluster_id, client.client_id)

    def remove_client(self, client_id: str) -> None:
        self._clients.pop(client_id, None)

    # ------------------------------------------------------------------
    def broadcast_weights(self, weights: np.ndarray) -> None:
        """Push global/cluster weights to every client."""
        self._weights = np.array(weights, dtype=float)
        for client in self._clients.values():
            client.receive_weights(self._weights)

    # ------------------------------------------------------------------
    def collect_and_aggregate(self, local_data: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Train all clients locally, then FedAvg their deltas.

        Parameters
        ----------
        local_data : dict, optional
            Mapping ``{client_id: data_array}`` of local training samples.

        Returns
        -------
        np.ndarray
            Cluster-level delta (to be forwarded to the server).
        """
        if not self._clients:
            raise RuntimeError(f"Cluster {self.cluster_id} has no clients")

        deltas: List[np.ndarray] = []
        weights_for_avg: List[float] = []

        for cid, client in self._clients.items():
            data = (local_data or {}).get(cid, None)
            client.local_train(data)
            deltas.append(client.compute_delta())
            weights_for_avg.append(float(client.data_size))

        cluster_delta = _weighted_average(deltas, weights_for_avg)

        # Apply delta to the cluster's own copy of the weights
        if self._weights is not None:
            self._weights = self._weights + cluster_delta

        logger.info(
            "[Cluster %s] Aggregated %d clients | delta norm=%.4f",
            self.cluster_id,
            len(self._clients),
            float(np.linalg.norm(cluster_delta)),
        )
        return cluster_delta

    # ------------------------------------------------------------------
    @property
    def num_clients(self) -> int:
        return len(self._clients)

    @property
    def total_data_size(self) -> int:
        return sum(c.data_size for c in self._clients.values())


# ---------------------------------------------------------------------------
# AHFLServer – global aggregator with adaptive weighting
# ---------------------------------------------------------------------------

class AHFLServer:
    """Central server that coordinates all clusters and maintains the
    global model.

    Adaptive weighting
    ------------------
    After the first completed round, each cluster earns a *quality score*
    based on the cosine similarity of its delta to the global aggregated
    delta.  This score gates how much influence each cluster has in future
    rounds (higher quality → more weight).

    Parameters
    ----------
    initial_weights : np.ndarray
        Initial global model parameters.
    min_cluster_quality : float
        Clusters whose quality score falls below this threshold are excluded
        from the next aggregation round.
    """

    def __init__(
        self,
        initial_weights: np.ndarray,
        min_cluster_quality: float = 0.0,
    ):
        self._global_weights = np.array(initial_weights, dtype=float)
        self._clusters: Dict[str, AHFLCluster] = {}
        self._quality_scores: Dict[str, float] = {}
        self.min_cluster_quality = min_cluster_quality
        self.round_number = 0
        self.history: List[Dict] = []   # log of each round

    # ------------------------------------------------------------------
    def register_cluster(self, cluster: AHFLCluster) -> None:
        self._clusters[cluster.cluster_id] = cluster
        self._quality_scores[cluster.cluster_id] = 1.0   # default = full weight
        logger.info("[Server] Registered cluster %s", cluster.cluster_id)

    def deregister_cluster(self, cluster_id: str) -> None:
        self._clusters.pop(cluster_id, None)
        self._quality_scores.pop(cluster_id, None)

    # ------------------------------------------------------------------
    def _eligible_clusters(self) -> List[AHFLCluster]:
        """Return clusters that meet the minimum quality threshold."""
        return [
            c for cid, c in self._clusters.items()
            if self._quality_scores.get(cid, 1.0) >= self.min_cluster_quality
        ]

    # ------------------------------------------------------------------
    def run_round(self, local_data: Optional[Dict[str, Dict[str, np.ndarray]]] = None) -> np.ndarray:
        """Execute one complete federation round.

        Parameters
        ----------
        local_data : dict, optional
            Nested mapping ``{cluster_id: {client_id: data_array}}``.

        Returns
        -------
        np.ndarray
            Updated global model weights.
        """
        self.round_number += 1
        logger.info("===== AHFL Round %d =====", self.round_number)

        eligible = self._eligible_clusters()
        if not eligible:
            raise RuntimeError("No eligible clusters for this round")

        # 1. Broadcast global weights to all eligible clusters
        for cluster in eligible:
            cluster.broadcast_weights(self._global_weights)

        # 2. Each cluster collects + aggregates its clients' updates
        cluster_deltas: Dict[str, np.ndarray] = {}
        cluster_data_sizes: Dict[str, int] = {}
        for cluster in eligible:
            cdata = (local_data or {}).get(cluster.cluster_id, None)
            delta = cluster.collect_and_aggregate(cdata)
            cluster_deltas[cluster.cluster_id] = delta
            cluster_data_sizes[cluster.cluster_id] = cluster.total_data_size

        # 3. Server aggregates cluster deltas with adaptive quality weights
        agg_weights = {
            cid: self._quality_scores[cid] * cluster_data_sizes[cid]
            for cid in cluster_deltas
        }
        global_delta = _weighted_average(
            list(cluster_deltas.values()),
            list(agg_weights.values()),
        )
        self._global_weights = self._global_weights + global_delta

        # 4. Update quality scores for each cluster
        for cid, delta in cluster_deltas.items():
            sim = _cosine_similarity(delta, global_delta)
            # Smooth update: 70 % old + 30 % new similarity
            old_score = self._quality_scores.get(cid, 1.0)
            self._quality_scores[cid] = round(0.7 * old_score + 0.3 * sim, 4)

        # 5. Log the round
        record = {
            "round": self.round_number,
            "global_delta_norm": float(np.linalg.norm(global_delta)),
            "quality_scores": dict(self._quality_scores),
        }
        self.history.append(record)
        logger.info(
            "[Server] Round %d done | global_delta_norm=%.4f | quality=%s",
            self.round_number,
            record["global_delta_norm"],
            record["quality_scores"],
        )

        return self._global_weights.copy()

    # ------------------------------------------------------------------
    @property
    def global_weights(self) -> np.ndarray:
        return self._global_weights.copy()

    def quality_report(self) -> Dict[str, float]:
        return dict(self._quality_scores)


# ---------------------------------------------------------------------------
# Self-contained demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DIM = 8          # weight-vector size (small for demo)
    N_CLIENTS = 2    # clients per cluster
    N_ROUNDS = 3

    # Global model starts at zeros
    init_w = np.zeros(DIM)
    server = AHFLServer(initial_weights=init_w, min_cluster_quality=0.0)

    # Build 2 clusters, each with N_CLIENTS devices
    for ci in range(2):
        cluster = AHFLCluster(cluster_id=f"cluster_{ci}")
        for di in range(N_CLIENTS):
            cid = f"c{ci}_d{di}"
            client = AHFLClient(
                client_id=cid,
                initial_weights=np.random.randn(DIM) * 0.1,
                learning_rate=0.05,
                local_epochs=3,
            )
            client.set_data_size(np.random.randint(50, 200))
            cluster.add_client(client)
        server.register_cluster(cluster)

    # Run N_ROUNDS rounds
    for r in range(N_ROUNDS):
        global_w = server.run_round()
        print(f"\n[Round {r+1}] Global weights: {global_w}")
        print(f"  Quality scores: {server.quality_report()}")

    print("\nTraining history (norms):")
    for h in server.history:
        print(f"  Round {h['round']}: delta_norm={h['global_delta_norm']:.4f}")
