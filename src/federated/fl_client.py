"""
fl_client.py
============
Federated Learning Client for Smart Home Edge Gateways.

Role
----
Each simulated smart home edge client:
  1. Holds private local network traffic sequences (does NOT share them).
  2. Receives global GRU Autoencoder weights from the FL coordinator/server.
  3. Trains the model locally on normal household device traffic.
  4. (Optional) Applies Differential Privacy (DP-SGD) during local training.
  5. Sends ONLY model weight updates (parameters) back to the server.

Supports both:
  - Official Flower (flwr.client.NumPyClient) interface
  - Native standalone Python federated execution

Author: Auto-generated for Final Year Project
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

# Make src/ importable
from src.models.gru_autoencoder import GRUAutoencoder

logger = logging.getLogger(__name__)

# Check if Flower is available
try:
    import flwr as fl
    FLWR_AVAILABLE = True
except ImportError:
    FLWR_AVAILABLE = False
    # Fallback dummy class if flwr is not yet installed
    class _DummyClient:
        pass
    fl = type("fl", (), {"client": type("client", (), {"NumPyClient": _DummyClient})})


class SmartHomeFLClient(fl.client.NumPyClient):
    """
    Smart Home Federated Edge Client.
    Trains local GRU Autoencoder on local private traffic flows.
    """

    def __init__(
        self,
        client_id: int,
        train_data: np.ndarray,
        val_data: Optional[np.ndarray] = None,
        seq_len: int = 10,
        n_features: int = 12,
        encoding_dim: int = 16,
        hidden_units: Optional[List[int]] = None,
        local_epochs: int = 2,
        batch_size: int = 32,
        use_dp: bool = False,
        dp_noise_multiplier: float = 1.1,
        dp_l2_clip: float = 1.0,
    ):
        self.client_id = client_id
        self.train_data = train_data
        self.val_data = val_data
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.use_dp = use_dp
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_l2_clip = dp_l2_clip

        # Build local model instance
        self.ae = GRUAutoencoder(
            seq_len=seq_len,
            n_features=n_features,
            encoding_dim=encoding_dim,
            hidden_units=hidden_units or [64, 32],
            dropout_rate=0.1,
        )
        self.ae.build_model()

    # ─────────────────────────────────────────────────────────────
    # Flower NumPyClient Interface
    # ─────────────────────────────────────────────────────────────

    def get_parameters(self, config: Optional[Dict[str, str]] = None) -> List[np.ndarray]:
        """Returns the current local model weights as a list of NumPy arrays."""
        return self.ae.model.get_weights()

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Updates the local model with aggregated global weights."""
        self.ae.model.set_weights(parameters)

    def fit(
        self, parameters: List[np.ndarray], config: Optional[Dict[str, str]] = None
    ) -> Tuple[List[np.ndarray], int, Dict[str, float]]:
        """
        Trains the local model on the client's private dataset.

        Returns
        -------
        (updated_parameters, num_samples, metrics_dict)
        """
        self.set_parameters(parameters)
        n_samples = len(self.train_data)

        epochs = int(config.get("local_epochs", self.local_epochs)) if config else self.local_epochs
        batch_size = int(config.get("batch_size", self.batch_size)) if config else self.batch_size

        if self.use_dp:
            # Train with Differential Privacy (DP-SGD)
            from src.privacy.dp_training import DPSGDAutoencoderTrainer
            trainer = DPSGDAutoencoderTrainer(
                model=self.ae.model,
                learning_rate=1e-3,
                l2_norm_clip=self.dp_l2_clip,
                noise_multiplier=self.dp_noise_multiplier,
            )
            history = trainer.fit_dp(
                X_train_seq=self.train_data,
                epochs=epochs,
                batch_size=batch_size,
                verbose=False,
            )
            final_loss = float(history["loss"][-1]) if history["loss"] else 0.0
            eps = float(history["epsilon"][-1]) if history["epsilon"] else 0.0
            metrics = {"loss": final_loss, "epsilon": eps}
        else:
            # Standard local training on normal traffic
            history = self.ae.fit(
                X_train_seq=self.train_data,
                X_val_seq=self.val_data,
                epochs=epochs,
                batch_size=batch_size,
                patience=3,
            )
            final_loss = float(history["loss"][-1]) if "loss" in history and history["loss"] else 0.0
            metrics = {"loss": final_loss}

        logger.info(
            "Client %d completed %d local epochs | Loss: %.5f",
            self.client_id, epochs, metrics["loss"]
        )

        return self.get_parameters(), n_samples, metrics

    def evaluate(
        self, parameters: List[np.ndarray], config: Optional[Dict[str, str]] = None
    ) -> Tuple[float, int, Dict[str, float]]:
        """
        Evaluates the global model parameters on the client's validation data.
        """
        self.set_parameters(parameters)
        eval_data = self.val_data if self.val_data is not None else self.train_data[:100]
        n_samples = len(eval_data)

        # Compute reconstruction error (MSE)
        re_errors = self.ae.reconstruction_errors(eval_data)
        mean_re = float(np.mean(re_errors))

        return mean_re, n_samples, {"mean_reconstruction_error": mean_re}
