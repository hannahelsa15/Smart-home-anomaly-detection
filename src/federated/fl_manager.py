"""
fl_manager.py
=============
Federated Learning Simulation Manager and Orchestrator.

Coordinates multi-client collaborative training:
  1. Partitions data into distinct smart home edge profiles.
  2. Spawns client instances (SmartHomeFLClient).
  3. Executes federated rounds (Local Training -> FedAvg Aggregation -> Evaluation).
  4. Exports the final global GRU Autoencoder model for edge deployment.

Author: Auto-generated for Final Year Project
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np

from src.models.gru_autoencoder import GRUAutoencoder
from src.federated.data_partitioner import partition_dataset_for_clients
from src.federated.fl_client import SmartHomeFLClient
from src.federated.fl_server import federated_averaging

logger = logging.getLogger(__name__)


class FederatedLearningOrchestrator:
    """
    Runs multi-round Federated Learning across simulated smart homes.
    """

    def __init__(
        self,
        num_clients: int = 3,
        seq_len: int = 10,
        n_features: int = 12,
        encoding_dim: int = 16,
        hidden_units: Optional[List[int]] = None,
        use_dp: bool = False,
        dp_noise_multiplier: float = 1.1,
        dp_l2_clip: float = 1.0,
    ):
        self.num_clients = num_clients
        self.seq_len = seq_len
        self.n_features = n_features
        self.encoding_dim = encoding_dim
        self.hidden_units = hidden_units or [64, 32]
        self.use_dp = use_dp
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_l2_clip = dp_l2_clip

        # Initialize global model
        self.global_ae = GRUAutoencoder(
            seq_len=seq_len,
            n_features=n_features,
            encoding_dim=encoding_dim,
            hidden_units=self.hidden_units,
            dropout_rate=0.1,
        )
        self.global_ae.build_model()
        self.global_weights = self.global_ae.model.get_weights()

        self.history = {
            "rounds": [],
            "global_loss": [],
            "client_losses": [],
            "round_duration_sec": [],
        }

    def run_simulation(
        self,
        X_train_seq: np.ndarray,
        X_test_seq: np.ndarray,
        y_test_seq: np.ndarray,
        num_rounds: int = 5,
        local_epochs: int = 2,
        batch_size: int = 32,
        output_dir: Union[str, Path] = "ml/models",
    ) -> Dict[str, list]:
        """
        Executes the Federated Learning training loop across smart home nodes.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 65)
        logger.info("   Federated Learning Simulation — Smart Home Network")
        logger.info("=" * 65)
        logger.info("Number of Clients (Homes) : %d", self.num_clients)
        logger.info("Communication Rounds      : %d", num_rounds)
        logger.info("Local Epochs per Round    : %d", local_epochs)
        logger.info("Batch Size                : %d", batch_size)
        logger.info("Differential Privacy (DP) : %s", "Enabled (DP-FL)" if self.use_dp else "Disabled")
        logger.info("-" * 65)

        # 1. Partition data across clients (heterogeneous Non-IID traffic profiles)
        client_datasets = partition_dataset_for_clients(
            X_train_seq,
            num_clients=self.num_clients,
            partition_type="heterogeneous",
        )

        # 2. Instantiate smart home clients
        clients = [
            SmartHomeFLClient(
                client_id=i + 1,
                train_data=client_datasets[i],
                val_data=X_test_seq[:200],  # Local validation split
                seq_len=self.seq_len,
                n_features=self.n_features,
                encoding_dim=self.encoding_dim,
                hidden_units=self.hidden_units,
                local_epochs=local_epochs,
                batch_size=batch_size,
                use_dp=self.use_dp,
                dp_noise_multiplier=self.dp_noise_multiplier,
                dp_l2_clip=self.dp_l2_clip,
            )
            for i in range(self.num_clients)
        ]

        # 3. Federated Communication Rounds
        for round_idx in range(1, num_rounds + 1):
            t0 = time.perf_counter()
            print(f"\n>>> [FL Round {round_idx}/{num_rounds}] Distributing global model to {self.num_clients} smart homes...")

            client_updates = []
            client_round_losses = []

            # Client local training phase
            for client in clients:
                updated_weights, num_samples, metrics = client.fit(
                    parameters=self.global_weights,
                    config={"local_epochs": str(local_epochs), "batch_size": str(batch_size)},
                )
                client_updates.append((updated_weights, num_samples))
                client_round_losses.append(metrics.get("loss", 0.0))

            # Server aggregation phase (FedAvg)
            print(f"    Aggregating client weights via FedAvg...")
            self.global_weights = federated_averaging(client_updates)
            self.global_ae.model.set_weights(self.global_weights)

            # Global evaluation phase on held-out test data
            global_re = self.global_ae.reconstruction_errors(X_test_seq)
            mean_global_loss = float(np.mean(global_re))
            elapsed = time.perf_counter() - t0

            self.history["rounds"].append(round_idx)
            self.history["global_loss"].append(round(mean_global_loss, 5))
            self.history["client_losses"].append([round(l, 5) for l in client_round_losses])
            self.history["round_duration_sec"].append(round(elapsed, 2))

            print(
                f"    [Round {round_idx} Complete] Global Test RE: {mean_global_loss:.5f} | "
                f"Client Losses: {client_round_losses} | Time: {elapsed:.2f}s"
            )

        # 4. Compute Anomaly Threshold on the converged Global Model
        logger.info("\nCalibrating global anomaly threshold on aggregated representations...")
        self.global_ae._compute_threshold(X_train_seq[:2000])
        self.global_ae._fitted = True

        # 5. Evaluate final detection metrics
        eval_results = self.global_ae.evaluate(X_test_seq, y_test_seq, verbose=True)

        # 6. Save final models & metadata
        global_model_path = output_dir / "gru_autoencoder_federated.keras"
        meta_path = output_dir / "gru_federated_meta.json"
        self.global_ae.save(global_model_path, meta_path)

        # Save history log
        history_path = output_dir.parent / "logs" / "fl_training_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w") as f:
            json.dump({
                "federated_history": self.history,
                "final_evaluation": eval_results,
                "config": {
                    "num_clients": self.num_clients,
                    "num_rounds": num_rounds,
                    "local_epochs": local_epochs,
                    "use_dp": self.use_dp,
                }
            }, f, indent=2)

        print("\n" + "=" * 65)
        print("   Federated Learning Simulation Complete!")
        print(f"   Aggregated Global Model : {global_model_path}")
        print(f"   Final Test F1-Score     : {eval_results['f1_score']:.4f}")
        print(f"   Reconstruction Threshold: {self.global_ae.threshold_:.6f}")
        print(f"   Training Log Saved      : {history_path}")
        print("=" * 65 + "\n")

        return self.history
