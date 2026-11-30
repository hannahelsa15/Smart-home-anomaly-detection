# Session 6 Implementation Log
## Federated Learning and FedAvg for Smart Home Network Anomaly Detection

### 1. Objective

The objective of Session 6 was to implement a Federated Learning experiment for binary network anomaly detection. The experiment simulates multiple clients training a shared model locally and contributing their model parameters to a central server through Federated Averaging (FedAvg).

The experiment uses three simulated clients and a label-skewed Non-IID data distribution. The objective is to evaluate whether collaborative training with local client updates and server-side aggregation can produce an effective anomaly-detection model.

### 2. Implementation Scope

The Session 6 implementation includes:

- Three simulated federated clients.
- Label-skewed Non-IID data partitioning using a Dirichlet distribution.
- Binary logistic regression as the local model.
- Local model training at each client.
- Sample-count-weighted Federated Averaging at the server.
- Twenty communication rounds.
- Validation-based model selection.
- Final evaluation on a held-out test set.
- Saving the trained model and experiment results.

The implementation is maintained separately under:

`experiments/session6_federated/`

### 3. Dataset

The experiment uses the prepared feature matrices available in `data/splits`.

| Dataset split | Records | Features |
|---|---:|---:|
| Training | 147,729 | 23 |
| Validation | 31,657 | 23 |
| Testing | 31,657 | 23 |

The binary label mapping is:

- Class 0: Normal
- Class 1: Attack

Training-label distribution:

| Class | Records |
|---|---:|
| Normal (0) | 35,000 |
| Attack (1) | 112,729 |
| Total | 147,729 |

The validation and test sets were kept separate from client training. Validation data was used for model selection, while the test set was used for final evaluation after training.

**Preprocessing limitation:** The experiment uses existing prepared feature arrays whose upstream preprocessing was performed before this experiment. Additional standardization in the Session 6 script was fitted using the training data only and then applied to validation and test data. Therefore, the additional standardization is training-only, but the complete upstream preprocessing pipeline should not be described as entirely leakage-free.

### 4. Federated Client Partitioning

The training records were distributed among three simulated clients using a Dirichlet label-skew Non-IID partitioning strategy with alpha = 0.5.

The resulting client distributions were:

| Client | Total records | Normal records | Attack records | Normal fraction | Attack fraction |
|---|---:|---:|---:|---:|---:|
| Client 1 | 45,463 | 25,419 | 20,044 | 55.91% | 44.09% |
| Client 2 | 94,350 | 7,827 | 86,523 | 8.30% | 91.70% |
| Client 3 | 7,916 | 1,754 | 6,162 | 22.16% | 77.84% |
| **Total** | **147,729** | **35,000** | **112,729** | | |

The class distributions differ across clients. This demonstrates the intended label-skew Non-IID setting rather than an identical class distribution at every client.

### 5. Local Training and Federated Averaging

Binary logistic regression was used as the model for the federated experiment.

The main experiment configuration was:

| Parameter | Value |
|---|---|
| Number of clients | 3 |
| Partition strategy | Dirichlet label-skew Non-IID |
| Dirichlet alpha | 0.5 |
| Communication rounds | 20 |
| Local epochs per round | 2 |
| Batch size | 1,024 |
| Learning rate | 0.05 |
| L2 regularization strength | 0.0001 |
| Random seed | 42 |
| Decision threshold | 0.5 |
| Validation metric for selection | F1-score |

During each communication round:

1. The current global model parameters were made available to the clients.
2. Each client trained the logistic-regression model locally using its own training partition.
3. Each client returned its updated model parameters.
4. The central aggregation step combined the client parameters using sample-count-weighted Federated Averaging.
5. The updated global model was evaluated using the validation set.
6. Validation metrics were recorded in the round-history file.

The best checkpoint was selected using validation F1-score, with validation accuracy used as a tie-breaker.

### 6. Training Progress

All 20 communication rounds completed successfully.

| Round | Validation accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 94.48% | 96.42% |
| 2 | 95.49% | 97.10% |
| 3 | 95.70% | 97.24% |
| 16 | 97.61% | 98.45% |
| 17 | 97.61% | 98.45% |
| 18 | 97.62% | 98.46% |
| 19 | 97.63% | 98.46% |
| 20 | 97.63% | 98.46% |

The best validation F1-score was 0.9846412533 (98.46%) in Round 20.

The complete metrics for all communication rounds are stored in:

`experiments/session6_federated/results/round_history.csv`

### 7. Final Test Evaluation

After training and validation-based model selection, the selected model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 97.62% |
| Precision | 97.55% |
| Recall | 99.37% |
| F1-score | 98.45% |
| ROC-AUC | 99.08% |

Confusion matrix:

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| Actual Normal | 6,897 | 603 |
| Actual Attack | 152 | 24,005 |

Interpretation:

- 6,897 normal records were correctly classified.
- 24,005 attack records were correctly classified.
- 603 normal records were incorrectly classified as attacks.
- 152 attack records were incorrectly classified as normal.

The experiment achieved high recall, indicating that most attack records in this test set were detected. The false-positive and false-negative counts should also be considered when interpreting the results.

These results describe this experiment and its held-out test split. They do not establish that the model will achieve the same performance on every smart-home network or on unseen deployment environments.

### 8. Generated Artifacts

The implementation and results are stored under:

`experiments/session6_federated/`

Important implementation files:

- `config.json` — experiment configuration.
- `data_partitioner.py` — Non-IID client partitioning.
- `fedavg.py` — sample-count-weighted Federated Averaging.
- `federated_logistic.py` — local training, aggregation, validation, and final evaluation.

Generated result files:

- `results/client_distribution.json` — client sample and class distributions.
- `results/preprocessing_parameters.npz` — additional training-set standardization parameters.
- `results/round_history.csv` — validation metrics for all 20 rounds.
- `results/federated_model.npz` — selected federated model parameters.
- `results/final_evaluation.json` — final test metrics and experiment notes.
- `results/run_metadata.json` — experiment metadata.

### 9. Privacy and Experimental Limitations

Federated Learning keeps the local training process distributed across simulated clients and aggregates model parameters centrally. However, Federated Learning alone does not provide a formal differential privacy guarantee.

This experiment should not be described as differentially private federated learning. No formal privacy guarantee for the client updates or aggregated model is claimed.

The clients are simulated using partitions of an existing dataset; they are not independent physical smart-home installations. The experiment therefore evaluates the federated training and aggregation procedure in a simulated multi-client setting.

The inherited upstream preprocessing limitation described in Section 3 must also be considered when interpreting the experiment.

### 10. Conclusion

Session 6 successfully implemented a three-client Federated Learning experiment using label-skewed Non-IID data partitioning, local binary logistic-regression training, and sample-count-weighted FedAvg.

All 20 communication rounds completed. The best validation F1-score was 98.46%, and the final held-out test evaluation achieved 97.62% accuracy, 98.45% F1-score, and 99.08% ROC-AUC.

The experiment demonstrates a working simulated federated training and aggregation pipeline for network anomaly detection. Its results are specific to the prepared dataset and experimental setup, subject to the stated preprocessing and privacy limitations.

**Session 6 status: Implementation and experiment completed.**
