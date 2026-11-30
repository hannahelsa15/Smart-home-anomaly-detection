# Session 6 Evidence Record
## Federated Learning and FedAvg

### Session Information

- Session: 6
- Title: Federated Learning and FedAvg for Smart Home Network Anomaly Detection
- Status: Implementation and experiment completed
- Implementation directory: `experiments/session6_federated/`
- Number of simulated clients: 3
- Communication rounds completed: 20

### Evidence Register

| Evidence ID | Evidence description | Evidence source | Status |
|---|---|---|---|
| E6-01 | Experiment configuration showing client count, Non-IID strategy, local epochs, batch size, learning rate, and communication rounds | `experiments/session6_federated/config.json` | Available |
| E6-02 | Non-IID client partitioning implementation | `experiments/session6_federated/data_partitioner.py` | Available |
| E6-03 | Federated Averaging implementation | `experiments/session6_federated/fedavg.py` | Available |
| E6-04 | Local logistic-regression training and experiment execution implementation | `experiments/session6_federated/federated_logistic.py` | Available |
| E6-05 | Client sample counts and class distributions | `experiments/session6_federated/results/client_distribution.json` | Available |
| E6-06 | Completion of all 20 communication rounds and validation metrics | `experiments/session6_federated/results/round_history.csv` and terminal output | Available |
| E6-07 | Best validation F1-score and final held-out test evaluation | `experiments/session6_federated/results/final_evaluation.json` and terminal output | Available |
| E6-08 | Saved federated model parameters | `experiments/session6_federated/results/federated_model.npz` | Available |
| E6-09 | Additional training-set standardization parameters | `experiments/session6_federated/results/preprocessing_parameters.npz` | Available |
| E6-10 | Run configuration and experiment metadata | `experiments/session6_federated/results/run_metadata.json` | Available |

### Client Distribution Evidence

| Client | Records | Normal | Attack |
|---|---:|---:|---:|
| Client 1 | 45,463 | 25,419 | 20,044 |
| Client 2 | 94,350 | 7,827 | 86,523 |
| Client 3 | 7,916 | 1,754 | 6,162 |
| **Total** | **147,729** | **35,000** | **112,729** |

The client distributions confirm label-skew Non-IID partitioning.

### Training Evidence

- Communication rounds completed: 20
- Local epochs per round: 2
- Best validation F1-score: 0.9846412533
- Best validation round: 20
- Best validation accuracy: 0.9763401459

### Final Test Evidence

| Metric | Result |
|---|---:|
| Accuracy | 97.62% |
| Precision | 97.55% |
| Recall | 99.37% |
| F1-score | 98.45% |
| ROC-AUC | 99.08% |

Confusion matrix:

`[[6897, 603], [152, 24005]]`

Label mapping: 0 = Normal, 1 = Attack.

### Evidence and Interpretation Notes

1. The experiment used three simulated clients, not three independently deployed physical devices.
2. Client partitions were generated from the training data using a Dirichlet label-skew strategy.
3. Validation metrics were used for model selection. The held-out test set was used for final evaluation.
4. Federated Learning alone is not a formal differential privacy guarantee.
5. Existing upstream preprocessing was performed before this experiment. Additional standardization was fitted on training data only.
6. Reported test metrics apply to this experimental test split and should not be presented as guaranteed real-world deployment performance.

### Screenshot Checklist

If screenshots are required for the final project submission, capture and retain the following from the actual Raspberry Pi terminal or project files:

- E6-S1: Successful completion message for the Session 6 training run.
- E6-S2: Client distribution output.
- E6-S3: Round-history output showing the beginning and final communication rounds.
- E6-S4: Final test evaluation and confusion matrix.
- E6-S5: Saved Session 6 result artifacts.

Do not create reconstructed screenshots or present manually recreated output as terminal evidence.

### Completion Statement

The Session 6 implementation, 20-round federated experiment, validation-based model selection, and held-out test evaluation completed successfully. The implementation files and generated artifacts are retained in `experiments/session6_federated/`.

**Session 6 evidence record status: Prepared.**
