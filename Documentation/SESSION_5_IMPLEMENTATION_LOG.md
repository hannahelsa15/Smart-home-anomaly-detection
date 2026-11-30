
# SESSION 5 – IMPLEMENTATION LOG
## Differential Privacy-Based Anomaly Classification

**Project:** Privacy-Preserving Anomaly Detection in Smart Home Networks  
**Session:** 5  
**Implementation Status:** Completed  
**Environment:** Raspberry Pi – Python 3.13.5  
**Implementation Directory:** `experiments/session5_dp/`

---

## 1. Objective

The objective of Session 5 was to implement and evaluate a separate anomaly-classification model using Differential Privacy (DP).

The experiment applies Differentially Private Stochastic Gradient Descent (DP-SGD) principles to protect individual training records during model training. The model is maintained separately from the Session 4 network intrusion detection pipeline.

## 2. Implementation Overview

A binary Logistic Regression classifier was implemented using the existing prepared training feature matrix.

The implementation includes:

- Per-record gradient calculation.
- Per-record L2 gradient clipping.
- Gaussian noise addition to the aggregated gradients.
- Full-batch training.
- Rényi Differential Privacy (RDP) accounting.
- Validation and test evaluation.
- Model and privacy metadata storage.

The implementation uses a fixed training configuration and random seed of 42.

## 3. Privacy Configuration

| Parameter | Implemented Value |
|---|---|
| Model | Binary Logistic Regression |
| Privacy unit | One original network-flow record |
| Adjacency | Replace-one-record |
| Training mode | Full batch |
| Training steps | 20 |
| Gradient clipping norm | 1.0 |
| Noise multiplier | 8.5 |
| Gaussian noise standard deviation on gradient sum | 17.0 |
| Target epsilon | 3.0 |
| Achieved epsilon | 2.9040424053 |
| Delta | 0.000001 |
| Sampling amplification | Not claimed |
| Random seed | 42 |

The privacy accountant uses the full Gaussian mechanism with RDP composition. It does not claim privacy amplification through subsampling.

## 4. Training Dataset

The existing prepared feature matrices were used.

| Dataset | Records | Features |
|---|---:|---:|
| Training | 147,729 | 23 |
| Validation | 31,657 | 23 |
| Testing | 31,657 | 23 |

Only the training split was used for model fitting. Validation and test splits were kept separate and used for evaluation.

## 5. Training Procedure

The implementation followed these steps:

1. Load the prepared training features and labels.
2. Validate the dimensions and consistency of the input data.
3. Calculate individual record gradients.
4. Clip individual gradients using the configured L2 norm.
5. Aggregate the clipped gradients.
6. Add Gaussian noise to the aggregated gradients.
7. Perform the model update using the noisy aggregate.
8. Repeat the process for 20 full-batch training steps.
9. Save the trained model and metadata.

The training script does not release raw training losses.

**Training outcome:** All 20 updates completed successfully. The model and training metadata were saved.

## 6. Privacy Accounting Results

The privacy accountant evaluated the configured training mechanism before model training.

| Parameter | Result |
|---|---|
| Composition method | Full Gaussian mechanism with RDP |
| Number of steps | 20 |
| Noise multiplier | 8.5 |
| Delta | 1e-06 |
| Best RDP order | 11 |
| Achieved epsilon | 2.9040424053 |
| Target epsilon | 3.0 |
| Target budget met | Yes |

The achieved epsilon is below the configured target epsilon of 3.0.

## 7. Validation Results

The trained model was evaluated on the validation split using a decision threshold of 0.5.

| Metric | Result |
|---|---:|
| Accuracy | 88.21% |
| Precision | 92.10% |
| Recall | 92.49% |
| F1-score | 92.29% |
| ROC-AUC | 0.7732 |

**Confusion Matrix:**

```text
[[5583, 1917],
 [1814, 22343]]
```

## 8. Test Results

The final model was evaluated independently on the test split.

| Metric | Result |
|---|---:|
| Accuracy | 88.03% |
| Precision | 91.99% |
| Recall | 92.36% |
| F1-score | 92.17% |
| ROC-AUC | 0.7696 |

**Confusion Matrix:**

```text
[[5557, 1943],
 [1846, 22311]]
```

The validation and test results are close, indicating similar performance across the two evaluation splits. The ROC-AUC values also indicate that the model's classification performance should be interpreted alongside its threshold-dependent metrics.

## 9. Model Integrity Verification

After training and evaluation, the saved model was checked.

The following checks were completed:

- Model weights successfully loaded.
- Weight vector shape verified as `(23,)`.
- Bias shape verified as a scalar.
- All model weights were finite.
- Bias value was finite.
- Model metadata was saved successfully.
- Validation and test evaluation files were generated.

All reported model integrity checks passed.

## 10. Generated Artifacts

All Session 5 implementation files are stored in:

`experiments/session5_dp/`

| File | Purpose |
|---|---|
| `config.json` | Training and privacy configuration |
| `privacy_accountant.py` | RDP privacy budget calculation |
| `train_dp_model.py` | DP model training and evaluation |
| `dp_logistic_model.npz` | Saved model parameters |
| `model_metadata.json` | Model and privacy metadata |
| `val_evaluation.json` | Validation metrics |
| `test_evaluation.json` | Test metrics |

## 11. Privacy Scope and Limitations

The reported Differential Privacy guarantee applies to the model training procedure on the existing prepared feature matrices.

The upstream preprocessing pipeline, including feature preparation, encoding, clipping, imputation, and scaling, was fitted before the dataset split using the complete dataset. Therefore, this implementation does not establish an end-to-end Differential Privacy guarantee over the original raw network-flow data.

The privacy claim is limited to the specified model-training mechanism and its stated replace-one-record adjacency definition.

The experiment is separate from the Session 4 Isolation Forest-based live network anomaly detection pipeline. It does not replace or modify that pipeline.

## 12. Conclusion

Session 5 successfully implemented a separate Differentially Private Logistic Regression anomaly classifier.

The model completed 20 training updates, achieved an epsilon value of approximately 2.904 at delta 1e-6, and remained within the configured target privacy budget of 3.0.

The validation accuracy was 88.21%, while the test accuracy was 88.03%. The saved model, privacy configuration, accounting script, metadata, and evaluation results were verified.

**Session 5 implementation, evaluation, and artifact verification are complete.**
