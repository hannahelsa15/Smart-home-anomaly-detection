
# SESSION 5 – EVIDENCE RECORD
## Differential Privacy-Based Anomaly Classification

**Project:** Privacy-Preserving Anomaly Detection in Smart Home Networks  
**Session:** 5  
**Status:** Implementation and evaluation completed

---

## 1. Evidence Checklist

| Evidence ID | Evidence Description | Expected Evidence |
|---|---|---|
| E5-01 | Privacy configuration and budget | Screenshot of privacy accountant output |
| E5-02 | DP model training | Screenshot showing successful completion of all 20 updates |
| E5-03 | Privacy accounting | Screenshot showing epsilon, delta, RDP order and target budget check |
| E5-04 | Validation evaluation | Screenshot of validation metrics |
| E5-05 | Test evaluation | Screenshot of test metrics |
| E5-06 | Saved artifacts | Screenshot showing Session 5 artifact directory contents |
| E5-07 | Model integrity verification | Screenshot showing parameter shapes and finite-value checks |

## 2. Recorded Implementation Results

### Privacy Accounting

- Achieved epsilon: 2.9040424053
- Delta: 1e-06
- Target epsilon: 3.0
- Best RDP order: 11
- Training steps: 20
- Noise multiplier: 8.5
- Accounting method: Full Gaussian mechanism with RDP composition
- Sampling amplification: Not claimed
- Target privacy budget: Met

### Training

- Training records: 147,729
- Input features: 23
- Training updates completed: 20
- Model: Binary Logistic Regression
- Saved model: `dp_logistic_model.npz`

### Validation

- Accuracy: 88.21%
- Precision: 92.10%
- Recall: 92.49%
- F1-score: 92.29%
- ROC-AUC: 0.7732

### Testing

- Accuracy: 88.03%
- Precision: 91.99%
- Recall: 92.36%
- F1-score: 92.17%
- ROC-AUC: 0.7696

## 3. Evidence Storage

Screenshots for this session are maintained separately by the project owner.

The implementation artifacts and machine-readable evaluation results are stored in:

`experiments/session5_dp/`

The evidence checklist identifies the screenshots required to demonstrate the implementation, privacy accounting, evaluation and artifact verification.

## 4. Evidence Integrity Notes

1. Evidence must correspond to the actual Session 5 execution.
2. Reported metrics must match the saved evaluation JSON files.
3. The privacy guarantee must be described with its actual scope: model training on the existing prepared feature matrices.
4. No claim of end-to-end Differential Privacy over raw network-flow data should be made.
5. Session 4 files and models must remain unchanged.

## 5. Completion Status

Session 5 implementation, privacy accounting, model training, validation, testing and artifact integrity checks have been completed.

**Evidence record prepared.**
