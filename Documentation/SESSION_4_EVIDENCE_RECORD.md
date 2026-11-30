# Session 4 – Evidence Record

**Date:** 24 November 2026  
**Project:** Smart Home Networks

This document identifies the evidence to retain for Session 4. A checklist item is not considered collected until the corresponding screenshot or output has actually been saved.

## 1. Required screenshots

- [ ] **E4-01 – Dashboard overview:** Browser showing the Smart Home dashboard and Network IDS metrics.
- [ ] **E4-02 – Live dashboard update:** Dashboard showing that the IDS flow total changes as new records are processed.
- [ ] **E4-03 – Feature extractor:** Terminal showing the Session 02 feature extractor running.
- [ ] **E4-04 – Anomaly monitor:** Terminal showing the model and preprocessing components loaded and the monitor running.
- [ ] **E4-05 – Record alignment:** Terminal output showing the final Session 02 flow/result counts, sequential capture indices, and matching latest timestamps.
- [ ] **E4-06 – Historical preservation:** Terminal output showing the Session 01 SHA256 hashes.
- [ ] **E4-07 – API verification:** Terminal output showing the Flask test-client request to `/api/network-ids` returned HTTP 200.
- [ ] **E4-08 – Environmental independence:** Terminal output showing environmental readings/device health and the independently available Network IDS endpoint.

## 2. Verified evidence facts

| Evidence item | Verified fact |
|---|---|
| Session 02 capture | 1,303 flow records at final verification |
| Session 02 IDS results | 1,303 result records at final verification |
| Record alignment | Counts matched |
| Capture ordering | Indices were sequential |
| Timestamp alignment | Latest flow and result timestamps matched |
| Session 01 preservation | Both historical SHA256 hashes matched baseline |
| Dashboard endpoint | `/api/network-ids` returned HTTP 200 |
| Dashboard refresh | Automatic updates were observed |
| Model assets | Required model and preprocessing files were present |
| Python syntax | Dashboard application compiled successfully |

## 3. Evidence storage

After collecting the screenshots, store them in:

`documentation/session_4_evidence/`

Suggested filenames:

- `E4-01_dashboard_overview.png`
- `E4-02_dashboard_live_update.png`
- `E4-03_feature_extractor.png`
- `E4-04_anomaly_monitor.png`
- `E4-05_record_alignment.png`
- `E4-06_historical_preservation.png`
- `E4-07_api_verification.png`
- `E4-08_environmental_independence.png`

## 4. Evidence integrity notes

- Do not edit historical Session 01 capture files.
- Do not replace original terminal output with reconstructed or manually fabricated output.
- Keep screenshots readable and include relevant terminal commands or dashboard labels where possible.
- Record any unavailable screenshot as pending rather than marking it complete.
- Treat the numerical results in this record as point-in-time verification results from 24 November 2026.
