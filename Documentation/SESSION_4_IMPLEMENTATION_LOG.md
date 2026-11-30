# Session 4 – Network IDS and Dashboard Integration

**Implementation date:** 24 November 2026  
**Project:** Smart Home Networks  
**Implementation environment:** Raspberry Pi

## 1. Objective

The objective of this session was to integrate the live network-flow capture and anomaly-monitoring pipeline with the Smart Home dashboard, while preserving historical capture data and maintaining the existing environmental-monitoring functionality.

## 2. Implementation

### 2.1 Separate live capture session

A new capture directory was created:

`live_sessions/session_20261124_02/`

It contains:
- `flows.csv` – captured network-flow records.
- `results.csv` – corresponding IDS processing results.
- `live_session_feature_extractor.py` – session-specific feature extractor.
- `live_session_anomaly_monitor.py` – session-specific anomaly monitor.

The extractor and monitor were configured to use Session 02 files. The original Session 01 files were retained separately.

### 2.2 Network anomaly detection

The live monitoring pipeline loaded the trained Isolation Forest model and its preprocessing components, including the imputer and scaler.

The monitor used the 11-feature input schema and the home-traffic provisional threshold:

`0.20720464542726538`

The threshold was calibrated using 62 normal home-traffic flows at the 95th percentile. Its status remains provisional.

The monitor classified processed flows as normal, potential anomalies, or excluded records. An anomaly classification indicates unusual network behaviour; it does not establish that an attack has occurred.

### 2.3 Dashboard integration

The Flask dashboard was configured to read IDS results from:

`live_sessions/session_20261124_02/results.csv`

The dashboard's `/api/network-ids` endpoint was tested using the Flask test client and returned HTTP 200 with an available IDS status.

The dashboard displayed network-flow statistics and potential anomaly information. Automatic browser-side polling was observed, with displayed totals increasing as new capture and processing records were added.

The dashboard was restarted using its project virtual environment:

`smart_home_v2/.venv`

### 2.4 Environmental monitoring independence

The existing environmental readings and device-health endpoints remained accessible.

At the time of verification, the ESP32 was disconnected and the device-health status was STALE. This was consistent with the absence of recent sensor updates. The Network IDS endpoint remained available independently of the stale sensor status.

## 3. Verification results

The final Session 4 preservation checks reported:

| Verification item | Result |
|---|---|
| Session 02 flow records | 1,303 |
| Session 02 prediction records | 1,303 |
| Flow/result record counts | Matched |
| Capture indices | Sequential |
| Latest flow/result timestamps | Matched |
| Session 01 historical files | SHA256 hashes unchanged |
| Required model and preprocessing files | Present |
| Home provisional threshold file | Present |
| Dashboard Python syntax compilation | Passed |
| Dashboard IDS API test | HTTP 200 |
| Dashboard automatic updates | Observed |

The Session 01 SHA256 values matched the previously recorded baseline:

- `flows.csv`: `c6c2da6cb7791b3f00771341cd7c9170f2e7421b8a9124a40310ec23dfa99277`
- `results.csv`: `d0a439ff7f6e50ed96114814d7db34378455a993aff5af89c080c25170d3d427`

## 4. Limitations and interpretation

1. The home-traffic detection threshold is provisional and should not be described as a fully validated production threshold.
2. Potential anomalies represent unusual traffic patterns and are not confirmed attacks.
3. The ESP32 was disconnected during the verification period; environmental device health therefore showed STALE status.
4. The JavaScript syntax check using Node.js was not performed because Node.js was unavailable in the environment. Browser-side polling was nevertheless observed.
5. Record counts and dashboard metrics are verification snapshots, not permanent performance guarantees.

## 5. Outcome

Session 4 established a separate live network-capture session, connected its IDS results to the Smart Home dashboard, verified record alignment and historical-data preservation, and confirmed that the network-monitoring endpoint remained available independently of stale environmental sensor data.

## 6. Evidence

Evidence filenames and screenshot status are maintained separately in `SESSION_4_EVIDENCE_RECORD.md`.
