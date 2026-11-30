# Session 8 Evidence Record
## End-to-End Testing and Evaluation

### Session Information

- Session: 8
- Title: End-to-End Testing and Evaluation
- Main implementation directory: `smart_home_v2/`
- Experiment directories: `experiments/session5_dp/` and `experiments/session6_federated/`
- Status: Verified telemetry, service operation, dashboard APIs and saved experiment results; limitations documented.

### Evidence Register

| Evidence ID | Evidence description | Evidence source | Status |
|---|---|---|---|
| E8-01 | Mosquitto service active | `systemctl is-active mosquitto` terminal output | Verified |
| E8-02 | MQTT collector connected and subscribed | `smart_home_v2/mqtt_collector.py` terminal output | Verified |
| E8-03 | ESP32 telemetry messages received at approximately two-second intervals | MQTT collector terminal output | Verified |
| E8-04 | Sensor readings appended to CSV | `smart_home_v2/data/sensor_readings.csv` | Verified |
| E8-05 | Sensor processor executed successfully | `smart_home_v2/sensor_processor.py` terminal output | Verified |
| E8-06 | Dashboard process running | Final process-status terminal output | Verified |
| E8-07 | MQTT collector process running | Final process-status terminal output | Verified |
| E8-08 | Dashboard health endpoint | HTTP request to `/health` | HTTP 200 |
| E8-09 | Sensor readings API | HTTP request to `/api/readings` | HTTP 200 |
| E8-10 | Device-health API | HTTP request to `/api/device-health` | HTTP 200 |
| E8-11 | Network IDS API | HTTP request to `/api/network-ids` | HTTP 200 |
| E8-12 | Device-health status and reading age | JSON response from `/api/device-health` | Verified |
| E8-13 | Recorded network IDS metrics and source | JSON response from `/api/network-ids` | Inspected |
| E8-14 | Differential Privacy metadata and test evaluation | `experiments/session5_dp/model_metadata.json` and `test_evaluation.json` | Inspected |
| E8-15 | Federated Learning run metadata and test evaluation | `experiments/session6_federated/results/run_metadata.json` and `final_evaluation.json` | Inspected |
| E8-16 | Final service and sensor-data snapshot | Final service-status terminal output | Verified |
| E8-17 | Full physical internet-disconnection test | Not performed | Pending |
| E8-18 | Live network IDS stream verification during final test | Not performed | Not verified |

### 1. MQTT and Sensor Telemetry Evidence

The Mosquitto service returned:

`active`

The MQTT collector log showed:

- Successful connection to `192.168.29.158:1883`.
- Subscription to `smarthome/sensors/esp32_01`.
- Successful receipt of sensor messages.
- Sequential messages received approximately every two seconds.

Example observed messages:

| Sequence | Temperature | Humidity |
|---:|---:|---:|
| 43 | 28.6 °C | 43.0% |
| 44 | 28.6 °C | 43.0% |
| 45 | 28.6 °C | 43.0% |
| 46 | 28.6 °C | 43.0% |
| 47 | 28.6 °C | 43.0% |
| 48 | 28.6 °C | 43.0% |
| 49 | 28.6 °C | 43.0% |
| 50 | 28.6 °C | 43.0% |
| 51 | 28.6 °C | 43.0% |

### 2. Sensor CSV Evidence

The final CSV verification reported:

`3654 smart_home_v2/data/sensor_readings.csv`

This represents 3,653 data rows and one header row.

The last three records were:

| Timestamp (UTC) | Device | Sequence | Temperature | Humidity |
|---|---|---:|---:|---:|
| 2026-11-24 16:38:11.298054 | esp32_01 | 234 | 28.6 °C | 44.0% |
| 2026-11-24 16:38:13.299274 | esp32_01 | 235 | 28.6 °C | 44.0% |
| 2026-11-24 16:38:15.297351 | esp32_01 | 236 | 28.6 °C | 44.0% |

These records provide evidence of successful sensor-data persistence.

### 3. Sensor Processor Evidence

The sensor processor was executed successfully.

At the time of execution, the output reported:

| Metric | Result |
|---|---:|
| Total readings | 3,518 |
| Latest temperature | 28.60 °C |
| Latest humidity | 44.00% |
| Average temperature | 27.05 °C |
| Minimum temperature | 26.40 °C |
| Maximum temperature | 28.60 °C |
| Average humidity | 62.26% |
| Minimum humidity | 43.00% |
| Maximum humidity | 65.00% |

The processor output was produced before the final CSV snapshot. The collector remained active and continued adding readings, so the later CSV count was higher.

Historical duplicate and missing sequence counts span multiple device sessions. They should not be treated as direct live packet-loss measurements.

### 4. Dashboard Evidence

The dashboard screenshot shared during Session 8 showed:

| Item | Observed value |
|---|---:|
| ESP32 status | ONLINE |
| Temperature | 28.6 °C |
| Humidity | 43.0% |
| Dashboard reading count | 3,499 |
| Reading age | Approximately 0.7 seconds |
| Interruption duration | 0 seconds |

The dashboard was served by the Flask application running on the Raspberry Pi.

The dashboard count is a screenshot-time observation and differs from later processor and CSV snapshots because readings continued to arrive.

### 5. API Verification Evidence

The following HTTP checks were performed:

| Endpoint | HTTP status |
|---|---:|
| `/health` | 200 |
| `/api/readings` | 200 |
| `/api/device-health` | 200 |
| `/api/network-ids` | 200 |

The device-health JSON response reported:

- Status: `ONLINE`
- Reading age: 2.0 seconds
- Interruption duration: 0.0 seconds

The Network IDS JSON response reported:

- Data source: `recorded_capture`
- Anomaly predictions: 128
- Normal predictions: 3,855
- Excluded records: 1,009
- Potential anomaly percentage: 2.56%
- Mean inference time: 11.282 ms

The Network IDS response is based on recorded capture results. It is not evidence of live network IDS processing during the final test.

### 6. Differential Privacy Evidence

Inspected files:

- `experiments/session5_dp/model_metadata.json`
- `experiments/session5_dp/test_evaluation.json`

Recorded privacy parameters:

| Parameter | Result |
|---|---:|
| Epsilon | 2.9040 |
| Delta | 0.000001 |
| Clipping norm | 1.0 |
| Noise multiplier | 8.5 |
| Training records | 147,729 |
| Features | 23 |

Saved test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 88.03% |
| Precision | 91.99% |
| Recall | 92.36% |
| F1-score | 92.17% |
| ROC-AUC | 0.7696 |

The formal privacy scope is limited to model training on prepared feature matrices, not the complete raw-data collection and preprocessing pipeline.

### 7. Federated Learning Evidence

Inspected files:

- `experiments/session6_federated/results/run_metadata.json`
- `experiments/session6_federated/results/final_evaluation.json`
- `experiments/session6_federated/results/client_distribution.json`
- `experiments/session6_federated/results/round_history.csv`

The saved experiment describes three simulated clients and twenty communication rounds.

Saved test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 97.62% |
| Precision | 97.55% |
| Recall | 99.37% |
| F1-score | 98.45% |
| ROC-AUC | 0.9908 |

The experiment uses simulated clients rather than physically separate smart homes. Federated Learning alone does not provide a formal Differential Privacy guarantee.

### 8. Final Service Status Evidence

The final terminal output reported:

| Component | Result |
|---|---|
| Mosquitto | Active |
| Dashboard process | Running, PID 1707 |
| MQTT collector | Running, PID 1738 |
| Sensor CSV line count | 3,654 |
| Latest sensor sequence | 236 |

The last three CSV records were written approximately two seconds apart.

### 9. Tests Not Performed or Not Established

| Test | Status | Interpretation |
|---|---|---|
| Full physical internet-disconnection test | Not performed | Ethernet was retained to preserve remote SSH access |
| Live IDS stream verification | Not established | The inspected API reported `recorded_capture` |
| Confirmed malicious-attack validation | Not performed | Anomaly predictions are not confirmed attacks |
| Deployment across three physical homes | Not performed | Federated Learning used simulated clients |
| End-to-end raw-data Differential Privacy validation | Not established | Privacy scope is limited to prepared-feature model training |

### 10. Evidence Interpretation Notes

1. MQTT message reception and CSV persistence were directly verified.
2. The final service check confirmed the broker, dashboard and collector were running.
3. Dashboard APIs returned HTTP 200 during the test.
4. Device health reported the ESP32 as online at the time of the inspected response.
5. Sensor totals from the dashboard, processor and final CSV represent different timestamps.
6. Historical sequence resets can affect aggregate duplicate and missing-sequence counts.
7. The IDS results originate from a recorded capture and use a provisional home threshold.
8. Differential Privacy and Federated Learning metrics were read from existing saved evaluation files; no new training was performed.
9. The full physical offline test remains pending.

### Completion Statement

The Session 8 telemetry, MQTT, CSV persistence, dashboard process and API checks were completed successfully. Existing Differential Privacy and Federated Learning experiment results were inspected and recorded.

The evidence does not establish full physical offline operation, live IDS stream processing, deployment across separate physical homes, or end-to-end raw-data Differential Privacy.

**Session 8 evidence record status: Prepared.**
