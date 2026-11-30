# Session 8 Implementation Log
## End-to-End Testing and Evaluation

### 1. Objective

The objective of Session 8 was to verify the integrated Smart Home Networks project through end-to-end testing and evaluation of the implemented components.

The testing covered environmental telemetry collection, MQTT communication, sensor-data persistence, dashboard availability, device-health reporting, network IDS integration, and the previously completed Differential Privacy and Federated Learning experiments.

The evaluation was conducted using the existing implementation and saved experiment artifacts. No new model-training experiment or major code modification was performed during this session.

### 2. Implementation Scope

The Session 8 verification covered:

- Inspection of the project structure and implementation records.
- Verification of the Mosquitto MQTT broker.
- Verification of the Flask dashboard process.
- Verification of the MQTT sensor collector process.
- Verification of ESP32 sensor telemetry reception.
- Verification of sensor readings being appended to the CSV file.
- Execution of the existing sensor processor.
- Verification of dashboard API endpoints.
- Inspection of device-health and Network IDS API responses.
- Inspection of saved Differential Privacy experiment results.
- Inspection of saved Federated Learning experiment results.
- Final service and sensor-data verification.

The work reused the existing implementation in `smart_home_v2/`, `experiments/`, and the previously generated experiment results.

### 3. End-to-End System Components

The integrated implementation includes the following components:

| Component | Existing implementation |
|---|---|
| Environmental sensor node | ESP32 with DHT11 sensor |
| Message transport | MQTT |
| MQTT broker | Mosquitto on Raspberry Pi |
| Sensor collection | `smart_home_v2/mqtt_collector.py` |
| Sensor storage | `smart_home_v2/data/sensor_readings.csv` |
| Sensor processing | `smart_home_v2/sensor_processor.py` |
| Device health | `smart_home_v2/device_health.py` |
| Dashboard backend | `smart_home_v2/app.py` |
| Dashboard frontend | `smart_home_v2/templates/` and `smart_home_v2/static/` |
| Network anomaly detection | Existing Session 4 IDS integration |
| Differential Privacy | `experiments/session5_dp/` |
| Federated Learning | `experiments/session6_federated/` |

### 4. MQTT Broker and Sensor Collector Verification

The Mosquitto service was checked using the system service manager.

Observed result:

- Mosquitto service status: `active`
- Broker address configured in the collector: `192.168.29.158`
- MQTT port: `1883`
- Sensor topic: `smarthome/sensors/esp32_01`

The MQTT collector was started using the existing project virtual environment.

The collector successfully connected to the broker and subscribed to the sensor topic.

The collector log showed successful message reception, including:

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

The messages were received at approximately two-second intervals.

The collector successfully validated and processed the incoming messages.

### 5. Sensor Data Persistence Verification

The sensor collector stores accepted readings in:

`smart_home_v2/data/sensor_readings.csv`

The CSV contains the following columns:

- `received_at`
- `device_id`
- `sequence`
- `temperature_c`
- `humidity_pct`

The CSV was inspected while the collector was running.

An intermediate verification showed 3,483 lines, including the header. Subsequent verification showed that the file continued growing.

The final verification showed:

- Total CSV lines: 3,654
- Recorded data rows: 3,653
- Device ID: `esp32_01`
- Latest observed sequence: `236`
- Latest observed temperature: `28.6 °C`
- Latest observed humidity: `44.0%`

The latest records were:

| Sequence | Temperature | Humidity |
|---:|---:|---:|
| 234 | 28.6 °C | 44.0% |
| 235 | 28.6 °C | 44.0% |
| 236 | 28.6 °C | 44.0% |

The timestamps of these records were:

- `2026-11-24T16:38:11.298054+00:00`
- `2026-11-24T16:38:13.299274+00:00`
- `2026-11-24T16:38:15.297351+00:00`

This verifies that incoming sensor readings were appended to persistent storage during the test.

### 6. Sensor Processing Verification

The existing sensor processor was executed using the project's virtual environment.

At the time of that execution, it reported:

| Metric | Observed result |
|---|---:|
| Total readings | 3,518 |
| Device ID | `esp32_01` |
| Latest temperature | 28.60 °C |
| Latest humidity | 44.00% |
| Average temperature | 27.05 °C |
| Minimum temperature | 26.40 °C |
| Maximum temperature | 28.60 °C |
| Average humidity | 62.26% |
| Minimum humidity | 43.00% |
| Maximum humidity | 65.00% |

The last ten readings had rolling averages of approximately:

- Temperature: 28.60 °C
- Humidity: 43.10%

The processor also reported duplicate sequence values and missing sequence identifiers across the historical CSV.

These counts cover historical data from multiple ESP32 operating periods. Since sequence numbers can restart after device resets or new operating sessions, the aggregate duplicate and missing-sequence counts must not be interpreted as a direct measurement of packet loss in the final live test.

The processor output and final CSV count are snapshots taken at different times while collection continued. They are therefore not expected to be identical.

### 7. Dashboard and API Verification

The existing Flask dashboard was checked on the Raspberry Pi.

The following endpoints were tested using HTTP requests:

| Endpoint | HTTP status |
|---|---:|
| `/health` | 200 |
| `/api/readings` | 200 |
| `/api/device-health` | 200 |
| `/api/network-ids` | 200 |

All four tested endpoints returned HTTP 200.

The device-health API returned:

- Status: `ONLINE`
- Reading age: `2.0` seconds
- Interruption duration: `0.0` seconds
- Last-seen timestamp: `2026-11-24T16:34:35.295219+00:00`

This confirms that the device-health endpoint recognized the recently received sensor readings at the time of inspection.

The dashboard was also visually inspected during the live telemetry test. The screenshot showed:

- ESP32 status: `ONLINE`
- Temperature: 28.6 °C
- Humidity: 43.0%
- Total readings displayed: 3,499
- Reading age: approximately 0.7 seconds
- Interruption duration: 0 seconds

The dashboard count, processor count and final CSV count were observed at different times while sensor collection was continuing. They represent separate snapshots rather than conflicting fixed totals.

### 8. Network Intrusion Detection API Inspection

The existing `/api/network-ids` endpoint returned HTTP 200 and provided recorded network IDS information.

The inspected response contained:

| Metric | Observed result |
|---|---:|
| Data source | `recorded_capture` |
| Total predictions | 4,992 |
| Normal predictions | 3,855 |
| Anomaly predictions | 128 |
| Excluded records | 1,009 |
| Potential anomaly percentage | 2.56% |
| Mean inference time | 11.282 ms |

The latest processed timestamp was:

`2026-11-24T11:54:47+00:00`

The response contained recent flow and anomaly records.

Important interpretation:

- The dashboard API uses recorded capture results.
- This verification does not establish that the IDS was processing a live network stream during the test.
- An anomaly indicates unusual traffic according to the implemented detection logic; it is not proof of a confirmed attack.
- The home calibration threshold remains provisional and was based on 62 calibration flows.

### 9. Differential Privacy Experiment Verification

The existing Session 5 experiment artifacts were inspected.

The saved experiment metadata identifies the model as Differentially Private Logistic Regression.

The recorded configuration includes:

| Parameter | Value |
|---|---:|
| Training records | 147,729 |
| Features | 23 |
| Training steps | 20 |
| Clipping norm | 1.0 |
| Noise multiplier | 8.5 |
| Epsilon | 2.9040 |
| Delta | 0.000001 |
| Decision threshold | 0.5 |

The saved test evaluation reported:

| Metric | Test result |
|---|---:|
| Accuracy | 88.03% |
| Precision | 91.99% |
| Recall | 92.36% |
| F1-score | 92.17% |
| ROC-AUC | 0.7696 |

The recorded privacy guarantee applies to model training on the existing prepared feature matrices. It does not establish end-to-end Differential Privacy over the original raw network-flow collection and all upstream preprocessing.

The saved model and evaluation files were inspected; no retraining was performed in Session 8.

### 10. Federated Learning Experiment Verification

The existing Session 6 experiment results were inspected.

The saved experiment describes a simulated three-client Federated Learning setup using label-skewed Non-IID data partitions and sample-count-weighted Federated Averaging.

The recorded configuration includes:

- Three simulated clients.
- Twenty communication rounds.
- Two local epochs.
- Batch size: 1,024.
- Learning rate: 0.05.
- Dirichlet partition parameter: 0.5.
- Twenty-three input features.

The saved test evaluation reported:

| Metric | Test result |
|---|---:|
| Accuracy | 97.62% |
| Precision | 97.55% |
| Recall | 99.37% |
| F1-score | 98.45% |
| ROC-AUC | 0.9908 |

The experiment is a simulation of three clients. It does not represent deployment across three physically separate homes.

Federated Learning alone does not provide a formal Differential Privacy guarantee.

The saved model and result files were inspected; no new training was performed in Session 8.

### 11. Final Service Verification

The final service check was performed after the telemetry and API tests.

Observed output:

| Component | Final status |
|---|---|
| Mosquitto MQTT broker | Active |
| Flask dashboard process | Running, PID 1707 |
| MQTT collector process | Running, PID 1738 |
| Sensor CSV | 3,654 lines |
| Latest sensor sequence | 236 |

The latest CSV records showed continuing sensor data collection at approximately two-second intervals.

### 12. Limitations and Tests Not Performed

The following limitations must remain explicit:

1. A complete physical internet-disconnection test was not performed. The Raspberry Pi was accessed through SSH over Ethernet, and disconnecting Ethernet would interrupt the remote management connection.
2. The Network IDS API was verified using recorded capture results, not a live IDS stream.
3. Potential IDS anomalies are not confirmed attacks.
4. The home IDS threshold remains provisional.
5. The Differential Privacy guarantee is limited to the specified model-training process on prepared feature matrices.
6. The Federated Learning experiment used three simulated clients and does not demonstrate deployment across physically separate homes.
7. Federated Learning does not independently provide a formal Differential Privacy guarantee.
8. Historical sensor sequence counters may restart across ESP32 sessions. Aggregate duplicate and missing-sequence counts must be interpreted with this limitation.
9. Dashboard, processor and CSV totals were captured at different times while telemetry continued; these are time-dependent snapshots.

No package installation or changes to the completed Session 4, 5, 6 or 7 implementation artifacts were required for the Session 8 checks.

### 13. Conclusion

Session 8 verified the main integrated telemetry path from the ESP32 sensor node through MQTT to the Raspberry Pi collector and persistent CSV storage.

The Mosquitto broker, Flask dashboard and MQTT collector were running during final verification. Sensor readings continued to arrive, and the dashboard APIs returned successful HTTP responses. Device-health reporting recognized the sensor as online during the inspected API response.

The saved Session 5 Differential Privacy and Session 6 Federated Learning artifacts were inspected, and their reported evaluation results were recorded. The existing Network IDS API was also inspected, with its recorded-capture and provisional-threshold limitations retained.

The tests demonstrate successful operation of the verified components, but do not establish a complete physical offline-network test or live network IDS operation.

**Session 8 status: End-to-end telemetry, dashboard API and saved experiment verification completed; stated limitations and unperformed tests remain documented.**
