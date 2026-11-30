# Privacy-Preserving Anomaly Detection in Smart Home Networks

## Project Overview

This project implements a smart home network monitoring system using ESP32, DHT11, MQTT and Raspberry Pi. It includes device health monitoring, network anomaly detection, Differential Privacy experiments and simulated Federated Learning.

## Technologies
- Python
- ESP32 and DHT11
- MQTT and Mosquitto
- Raspberry Pi
- Flask
- HTML, CSS and JavaScript
- NumPy, Pandas and Scikit-learn
- TensorFlow / Keras

## System Architecture

ESP32 + DHT11 Sensor
        |
        v
    MQTT Broker
        |
        v
Raspberry Pi MQTT Collector
        |
        v
   CSV Data Storage
        |
        v
   Flask Dashboard

Network anomaly detection, Differential Privacy and Federated Learning are implemented as additional project components and experiments.

## Repository Structure

- Documentation/ : Implementation logs and evidence records
- ESP32_Firmware/ : ESP32 MQTT sensor firmware
- scripts/ : Training, evaluation and execution scripts
- smart_home_v2/ : Flask dashboard and MQTT collector
- src/ : Core project modules
- tests/ : Automated tests
- requirements.txt : Python dependencies

## Main Implementation Components

### 1. Environmental Monitoring
- ESP32 collects temperature and humidity readings using DHT11.
- MQTT transmits telemetry to the Raspberry Pi.
- The collector validates messages and stores accepted readings in CSV format.

### 2. Device Health Monitoring
- Processes sensor telemetry and provides device health information.

### 3. Network Anomaly Detection
- Processes network traffic features.
- Uses trained anomaly detection models.
- Includes dataset-based and recorded network traffic experiments.

### 4. Differential Privacy
- Evaluates Differential Privacy during training on prepared feature matrices.

### 5. Federated Learning
- Uses three simulated clients.
- Implements sample-count-weighted Federated Averaging (FedAvg).

### 6. Dashboard
- Displays sensor readings, device health and recorded network IDS results.

## Dashboard API Routes
| Route | Description |
|---|---|
| / | Main dashboard |
| /api/readings | Sensor readings |
| /api/device-health | Device health |
| /api/network-ids | Recorded IDS results |
| /health | Application health check |

## MQTT Configuration
- Broker: 192.168.29.158
- Port: 1883
- Username: esp32_node
- Topic: smarthome/sensors/esp32_01
- Client ID: raspberry_pi_sensor_collector
- Password: supplied through MQTT_PASSWORD or entered when prompted.

Configure valid local Wi-Fi and MQTT credentials in the ESP32 firmware before deployment. Never publish actual credentials.

## Implementation Sessions
1. Environmental telemetry
2. Device health monitoring
3. Network IDS audit
4. Network anomaly detection integration
5. Differential Privacy
6. Federated Learning and FedAvg
7. Offline operation preparation and unified dashboard
8. End-to-end testing and evaluation

Detailed implementation logs and evidence records are available in Documentation/.

## Project Scope and Limitations
- The dashboard displays recorded IDS results, not a continuous live IDS stream.
- Federated Learning evaluation uses three simulated clients.
- Differential Privacy was evaluated on prepared feature matrices.
- A complete physical offline-operation test was not performed.
- Live network observations do not have complete ground-truth labels for standard classification metrics.

## Security
- Never commit real Wi-Fi passwords, MQTT passwords or API keys.
- Replace firmware placeholders with local credentials before deployment.
- Keep private credentials outside the public repository.

## License
No license has been specified for this repository.
