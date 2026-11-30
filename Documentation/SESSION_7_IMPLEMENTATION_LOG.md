# Session 7 Implementation Log
## Offline Operation and Unified Smart Home Dashboard

### 1. Objective

The objective of Session 7 was to improve the existing Smart Home Monitoring Dashboard so that its frontend does not depend on an externally hosted charting library. The session also focused on retaining the existing environmental monitoring, device health monitoring, and network intrusion detection views in one Flask-based dashboard.

The implementation was designed to reuse the existing project components and preserve the previously completed Session 4, Session 5, and Session 6 work.

### 2. Implementation Scope

The Session 7 work included:

- Inspection of the existing Flask dashboard and its API routes.
- Inspection of the existing environmental monitoring and device health views.
- Inspection of the Session 4 Network IDS dashboard integration.
- Verification of the existing dashboard API endpoints.
- Identification and removal of the external Chart.js CDN dependency.
- Replacement of Chart.js-dependent chart creation with native JavaScript canvas drawing.
- Retention of the existing temperature and humidity chart containers.
- Retention of the existing dashboard refresh functions.
- Browser verification of local dashboard resource loading.
- Backup of the original dashboard JavaScript and HTML files.

The implementation is maintained within the existing directory:

`smart_home_v2/`

No separate Session 7 model-training experiment was required.

### 3. Existing Dashboard Architecture

The existing dashboard uses Flask to serve the web interface and its API endpoints.

The main components are:

| Component | File |
|---|---|
| Flask application | `smart_home_v2/app.py` |
| Dashboard HTML | `smart_home_v2/templates/index.html` |
| Dashboard JavaScript | `smart_home_v2/static/dashboard.js` |
| Dashboard stylesheet | `smart_home_v2/static/style.css` |
| MQTT collector | `smart_home_v2/mqtt_collector.py` |
| Sensor processor | `smart_home_v2/sensor_processor.py` |
| Device health logic | `smart_home_v2/device_health.py` |

The dashboard brings together the following information:

1. Environmental monitoring, including temperature and humidity readings.
2. ESP32 device health and data freshness.
3. Recorded network traffic classification and potential anomaly information from the existing Session 4 integration.

### 4. Initial Inspection and API Verification

The existing Flask application was inspected before modifying the frontend.

The following routes were tested using Flask's test client:

| Route | HTTP status |
|---|---:|
| `/` | 200 |
| `/health` | 200 |
| `/api/readings` | 200 |
| `/api/device-health` | 200 |
| `/api/network-ids` | 200 |

All five routes returned HTTP 200 during verification.

The dashboard backend and its existing API structure were retained.

### 5. Offline-Compatible Chart Implementation

During inspection, the dashboard was found to load Chart.js from an external jsDelivr CDN:

`https://cdn.jsdelivr.net/npm/chart.js`

The existing JavaScript used the Chart.js `Chart` constructor to initialize the temperature and humidity charts. This created an external frontend dependency.

To remove this dependency, the chart creation logic was replaced with native JavaScript canvas drawing.

The replacement implementation:

- Obtains the existing HTML canvas elements.
- Uses the browser's 2D canvas rendering context.
- Draws horizontal grid lines and value labels.
- Draws the sensor trend line.
- Displays a filled area beneath the trend line.
- Displays selected time labels along the horizontal axis.
- Adjusts the canvas dimensions according to the displayed container and device pixel ratio.
- Handles the absence of valid readings.

The existing chart update functions were retained. They continue to update the temperature and humidity chart data using the existing sensor history returned by the Flask API.

The HTML canvas elements and existing chart container styling were retained.

### 6. Dashboard Integration

The following dashboard functions and sections were retained:

| Dashboard section | Function |
|---|---|
| Environmental readings | Displays temperature, humidity and total readings |
| Device Health | Displays device status, last successful reading, reading age and interruption duration |
| Temperature history | Displays historical temperature readings |
| Humidity history | Displays historical humidity readings |
| Network Intrusion Detection | Displays recorded network flow statistics and potential anomalies |

The existing refresh functions continue to request data from the Flask API.

The Network IDS dashboard continues to read the existing recorded Session 4 results. No new anomaly-detection model was trained during this session.

### 7. Browser Verification

The modified dashboard was opened in a browser and visually inspected.

The following observations were made:

- The environmental overview rendered.
- The temperature chart rendered.
- The humidity chart rendered.
- The Device Health section rendered.
- The Network Intrusion Detection section displayed recorded flow statistics and anomaly records.
- The dashboard's CSS and JavaScript were loaded from the Raspberry Pi.
- The readings and network IDS API requests returned HTTP 200 in the browser.

The browser Network panel showed local requests for the dashboard stylesheet, JavaScript and API endpoints.

The visible browser extension resource requests were separate from the Flask dashboard resources.

### 8. Generated and Modified Files

The following existing files were modified:

- `smart_home_v2/static/dashboard.js`
- `smart_home_v2/templates/index.html`

The following original-file backups were created before modification:

- `smart_home_v2/static/dashboard.js.session7_backup`
- `smart_home_v2/templates/index.html.session7_backup`

The external Chart.js script reference was removed from the HTML.

The replacement canvas drawing logic was added to the dashboard JavaScript.

### 9. Operational Observations and Limitations

#### 9.1 Sensor data freshness

During browser verification, the dashboard displayed:

- Temperature: 27.9 °C
- Humidity: 59.0%
- Total readings: 3,459

The device health section displayed `STALE` and the environmental overview displayed `Sensor unavailable`.

The displayed readings were historical and must not be described as live sensor measurements.

#### 9.2 Network IDS records

The dashboard displayed recorded network IDS information, including:

- Total recorded flows: 4,992
- Potential anomalies: 128
- Normal traffic records: 3,855
- Potential anomaly rate: 2.56%
- Mean inference latency: 11.282 ms

These values represent the recorded dashboard results observed during browser verification. They are not evidence of live network traffic processing during that browser session.

The existing provisional threshold and unverified-anomaly interpretation remain applicable. Potential anomalies must not be described as confirmed attacks.

#### 9.3 Offline verification limitation

The external Chart.js dependency was removed, and the browser successfully loaded the dashboard's visible local resources and API endpoints from the Raspberry Pi.

However, a complete internet-disconnection test was not performed. The Raspberry Pi was accessed through SSH over Ethernet, and disconnecting Ethernet would also interrupt that management connection.

Therefore, the implementation is described as removing the identified external chart-library dependency and using locally served dashboard resources. Full offline operation has not yet been independently demonstrated by a complete internet-disconnection test.

#### 9.4 JavaScript syntax verification limitation

A JavaScript syntax check using `node --check` was attempted, but Node.js was not installed on the Raspberry Pi. No package was installed solely for this check.

Browser rendering and API request verification were completed instead.

### 10. Conclusion

Session 7 implemented an offline-compatible frontend improvement for the existing unified Smart Home Dashboard.

The external Chart.js dependency was removed and replaced with native JavaScript canvas rendering. The existing Flask application, environmental monitoring views, device health section and Session 4 Network IDS dashboard integration were retained.

All five Flask routes returned HTTP 200 during verification, and the dashboard rendered successfully in the browser using resources served by the Raspberry Pi.

The implementation and browser verification are complete. A full internet-disconnection test remains pending and must be recorded as a limitation rather than a completed test.

**Session 7 implementation status: Frontend implementation and browser verification completed; full offline test pending.**
