# Session 7 Evidence Record
## Offline Operation and Unified Smart Home Dashboard

### Session Information

- Session: 7
- Title: Offline Operation and Unified Smart Home Dashboard
- Implementation directory: `smart_home_v2/`
- Status: Frontend implementation and browser verification completed; full internet-disconnection test pending.

### Evidence Register

| Evidence ID | Evidence description | Evidence source | Status |
|---|---|---|---|
| E7-01 | Existing Flask dashboard application and route inspection | `smart_home_v2/app.py` | Available |
| E7-02 | Original dashboard JavaScript backup | `smart_home_v2/static/dashboard.js.session7_backup` | Available |
| E7-03 | Original dashboard HTML backup | `smart_home_v2/templates/index.html.session7_backup` | Available |
| E7-04 | Native JavaScript canvas chart implementation | `smart_home_v2/static/dashboard.js` | Available |
| E7-05 | Updated HTML without external Chart.js CDN reference | `smart_home_v2/templates/index.html` | Available |
| E7-06 | Dashboard CSS and existing chart container styling | `smart_home_v2/static/style.css` | Available |
| E7-07 | Flask test-client verification of five routes | Terminal output recorded during Session 7 | Available |
| E7-08 | Browser rendering of temperature and humidity charts | Browser screenshots shared during Session 7 | Observed |
| E7-09 | Browser rendering of Device Health section | Browser screenshot shared during Session 7 | Observed |
| E7-10 | Browser rendering of Network Intrusion Detection section | Browser screenshot shared during Session 7 | Observed |
| E7-11 | Browser Network panel showing local CSS, JavaScript and API requests | Browser screenshot shared during Session 7 | Observed |
| E7-12 | Full internet-disconnection test | Not performed | Pending |

### Flask API Verification

The Flask test client returned the following results:

| Route | HTTP status |
|---|---:|
| `/` | 200 |
| `/health` | 200 |
| `/api/readings` | 200 |
| `/api/device-health` | 200 |
| `/api/network-ids` | 200 |

All five tested routes returned HTTP 200.

### Frontend Dependency Verification

The following external Chart.js reference was removed:

`https://cdn.jsdelivr.net/npm/chart.js`

The browser Network panel showed successful local requests for:

- Dashboard stylesheet: `style.css`
- Dashboard JavaScript: `dashboard.js`
- Environmental readings API: `readings`
- Network IDS API: `network-ids`
- Main dashboard document

The visible local dashboard resources returned HTTP 200.

Some additional browser requests belonged to browser-extension resources and were not part of the Flask dashboard.

### Visual Verification

The following dashboard components were visually observed in the browser:

1. Environmental Overview.
2. Device Health.
3. Temperature history chart.
4. Humidity history chart.
5. Network Intrusion Detection.
6. Recorded potential anomaly table.

The charts rendered using the replacement native canvas implementation.

### Recorded Dashboard Values Observed

| Item | Observed value |
|---|---:|
| Temperature | 27.9 °C |
| Humidity | 59.0% |
| Total sensor readings | 3,459 |
| Device health status | STALE |
| Recorded network flows | 4,992 |
| Normal traffic records | 3,855 |
| Potential anomalies | 128 |
| Potential anomaly rate | 2.56% |
| Mean inference latency | 11.282 ms |

These values are observations from the browser screenshots. They are not presented as newly collected measurements.

### Evidence and Interpretation Notes

1. The existing Flask routes returned HTTP 200 during the test-client verification.
2. The dashboard stylesheet, JavaScript and API resources were successfully loaded from the Raspberry Pi.
3. The Chart.js CDN dependency was removed.
4. Temperature and humidity charts rendered successfully in the browser.
5. The device health section displayed STALE. The displayed sensor readings must therefore be treated as historical.
6. Network IDS values represent recorded results, not proof of live network monitoring during the browser test.
7. Potential anomalies are unverified unusual traffic records, not confirmed attacks.
8. A full internet-disconnection test was not performed. Local resource verification must not be presented as proof of a complete disconnected-network test.
9. Node.js was unavailable, so `node --check` could not be completed. No installation was performed for this check.

### Screenshot Checklist

Retain the original browser screenshots shared during Session 7 as supporting visual evidence:

- E7-S1: Environmental Overview and Device Health.
- E7-S2: Temperature and humidity history charts.
- E7-S3: Network Intrusion Detection dashboard.
- E7-S4: Browser Network panel showing local dashboard resources and API responses.

These screenshots were observed during the conversation. They should be copied into the project's evidence folder manually if local submission files are required. Do not describe them as stored in the project directory unless they have actually been copied there.

### Completion Statement

The Session 7 frontend changes, Flask API verification and browser rendering checks completed successfully. The external Chart.js dependency was removed and the existing dashboard functionality was retained.

The full internet-disconnection test remains pending. Session 7 should be considered implementation-complete, with this verification limitation explicitly recorded.

**Session 7 evidence record status: Prepared.**
