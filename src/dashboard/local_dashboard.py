import csv
import io
import json
import time
import os
import shutil
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[2]

FLOW_FILE = ROOT / "live_sessions/session_20261119_01/flows.csv"
RESULT_FILE = ROOT / "live_sessions/session_20261119_01/results.csv"

HOST = "0.0.0.0"
PORT = 8000
REFRESH_SECONDS = 3


def read_csv_file(path):
    if not path.exists():
        return [], {"exists": False, "modified": None}

    try:
        raw = path.read_bytes()

        # Ignore a partially written final CSV row.
        if b"\n" in raw:
            raw = raw[:raw.rfind(b"\n") + 1]
        else:
            return [], {
                "exists": True,
                "modified": path.stat().st_mtime
            }

        content = raw.decode("utf-8-sig", errors="replace")
        rows = list(csv.DictReader(io.StringIO(content)))

        return rows, {
            "exists": True,
            "modified": path.stat().st_mtime
        }
    except Exception as exc:
        return [], {
            "exists": path.exists(),
            "modified": None,
            "error": str(exc)
        }


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None




# System Health: readings are collected from the Raspberry Pi itself.
_CPU_PREVIOUS = None


def cpu_usage():
    global _CPU_PREVIOUS
    try:
        values = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        values = [int(v) for v in values]
        idle = values[3] + values[4]
        total = sum(values)

        previous = _CPU_PREVIOUS
        _CPU_PREVIOUS = (idle, total)

        if previous is None:
            return None

        idle_delta = idle - previous[0]
        total_delta = total - previous[1]

        if total_delta <= 0:
            return None

        return round(100 * (1 - idle_delta / total_delta), 1)
    except Exception:
        return None


def memory_usage():
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            info[key] = int(value.strip().split()[0]) * 1024

        total = info.get("MemTotal", 0)
        available = info.get("MemAvailable", 0)
        swap_total = info.get("SwapTotal", 0)
        swap_free = info.get("SwapFree", 0)

        return {
            "total_mb": round(total / 1048576, 1),
            "available_mb": round(available / 1048576, 1),
            "used_percent": (
                round((total - available) * 100 / total, 1)
                if total else None
            ),
            "swap_total_mb": round(swap_total / 1048576, 1),
            "swap_used_mb": round((swap_total - swap_free) / 1048576, 1)
        }
    except Exception:
        return {}


def cpu_temperature():
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return round(int(thermal.read_text().strip()) / 1000, 1)
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["vcgencmd", "measure_temp"],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            value = result.stdout.strip().split("=")[1].split("'")[0]
            return float(value)
    except Exception:
        pass

    return None


def process_status(script_name):
    found = []
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes().replace(
                    b"\x00", b" "
                ).decode(errors="ignore")
                if script_name in cmdline:
                    found.append(int(entry.name))
            except (OSError, PermissionError):
                continue
    except Exception:
        return {"status": "UNKNOWN", "pids": []}

    return {
        "status": "RUNNING" if found else "STOPPED",
        "pids": found
    }


def system_health():
    try:
        uptime_seconds = float(
            Path("/proc/uptime").read_text().split()[0]
        )
        uptime = {
            "seconds": int(uptime_seconds),
            "display": (
                f"{int(uptime_seconds // 86400)}d "
                f"{int(uptime_seconds % 86400 // 3600)}h "
                f"{int(uptime_seconds % 3600 // 60)}m"
            )
        }
    except Exception:
        uptime = {"seconds": None, "display": "Unknown"}

    try:
        disk = shutil.disk_usage(ROOT)
        disk_data = {
            "total_gb": round(disk.total / 1e9, 2),
            "free_gb": round(disk.free / 1e9, 2),
            "used_percent": round(disk.used * 100 / disk.total, 1)
        }
    except Exception:
        disk_data = {}

    try:
        interface = Path("/sys/class/net/eth0/operstate").read_text().strip()
    except Exception:
        interface = "UNKNOWN"

    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        load = []

    return {
        "cpu_percent": cpu_usage(),
        "cpu_temperature": cpu_temperature(),
        "load_average": load,
        "memory": memory_usage(),
        "disk": disk_data,
        "uptime": uptime,
        "interface": interface.upper(),
        "processes": {
            "extractor": process_status(
                "live_session_feature_extractor.py"
            ),
            "monitor": process_status(
                "live_session_anomaly_monitor.py"
            ),
            "dashboard": process_status("local_dashboard.py")
        }
    }


def build_status():
    flows, flow_file_status = read_csv_file(FLOW_FILE)
    results, result_file_status = read_csv_file(RESULT_FILE)

    counts = {
        "NORMAL": 0,
        "ANOMALY": 0,
        "EXCLUDED": 0,
        "INVALID": 0
    }

    anomalies = []
    recent = []
    protocols = {}

    for row in results:
        prediction = str(row.get("prediction", "")).strip().upper()
        error = str(row.get("error_reason", "")).strip()

        if error or prediction in ("ERROR", "INVALID"):
            counts["INVALID"] += 1
        elif prediction in counts:
            counts[prediction] += 1

        protocol = row.get("protocol", "Unknown") or "Unknown"
        protocols[protocol] = protocols.get(protocol, 0) + 1

        if prediction == "ANOMALY":
            anomalies.append(row)

        recent.append(row)

    latest = recent[-15:][::-1]
    latest_anomalies = anomalies[-15:][::-1]

    capture_count = len(flows)
    result_count = len(results)

    threshold_values = [
        safe_float(row.get("threshold"))
        for row in results
        if safe_float(row.get("threshold")) is not None
    ]

    score_values = [
        safe_float(row.get("anomaly_score"))
        for row in results
        if safe_float(row.get("anomaly_score")) is not None
    ]

    def file_age(info):
        modified = info.get("modified")
        if modified is None:
            return None
        return max(0, round(time.time() - modified))

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": system_health(),
        "capture_records": capture_count,
        "prediction_records": result_count,
        "pending_records": max(0, capture_count - result_count),
        "unmatched_predictions": max(0, result_count - capture_count),
        "counts": counts,
        "anomaly_percentage": (
            round(counts["ANOMALY"] * 100 / result_count, 2)
            if result_count else 0
        ),
        "threshold": threshold_values[-1] if threshold_values else None,
        "latest_score": score_values[-1] if score_values else None,
        "protocols": protocols,
        "recent_events": latest,
        "recent_anomalies": latest_anomalies,
        "files": {
            "capture": {
                **flow_file_status,
                "age_seconds": file_age(flow_file_status)
            },
            "predictions": {
                **result_file_status,
                "age_seconds": file_age(result_file_status)
            }
        }
    }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Home Network Security</title>
<style>
:root {
    color-scheme: dark;
    --bg: #0b1220;
    --panel: #121e30;
    --panel2: #17263a;
    --border: #26374d;
    --text: #e8eef7;
    --muted: #91a3b9;
    --teal: #20c6b4;
    --red: #ff6b72;
    --yellow: #f4c66a;
}
* { box-sizing: border-box; }
body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Arial, sans-serif;
}
header {
    padding: 24px 5%;
    background: #101c2e;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
h1 { margin: 0; font-size: 23px; }
h2 { font-size: 17px; margin: 0 0 17px; }
.subtitle { color: var(--muted); font-size: 12px; margin-top: 7px; }
.status { color: var(--teal); font-size: 13px; }

.health-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
}
.health-item {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 14px;
    min-width: 0;
}
.health-value {
    font-size: 21px;
    font-weight: bold;
    margin: 8px 0 4px;
}
.health-label {
    color: var(--muted);
    font-size: 12px;
}
.service-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 11px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
}
.service-running { color: var(--teal); }
.service-stopped { color: var(--red); }
.service-unknown { color: var(--yellow); }
main { max-width: 1500px; margin: auto; padding: 25px 5%; }
.section { margin-top: 27px; }
.grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 15px;
}
.card, .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 19px;
    min-width: 0;
}
.metric { font-size: 29px; font-weight: 700; margin: 12px 0 5px; }
.metric-label { color: var(--muted); font-size: 13px; }
.teal { color: var(--teal); }
.red { color: var(--red); }
.yellow { color: var(--yellow); }
.muted { color: var(--muted); }
.panel { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td {
    padding: 12px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
}
th { color: var(--muted); font-weight: 600; }
.tag {
    display: inline-block;
    padding: 4px 8px;
    border-radius: 20px;
    background: var(--panel2);
    font-size: 11px;
}
.tag-normal { color: var(--teal); }
.tag-anomaly { color: var(--red); }
.tag-excluded { color: var(--yellow); }
.pipeline {
    display: grid;
    grid-template-columns: repeat(6, minmax(120px, 1fr));
    gap: 9px;
}
.step {
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 15px 10px;
    border-radius: 9px;
    text-align: center;
    font-size: 12px;
}
.step span { display: block; color: var(--teal); margin-bottom: 8px; }
.two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
}
.bar-row {
    display: grid;
    grid-template-columns: 90px 1fr 40px;
    gap: 10px;
    align-items: center;
    margin: 13px 0;
    font-size: 12px;
}
.bar-bg { background: var(--panel2); height: 9px; border-radius: 8px; overflow: hidden; }
.bar { background: var(--teal); height: 100%; }
.footer { color: var(--muted); font-size: 11px; margin-top: 28px; }
@media(max-width: 850px) {
    .grid { grid-template-columns: repeat(2, 1fr); }
    .pipeline { grid-template-columns: repeat(3, 1fr); }
    .two-col { grid-template-columns: 1fr; }
}
@media(max-width: 480px) {
    .grid { grid-template-columns: 1fr 1fr; gap: 8px; }
    .card { padding: 12px; }
    .metric { font-size: 23px; }
    .pipeline { grid-template-columns: repeat(2, 1fr); }
}
</style>
</head>
<body>
<header>
    <div>
        <h1>Smart Home Network Security</h1>
        <div class="subtitle">RASPBERRY PI EDGE GATEWAY · LOCAL NETWORK MONITORING</div>
    </div>
    <div class="status" id="connection">Connecting to monitoring data...</div>
</header>

<main>
    <section class="grid">
        <div class="card">
            <div class="metric-label">Captured Flows</div>
            <div class="metric" id="captured">—</div>
            <div class="metric-label">Network flow records</div>
        </div>
        <div class="card">
            <div class="metric-label">Normal Traffic</div>
            <div class="metric teal" id="normal">—</div>
            <div class="metric-label">Classified as normal</div>
        </div>
        <div class="card">
            <div class="metric-label">Anomaly Alerts</div>
            <div class="metric red" id="anomalies">—</div>
            <div class="metric-label">Flagged by the model</div>
        </div>
        <div class="card">
            <div class="metric-label">Excluded Records</div>
            <div class="metric yellow" id="excluded">—</div>
            <div class="metric-label">Excluded by monitoring logic</div>
        </div>
    </section>

    <section class="section panel">
        <h2>Detection Pipeline</h2>
        <div class="pipeline">
            <div class="step"><span>01</span>Packet Capture</div>
            <div class="step"><span>02</span>Flow Extraction</div>
            <div class="step"><span>03</span>Feature Engineering</div>
            <div class="step"><span>04</span>Preprocessing</div>
            <div class="step"><span>05</span>Isolation Forest</div>
            <div class="step"><span>06</span>Event Logging</div>
        </div>
    </section>

    <section class="section grid">
        <div class="card">
            <div class="metric-label">Prediction Records</div>
            <div class="metric" id="predictions">—</div>
            <div class="metric-label">Processed by inference monitor</div>
        </div>
        <div class="card">
            <div class="metric-label">Pending Records</div>
            <div class="metric yellow" id="pending">—</div>
            <div class="metric-label">Capture minus predictions</div>
        </div>
        <div class="card">
            <div class="metric-label">Inference Errors</div>
            <div class="metric" id="invalid">—</div>
            <div class="metric-label">Records with errors</div>
        </div>
        <div class="card">
            <div class="metric-label">Configured Threshold</div>
            <div class="metric" id="threshold">—</div>
            <div class="metric-label">Isolation Forest decision threshold</div>
        </div>
    </section>

    <section class="section two-col">
        <div class="panel">
            <h2>Traffic Protocol Distribution</h2>
            <div id="protocols" class="muted">Waiting for data...</div>
        </div>
        <div class="panel">
            <h2>Latest Anomaly Events</h2>
            <div id="anomaly-list" class="muted">No anomaly records available.</div>
        </div>
    </section>

    <section class="section panel">
        <h2>Recent Network Events</h2>
        <table>
            <thead><tr>
                <th>Capture ID</th><th>Time</th><th>Source</th>
                <th>Destination</th><th>Protocol</th>
                <th>Prediction</th><th>Score</th>
            </tr></thead>
            <tbody id="events">
                <tr><td colspan="7">Waiting for records...</td></tr>
            </tbody>
        </table>
    </section>


    <section class="section panel">
        <h2>Raspberry Pi System Health</h2>
        <div class="health-grid">
            <div class="health-item">
                <div class="health-label">CPU Usage</div>
                <div class="health-value" id="cpu-usage">—</div>
                <div class="health-label">Current utilization</div>
            </div>
            <div class="health-item">
                <div class="health-label">CPU Temperature</div>
                <div class="health-value" id="cpu-temp">—</div>
                <div class="health-label">Processor temperature</div>
            </div>
            <div class="health-item">
                <div class="health-label">Available RAM</div>
                <div class="health-value" id="ram-available">—</div>
                <div class="health-label" id="ram-detail">Memory status</div>
            </div>
            <div class="health-item">
                <div class="health-label">Disk Usage</div>
                <div class="health-value" id="disk-usage">—</div>
                <div class="health-label" id="disk-detail">Storage status</div>
            </div>
            <div class="health-item">
                <div class="health-label">Swap Used</div>
                <div class="health-value" id="swap-used">—</div>
                <div class="health-label">Virtual memory</div>
            </div>
            <div class="health-item">
                <div class="health-label">System Uptime</div>
                <div class="health-value" id="system-uptime">—</div>
                <div class="health-label">Since last boot</div>
            </div>
            <div class="health-item">
                <div class="health-label">Network Interface</div>
                <div class="health-value" id="interface-status">—</div>
                <div class="health-label">eth0</div>
            </div>
            <div class="health-item">
                <div class="health-label">Load Average</div>
                <div class="health-value" id="load-average">—</div>
                <div class="health-label">1, 5 and 15 minutes</div>
            </div>
        </div>

        <h2 style="margin-top:22px">Service Status</h2>
        <div id="service-status" class="muted">Checking services...</div>
        <div class="subtitle" id="health-updated"></div>
    </section>

    <section class="section panel">
        <h2>Data Source Health</h2>
        <div id="files" class="muted">Checking data files...</div>
        <div class="subtitle" id="updated"></div>
    </section>

    <div class="footer">
        Local network monitoring · Isolation Forest anomaly detection ·
        Dashboard refreshes automatically every 3 seconds.
        An anomaly is a model flag, not proof of a confirmed cyberattack.
    </div>
</main>

<script>
function el(id) { return document.getElementById(id); }

function safe(value) {
    return value === null || value === undefined || value === "" ? "—" : String(value);
}

function tag(prediction) {
    const p = String(prediction || "").toUpperCase();
    let cls = "tag";
    if (p === "NORMAL") cls += " tag-normal";
    else if (p === "ANOMALY") cls += " tag-anomaly";
    else if (p === "EXCLUDED") cls += " tag-excluded";
    return '<span class="' + cls + '">' + safe(p) + '</span>';
}

function renderTable(rows) {
    const body = el("events");
    body.replaceChildren();

    if (!rows.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 7;
        td.textContent = "No prediction records available.";
        tr.appendChild(td);
        body.appendChild(tr);
        return;
    }

    rows.forEach(row => {
        const tr = document.createElement("tr");
        const values = [
            row.capture_index,
            row.timestamp,
            (safe(row.src_ip) + ":" + safe(row.src_port)),
            (safe(row.dst_ip) + ":" + safe(row.dst_port)),
            row.protocol,
            row.prediction,
            row.anomaly_score
        ];

        values.forEach((value, index) => {
            const td = document.createElement("td");
            if (index === 5) {
                td.innerHTML = tag(value);
            } else {
                td.textContent = safe(value);
            }
            tr.appendChild(td);
        });
        body.appendChild(tr);
    });
}

function renderAnomalies(rows) {
    const container = el("anomaly-list");
    container.replaceChildren();

    if (!rows.length) {
        container.textContent = "No anomaly records available.";
        return;
    }

    rows.forEach(row => {
        const item = document.createElement("div");
        item.style.padding = "10px 0";
        item.style.borderBottom = "1px solid #26374d";

        const title = document.createElement("div");
        title.style.color = "#ff6b72";
        title.style.fontWeight = "bold";
        title.textContent = "Anomaly · " + safe(row.timestamp);

        const detail = document.createElement("div");
        detail.className = "subtitle";
        detail.textContent =
            safe(row.src_ip) + ":" + safe(row.src_port) +
            " → " + safe(row.dst_ip) + ":" + safe(row.dst_port) +
            " · Score: " + safe(row.anomaly_score);

        item.append(title, detail);
        container.appendChild(item);
    });
}

function renderProtocols(protocols) {
    const container = el("protocols");
    container.replaceChildren();

    const entries = Object.entries(protocols || {});
    if (!entries.length) {
        container.textContent = "No protocol records available.";
        return;
    }

    const max = Math.max(...entries.map(x => x[1]), 1);
    entries.sort((a, b) => b[1] - a[1]);

    entries.forEach(([name, count]) => {
        const row = document.createElement("div");
        row.className = "bar-row";

        const label = document.createElement("span");
        label.textContent = name;

        const bg = document.createElement("div");
        bg.className = "bar-bg";

        const bar = document.createElement("div");
        bar.className = "bar";
        bar.style.width = (count / max * 100) + "%";
        bg.appendChild(bar);

        const number = document.createElement("span");
        number.textContent = count;

        row.append(label, bg, number);
        container.appendChild(row);
    });
}

function renderFiles(files) {
    const container = el("files");
    container.replaceChildren();

    [
        ["Capture CSV", files.capture],
        ["Prediction CSV", files.predictions]
    ].forEach(([name, info]) => {
        const line = document.createElement("div");
        line.style.margin = "8px 0";
        line.textContent = name + ": " +
            (info.exists ? "Available" : "Missing") +
            (info.age_seconds !== null && info.age_seconds !== undefined
                ? " · Last modified " + info.age_seconds + " seconds ago"
                : "");
        container.appendChild(line);
    });
}


function renderSystem(system) {
    const memory = system.memory || {};
    const disk = system.disk || {};
    const uptime = system.uptime || {};

    el("cpu-usage").textContent =
        system.cpu_percent === null ? "Collecting..." : system.cpu_percent + "%";

    el("cpu-temp").textContent =
        system.cpu_temperature === null
            ? "Unavailable" : system.cpu_temperature + "°C";

    el("ram-available").textContent =
        memory.available_mb === undefined ? "—" : memory.available_mb + " MB";

    el("ram-detail").textContent =
        memory.used_percent === undefined
            ? "Memory unavailable" : memory.used_percent + "% used";

    el("disk-usage").textContent =
        disk.used_percent === undefined ? "—" : disk.used_percent + "%";

    el("disk-detail").textContent =
        disk.free_gb === undefined ? "Storage unavailable"
            : disk.free_gb + " GB free of " + disk.total_gb + " GB";

    el("swap-used").textContent =
        memory.swap_used_mb === undefined ? "—" : memory.swap_used_mb + " MB";

    el("system-uptime").textContent = uptime.display || "Unknown";
    el("interface-status").textContent = system.interface || "Unknown";
    el("load-average").textContent =
        (system.load_average || []).join(" / ") || "Unavailable";

    const services = [
        ["Packet extractor", system.processes.extractor],
        ["Anomaly monitor", system.processes.monitor],
        ["Dashboard server", system.processes.dashboard]
    ];

    const container = el("service-status");
    container.replaceChildren();

    services.forEach(([name, info]) => {
        const row = document.createElement("div");
        row.className = "service-row";

        const label = document.createElement("span");
        label.textContent = name;

        const state = document.createElement("strong");
        const status = (info && info.status) || "UNKNOWN";
        state.textContent = status;
        state.className = status === "RUNNING"
            ? "service-running"
            : status === "STOPPED" ? "service-stopped" : "service-unknown";

        row.append(label, state);
        container.appendChild(row);
    });

    el("health-updated").textContent =
        "System readings refreshed: " + new Date().toLocaleTimeString();
}

async function refresh() {
    try {
        const response = await fetch("/api/status", {cache: "no-store"});
        if (!response.ok) throw new Error("HTTP " + response.status);
        const data = await response.json();

        el("captured").textContent = data.capture_records;
        el("normal").textContent = data.counts.NORMAL;
        el("anomalies").textContent = data.counts.ANOMALY;
        el("excluded").textContent = data.counts.EXCLUDED;
        el("predictions").textContent = data.prediction_records;
        el("pending").textContent = data.pending_records;
        el("invalid").textContent = data.counts.INVALID;
        el("threshold").textContent =
            data.threshold === null ? "—" : Number(data.threshold).toFixed(6);

        renderTable(data.recent_events);
        renderAnomalies(data.recent_anomalies);
        renderProtocols(data.protocols);
        renderFiles(data.files);
        renderSystem(data.system);

        el("connection").textContent = "● Dashboard connected";
        el("updated").textContent =
            "Last dashboard refresh: " + data.generated_at;
    } catch (error) {
        el("connection").textContent = "● Data connection unavailable";
        el("connection").style.color = "#ff6b72";
    }
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            payload = json.dumps(build_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path in ("/", "/index.html"):
            payload = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404, "Not found")

    def log_message(self, format, *args):
        print("[Dashboard]", format % args)


if __name__ == "__main__":
    print("Smart Home Network Security Dashboard")
    print("Capture file:", FLOW_FILE)
    print("Prediction file:", RESULT_FILE)
    print("Dashboard URL: http://<RASPBERRY_PI_IP>:8000")
    print("Press Ctrl+C to stop.")

    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()
