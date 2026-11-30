
const temperatureElement = document.getElementById("temperature");
const humidityElement = document.getElementById("humidity");
const totalElement = document.getElementById("totalReadings");
const deviceElement = document.getElementById("deviceId");
const updatedElement = document.getElementById("lastUpdated");
const statusElement = document.getElementById("connectionStatus");
const statusDot = document.getElementById("statusDot");

const healthStatus = document.getElementById("healthStatus");
const healthDot = document.getElementById("healthDot");
const healthLastSeen = document.getElementById("healthLastSeen");
const healthAge = document.getElementById("healthAge");
const healthInterruption = document.getElementById("healthInterruption");

function createSensorChart(canvasId, label, color, unit) {
    const canvas = document.getElementById(canvasId);

    if (!canvas) {
        throw new Error(`Chart canvas not found: ${canvasId}`);
    }

    const context = canvas.getContext("2d");

    if (!context) {
        throw new Error(`Canvas context unavailable: ${canvasId}`);
    }

    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.display = "block";

    const chart = {
        data: {
            labels: [],
            datasets: [{ label, data: [] }]
        },

        update() {
            const width = canvas.clientWidth;
            const height = canvas.clientHeight;

            if (!width || !height) return;

            const ratio = window.devicePixelRatio || 1;

            canvas.width = Math.round(width * ratio);
            canvas.height = Math.round(height * ratio);

            context.setTransform(ratio, 0, 0, ratio, 0, 0);
            context.clearRect(0, 0, width, height);

            const values = this.data.datasets[0].data;
            const labels = this.data.labels;

            const left = 48;
            const right = 14;
            const top = 14;
            const bottom = 32;

            const plotWidth = width - left - right;
            const plotHeight = height - top - bottom;

            if (plotWidth <= 0 || plotHeight <= 0) return;

            context.font = "11px Arial";
            context.textBaseline = "middle";

            const validValues = values
                .map(Number)
                .filter(Number.isFinite);

            if (validValues.length === 0) {
                context.fillStyle = "#91a1b2";
                context.textAlign = "center";
                context.fillText(
                    "No readings available",
                    width / 2,
                    height / 2
                );
                return;
            }

            let minimum = Math.min(...validValues);
            let maximum = Math.max(...validValues);

            if (minimum === maximum) {
                minimum -= 1;
                maximum += 1;
            }

            const padding = (maximum - minimum) * 0.12;
            minimum -= padding;
            maximum += padding;

            const yPosition = value =>
                top + ((maximum - value) / (maximum - minimum)) * plotHeight;

            // Horizontal grid and Y-axis labels
            context.strokeStyle = "rgba(145, 161, 178, 0.14)";
            context.lineWidth = 1;
            context.fillStyle = "#91a1b2";
            context.textAlign = "right";

            for (let i = 0; i <= 4; i++) {
                const value = maximum - (i / 4) * (maximum - minimum);
                const y = top + (i / 4) * plotHeight;

                context.beginPath();
                context.moveTo(left, y);
                context.lineTo(width - right, y);
                context.stroke();

                context.fillText(
                    `${value.toFixed(1)}${unit}`,
                    left - 8,
                    y
                );
            }

            const points = values
                .map((value, index) => ({
                    value: Number(value),
                    index
                }))
                .filter(point => Number.isFinite(point.value));

            const xPosition = index => {
                const denominator = Math.max(values.length - 1, 1);
                return left + (index / denominator) * plotWidth;
            };

            // Filled area below the line
            if (points.length > 0) {
                context.beginPath();

                points.forEach((point, index) => {
                    const x = xPosition(point.index);
                    const y = yPosition(point.value);

                    if (index === 0) {
                        context.moveTo(x, y);
                    } else {
                        context.lineTo(x, y);
                    }
                });

                const lastX = xPosition(points[points.length - 1].index);
                const firstX = xPosition(points[0].index);

                context.lineTo(lastX, top + plotHeight);
                context.lineTo(firstX, top + plotHeight);
                context.closePath();

                context.fillStyle = "rgba(85, 182, 165, 0.10)";
                context.fill();

                // Sensor trend line
                context.beginPath();

                points.forEach((point, index) => {
                    const x = xPosition(point.index);
                    const y = yPosition(point.value);

                    if (index === 0) {
                        context.moveTo(x, y);
                    } else {
                        context.lineTo(x, y);
                    }
                });

                context.strokeStyle = color;
                context.lineWidth = 2;
                context.lineJoin = "round";
                context.lineCap = "round";
                context.stroke();
            }

            // Time labels, limited to seven positions
            context.fillStyle = "#91a1b2";
            context.textAlign = "center";

            const labelCount = Math.min(labels.length, 7);

            for (let i = 0; i < labelCount; i++) {
                const index = labelCount === 1
                    ? 0
                    : Math.round(
                        i * (labels.length - 1) / (labelCount - 1)
                    );

                const x = xPosition(index);
                const labelText = labels[index] || "";

                context.fillText(
                    labelText,
                    x,
                    top + plotHeight + 17
                );
            }
        }
    };

    return chart;
}
const temperatureChart = createSensorChart(
    "temperatureChart", "Temperature", "#55b6a5", "°C"
);

const humidityChart = createSensorChart(
    "humidityChart", "Humidity", "#83a9c5", "%"
);

function showConnection(isOnline, message) {
    statusElement.textContent = message;
    statusDot.className = "status-dot " + (isOnline ? "online" : "offline");
}

function updateDeviceHealth(health) {
    if (!health) return;

    const status = health.status || "WAITING";
    healthStatus.textContent = status;

    healthDot.className = "status-dot";

    if (status === "ONLINE") {
        healthDot.classList.add("online");
    } else if (status === "STALE") {
        healthDot.classList.add("offline");
    } else {
        healthDot.classList.add("offline");
    }

    healthLastSeen.textContent = health.last_seen
        ? new Date(health.last_seen).toLocaleTimeString()
        : "--";

    healthAge.textContent = health.age_seconds !== null
        ? `${health.age_seconds} seconds`
        : "--";

    healthInterruption.textContent =
        status === "STALE" && health.interruption_seconds !== null
            ? `${health.interruption_seconds} seconds`
            : "0 seconds";
}

function updateCharts(history) {
    const labels = history.map(item =>
        new Date(item.received_at).toLocaleTimeString()
    );

    temperatureChart.data.labels = labels;
    temperatureChart.data.datasets[0].data =
        history.map(item => item.temperature_c);
    temperatureChart.update("none");

    humidityChart.data.labels = labels;
    humidityChart.data.datasets[0].data =
        history.map(item => item.humidity_pct);
    humidityChart.update("none");
}

async function refreshDashboard() {
    try {
        const response = await fetch("/api/readings", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Dashboard API unavailable");
        }

        const data = await response.json();

        totalElement.textContent = data.total_readings;
        deviceElement.textContent = data.device_id;

        updateDeviceHealth(data.device_health);

        if (!data.latest) {
            temperatureElement.textContent = "--";
            humidityElement.textContent = "--";
            updatedElement.textContent = "Waiting for data";
            showConnection(false, "Waiting for sensor");
            return;
        }

        const latest = data.latest;
        const latestTime = new Date(latest.received_at);

        temperatureElement.textContent = latest.temperature_c.toFixed(1);
        humidityElement.textContent = latest.humidity_pct.toFixed(1);
        updatedElement.textContent = latestTime.toLocaleTimeString();

        const isOnline = data.device_health?.status === "ONLINE";

        showConnection(
            isOnline,
            isOnline ? "Sensor online" : "Sensor unavailable"
        );

        updateCharts(data.history);

    } catch (error) {
        showConnection(false, "Dashboard connection error");
        console.error("Dashboard refresh failed:", error);
    }
}

refreshDashboard();
setInterval(refreshDashboard, 2000);


/* Network IDS dashboard: read-only recorded results */

const networkTotalFlows = document.getElementById("networkTotalFlows");
const networkNormalFlows = document.getElementById("networkNormalFlows");
const networkAnomalyCount = document.getElementById("networkAnomalyCount");
const networkLatency = document.getElementById("networkLatency");
const networkAnomalyRate = document.getElementById("networkAnomalyRate");
const networkDataStatus = document.getElementById("networkDataStatus");
const networkAnomalyRows = document.getElementById("networkAnomalyRows");

function addNetworkCell(row, value) {
    const cell = document.createElement("td");
    cell.textContent = value ?? "--";
    row.appendChild(cell);
    return cell;
}

async function refreshNetworkIDS() {
    try {
        const response = await fetch("/api/network-ids", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Network IDS API unavailable");
        }

        const data = await response.json();

        if (data.status !== "available") {
            throw new Error(data.message || "Network IDS data unavailable");
        }

        networkTotalFlows.textContent = data.total_flows ?? 0;
        networkNormalFlows.textContent = data.predictions?.NORMAL ?? 0;
        networkAnomalyCount.textContent = data.anomaly_count ?? 0;

        networkLatency.textContent =
            data.mean_inference_ms !== null
                ? `${data.mean_inference_ms} ms`
                : "--";

        networkAnomalyRate.textContent =
            `${data.anomaly_percentage ?? 0}%`;

        networkDataStatus.textContent =
            `Last processed: ${data.latest_processed_at || "--"}`;

        networkAnomalyRows.replaceChildren();

        const anomalies = data.recent_anomalies || [];

        if (anomalies.length === 0) {
            const row = document.createElement("tr");
            const cell = addNetworkCell(row, "No potential anomalies recorded");
            cell.colSpan = 7;
            networkAnomalyRows.appendChild(row);
        } else {
            anomalies.slice().reverse().forEach(item => {
                const row = document.createElement("tr");

                addNetworkCell(row, item.capture_index);
                addNetworkCell(row, item.src_ip);
                addNetworkCell(row, item.dst_ip);
                addNetworkCell(row, item.protocol?.toUpperCase());
                addNetworkCell(row, item.dst_port);
                addNetworkCell(row, item.anomaly_score);

                const statusCell = addNetworkCell(row, "Unverified anomaly");
                statusCell.classList.add("anomaly-label");

                networkAnomalyRows.appendChild(row);
            });
        }

    } catch (error) {
        networkDataStatus.textContent = "Network IDS data unavailable";
        console.error("Network IDS refresh failed:", error);
    }
}

refreshNetworkIDS();
setInterval(refreshNetworkIDS, 5000);
