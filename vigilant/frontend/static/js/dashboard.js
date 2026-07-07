const state = {
  connected: false,
  monitoring: false,
};

const elements = {
  connectionBadge: document.getElementById("connection-badge"),
  fpsLabel: document.getElementById("fps-label"),
  liveFrame: document.getElementById("live-frame"),
  videoPlaceholder: document.getElementById("video-placeholder"),
  statusBanner: document.getElementById("status-banner"),
  startBtn: document.getElementById("start-btn"),
  stopBtn: document.getElementById("stop-btn"),
  refreshAlerts: document.getElementById("refresh-alerts"),
  alertsList: document.getElementById("alerts-list"),
  statTotal: document.getElementById("stat-total"),
  statHigh: document.getElementById("stat-high"),
  statMedium: document.getElementById("stat-medium"),
  statConfidence: document.getElementById("stat-confidence"),
  systemVersion: document.getElementById("system-version"),
};

let socket = null;

function setConnectionBadge(connected) {
  state.connected = connected;
  elements.connectionBadge.textContent = connected ? "Live Connected" : "Disconnected";
  elements.connectionBadge.className = `badge ${connected ? "badge-online" : "badge-offline"}`;
}

function setMonitoringUI(isRunning) {
  state.monitoring = isRunning;
  elements.startBtn.disabled = isRunning;
  elements.stopBtn.disabled = !isRunning;
}

function updateStatusBanner(payload) {
  const { status, person_detected, severity, message, confidence, fps } = payload;
  elements.fpsLabel.textContent = `FPS: ${fps ?? "--"}`;
  elements.statConfidence.textContent = Number(confidence || 0).toFixed(2);

  if (status === "running" && person_detected) {
    elements.statusBanner.className = "status-banner status-alert";
    elements.statusBanner.textContent = `INTRUSION DETECTED — ${severity} severity (${Number(confidence).toFixed(2)})`;
    return;
  }

  if (status === "running") {
    elements.statusBanner.className = "status-banner status-safe";
    elements.statusBanner.textContent = message || "Monitoring — no intrusion detected";
    return;
  }

  elements.statusBanner.className = "status-banner status-idle";
  elements.statusBanner.textContent = message || "System idle";
}

function showFrame(imageBase64) {
  elements.liveFrame.src = `data:image/jpeg;base64,${imageBase64}`;
  elements.liveFrame.style.display = "block";
  elements.videoPlaceholder.style.display = "none";
}

function renderAlerts(alerts) {
  if (!alerts.length) {
    elements.alertsList.innerHTML = '<li class="empty-state">No alerts recorded yet</li>';
    return;
  }

  elements.alertsList.innerHTML = alerts
    .map((alert) => {
      const severityClass = alert.severity === "HIGH" ? "severity-high" : "severity-medium";
      const thumb = alert.snapshot_url
        ? `<img class="alert-thumb" src="${alert.snapshot_url}" alt="Evidence snapshot" />`
        : "";
      return `
        <li class="alert-item">
          <div class="alert-top">
            <span class="alert-type ${severityClass}">${alert.alert_type}</span>
            <span class="alert-meta">${new Date(alert.timestamp).toLocaleString()}</span>
          </div>
          <div class="alert-meta">
            Confidence: ${Number(alert.confidence).toFixed(2)} · ${alert.camera_id} · ${alert.zone}
          </div>
          ${thumb}
        </li>
      `;
    })
    .join("");
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json();
}

async function loadHealth() {
  const health = await fetchJson("/api/health");
  elements.systemVersion.textContent = `v${health.version}`;
}

async function loadStats() {
  const stats = await fetchJson("/api/alerts/stats");
  elements.statTotal.textContent = stats.total_alerts;
  elements.statHigh.textContent = stats.high_severity_count;
  elements.statMedium.textContent = stats.medium_severity_count;
}

async function loadAlerts() {
  const alerts = await fetchJson("/api/alerts?limit=20");
  renderAlerts(alerts);
  await loadStats();
}

function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${protocol}://${window.location.host}/ws`);

  socket.addEventListener("open", () => setConnectionBadge(true));
  socket.addEventListener("close", () => {
    setConnectionBadge(false);
    setTimeout(connectWebSocket, 2000);
  });

  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "frame") {
      showFrame(message.payload.image);
    }
    if (message.type === "status") {
      updateStatusBanner(message.payload);
      setMonitoringUI(message.payload.status === "running");
    }
    if (message.type === "alert") {
      loadAlerts();
    }
  });
}

async function startMonitoring() {
  const result = await fetchJson("/api/detection/start", { method: "POST" });
  updateStatusBanner(result.state);
  setMonitoringUI(true);
}

async function stopMonitoring() {
  const result = await fetchJson("/api/detection/stop", { method: "POST" });
  updateStatusBanner(result.state);
  setMonitoringUI(false);
}

elements.startBtn.addEventListener("click", () => startMonitoring().catch(console.error));
elements.stopBtn.addEventListener("click", () => stopMonitoring().catch(console.error));
elements.refreshAlerts.addEventListener("click", () => loadAlerts().catch(console.error));

async function bootstrap() {
  await loadHealth();
  await loadAlerts();
  const status = await fetchJson("/api/detection/status");
  updateStatusBanner(status);
  setMonitoringUI(status.status === "running");
  connectWebSocket();
}

bootstrap().catch(console.error);
