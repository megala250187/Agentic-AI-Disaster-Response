/* DisasterResponseAI — Integrated Chennai Urban Flood Dashboard */

const state = {
  token: sessionStorage.getItem("dr_jwt") || "",
  userRole: sessionStorage.getItem("dr_role") || "",
  username: sessionStorage.getItem("dr_user") || "",
  lastDetections: [],
  lastVisionSummary: null,
  lastGeorefs: [],
  lastTraces: [],
};

// Initialize Leaflet map centered on Chennai, Tamil Nadu, India (OpenStreetMap)
const map = L.map("chennai-map").setView([13.035, 80.238], 12);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "&copy; OpenStreetMap contributors",
}).addTo(map);

const layerFlood = L.layerGroup().addTo(map);
const layerDetections = L.layerGroup().addTo(map);
const layerUnits = L.layerGroup().addTo(map);
const layerRoutes = L.layerGroup().addTo(map);
const layerUav = L.layerGroup().addTo(map);

function setBanner(message, isError = false) {
  const el = document.getElementById("status-banner");
  el.textContent = message;
  el.classList.remove("hidden", "banner-error");
  if (isError) el.classList.add("banner-error");
}

function clearBanner() {
  document.getElementById("status-banner").classList.add("hidden");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function updateAuthUI() {
  const pill = document.getElementById("auth-status-pill");
  if (state.token) {
    pill.textContent = `Signed in: ${state.username} (${state.userRole})`;
    pill.className = "pill pill-success";
  } else {
    pill.textContent = "Unauthenticated (Sign in for HITL Dispatch)";
    pill.className = "pill pill-warn";
  }
}

async function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) {
    headers.set("Authorization", `Bearer ${state.token}`);
  }
  const resp = await fetch(url, { ...options, headers });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      if (err.detail) detail = err.detail;
    } catch (_) {
      /* ignore parse error */
    }
    throw new Error(detail);
  }
  return resp.json();
}

async function login() {
  clearBanner();
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value;
  try {
    const data = await apiFetch("/api/v1/auth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    state.token = data.access_token;
    state.userRole = data.role;
    state.username = username;
    sessionStorage.setItem("dr_jwt", state.token);
    sessionStorage.setItem("dr_role", state.userRole);
    sessionStorage.setItem("dr_user", state.username);
    updateAuthUI();
    setBanner(`Authenticated as ${username} (${data.role}). HITL dispatch approvals enabled.`);
    await loadAudit();
  } catch (err) {
    setBanner(`Login failed: ${err.message}`, true);
  }
}

function renderVisionAssessment(assessment, annotatedB64, isSimulated, detections) {
  document.getElementById("m-total").textContent = assessment.total_detections;
  document.getElementById("m-conf").textContent = `${Math.round(assessment.average_confidence * 100)}%`;
  document.getElementById("m-water").textContent = assessment.visual_cues
    ? `${Math.round(assessment.visual_cues.water_surface_ratio * 100)}%`
    : "-";
  document.getElementById("vision-summary-text").textContent = assessment.observation_summary;
  document.getElementById("vision-disclaimer").textContent = assessment.limitations_disclaimer;

  const badge = document.getElementById("vision-mode-badge");
  const simWarn = document.getElementById("vision-sim-warning");
  if (isSimulated) {
    badge.textContent = "SIMULATED FALLBACK";
    badge.className = "pill pill-warn";
    simWarn.textContent =
      `SIMULATED / DEMO OUTPUT: ${assessment.simulation_notice || "Simulated detections active."}`;
    simWarn.classList.remove("hidden");
  } else {
    badge.textContent = "YOLO MODEL ACTIVE";
    badge.className = "pill pill-success";
    simWarn.classList.add("hidden");
  }

  if (annotatedB64) {
    const annImg = document.getElementById("img-annotated");
    annImg.src = `data:image/png;base64,${annotatedB64}`;
    annImg.classList.remove("hidden");
    document.getElementById("ann-placeholder").classList.add("hidden");
  }

  state.lastDetections = detections || [];
  state.lastVisionSummary = assessment;
  document.getElementById("vision-actions").classList.toggle(
    "hidden",
    state.lastDetections.length === 0
  );
}

async function handleMediaUpload(event) {
  event.preventDefault();
  clearBanner();
  const fileInput = document.getElementById("media-file");
  if (!fileInput.files || fileInput.files.length === 0) {
    setBanner("Please select a JPG/PNG image or MP4/AVI/MOV video first.", true);
    return;
  }
  const file = fileInput.files[0];
  const conf = document.getElementById("conf-slider").value;
  const demoMode = document.getElementById("demo-toggle").checked;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("confidence_threshold", conf);
  formData.append("demo_mode", String(demoMode));

  const isVideo = /\.(mp4|avi|mov|mkv)$/i.test(file.name);
  const strip = document.getElementById("video-frames-strip");
  strip.innerHTML = "";
  strip.classList.add("hidden");

  if (!isVideo) {
    const reader = new FileReader();
    reader.onload = () => {
      const origImg = document.getElementById("img-original");
      origImg.src = reader.result;
      origImg.classList.remove("hidden");
      document.getElementById("orig-placeholder").classList.add("hidden");
    };
    reader.readAsDataURL(file);
  } else {
    document.getElementById("img-original").classList.add("hidden");
    document.getElementById("orig-placeholder").classList.remove("hidden");
    document.getElementById("orig-placeholder").textContent = `Video queued: ${file.name}`;
  }

  try {
    setBanner(`Analyzing ${file.name}...`);
    const endpoint = isVideo ? "/api/v1/vision/detect-video" : "/api/v1/vision/detect";
    const data = await apiFetch(endpoint, { method: "POST", body: formData });

    if (isVideo) {
      const allDets = data.frames.flatMap((f) => f.detections);
      const firstFrameB64 = data.frames[0]?.annotated_image_base64 || "";
      renderVisionAssessment(data.assessment, firstFrameB64, data.is_simulated, allDets);
      strip.classList.remove("hidden");
      data.frames.forEach((frame) => {
        const div = document.createElement("div");
        div.className = "video-thumb";
        div.innerHTML = `
          <img src="data:image/png;base64,${frame.annotated_image_base64}" alt="Frame ${frame.frame_index}" />
          <div>t=${frame.timestamp_offset_s}s &middot; ${frame.detections.length} obj</div>
        `;
        strip.appendChild(div);
      });
      setBanner(`Video analyzed: ${data.frames_analyzed} keyframes sampled (${data.duration_s}s).`);
    } else {
      renderVisionAssessment(
        data.assessment,
        data.annotated_image_base64,
        data.is_simulated,
        data.detections
      );
      setBanner(`Image analyzed (${data.width}x${data.height}px): ${data.detections.length} detection(s).`);
    }
  } catch (err) {
    setBanner(`Upload analysis error: ${err.message}`, true);
  }
}

async function georefAndAssessUpload() {
  clearBanner();
  try {
    const stepData = await apiFetch("/api/v1/telemetry/navic/simulate-step", { method: "POST" });
    const fix = stepData.fix;
    const detections = state.lastDetections.map((d) => ({ ...d, uav_id: fix.uav_id }));
    const georefs = await apiFetch("/api/v1/telemetry/georef", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ uav_id: fix.uav_id, detections }),
    });
    const assessOut = await apiFetch("/api/v1/incidents/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: `UAV Flood Detection at (${fix.latitude.toFixed(4)}, ${fix.longitude.toFixed(4)})`,
        report_text: state.lastVisionSummary?.observation_summary || "Flood detections reported by UAV.",
        latitude: fix.latitude,
        longitude: fix.longitude,
        vision_summary: state.lastVisionSummary,
        georef_object_ids: georefs.map((g) => g.object_id),
      }),
    });
    renderAgentTraces(assessOut.agent_traces);
    await refreshAll();
    setBanner("Georeferenced uploaded detections and queued HITL dispatch proposal.");
  } catch (err) {
    setBanner(`Assessment failed: ${err.message}`, true);
  }
}

async function runSampleScenario() {
  clearBanner();
  try {
    setBanner("Running integrated Chennai Urban Flood scenario...");
    const sampleImg = await apiFetch("/api/v1/vision/sample-image");
    const origImg = document.getElementById("img-original");
    origImg.src = `data:image/png;base64,${sampleImg.image_base64}`;
    origImg.classList.remove("hidden");
    document.getElementById("orig-placeholder").classList.add("hidden");

    const demoVision = document.getElementById("demo-toggle").checked;
    const data = await apiFetch(
      `/api/v1/scenarios/chennai-flood/run?demo_vision=${demoVision}`,
      { method: "POST" }
    );
    renderVisionAssessment(
      data.vision_summary,
      data.annotated_image_base64,
      data.is_simulated_vision,
      []
    );
    renderNavicFix(data.navic_fix, true);
    renderAgentTraces(data.agent_traces);
    await refreshAll();
    setBanner("Chennai Urban Flood scenario completed. Review HITL proposal before dispatch.");
  } catch (err) {
    setBanner(`Scenario failed: ${err.message}`, true);
  }
}

async function stepSimulatedNavic() {
  clearBanner();
  try {
    const data = await apiFetch("/api/v1/telemetry/navic/simulate-step", { method: "POST" });
    renderNavicFix(data.fix, data.signature_verified);
    await refreshMapAndLists();
    setBanner(
      `Simulated NavIC fix verified (HMAC + replay protected): ${data.fix.latitude.toFixed(4)}, ${data.fix.longitude.toFixed(4)}`
    );
  } catch (err) {
    setBanner(`Telemetry error: ${err.message}`, true);
  }
}

function renderNavicFix(fix, sigVerified) {
  if (!fix) return;
  const el = document.getElementById("navic-details");
  el.classList.remove("muted");
  el.innerHTML = `
    <div><strong>UAV ID:</strong> ${escapeHtml(fix.uav_id)}</div>
    <div><strong>Status:</strong> ${escapeHtml(fix.integrity_status)} (SIMULATED)</div>
    <div><strong>Coords:</strong> ${fix.latitude.toFixed(5)}, ${fix.longitude.toFixed(5)}</div>
    <div><strong>Alt (MSL/AGL):</strong> ${fix.altitude_msl_m}m / ${fix.altitude_agl_m}m</div>
    <div><strong>Constellation:</strong> ${escapeHtml(fix.constellation)} (${fix.satellites_used} sats)</div>
    <div><strong>HDOP / HMAC:</strong> ${fix.hdop} / ${sigVerified ? "Verified" : "Checked"}</div>
  `;
  layerUav.clearLayers();
  L.circleMarker([fix.latitude, fix.longitude], {
    radius: 8,
    color: "#a855f7",
    fillColor: "#a855f7",
    fillOpacity: 0.9,
  })
    .bindPopup(`<strong>${escapeHtml(fix.uav_id)}</strong><br/>SIMULATED NavIC Fix<br/>AGL: ${fix.altitude_agl_m}m`)
    .addTo(layerUav);
}

function renderAgentTraces(traces) {
  state.lastTraces = traces || [];
  const el = document.getElementById("agents-list");
  if (!state.lastTraces.length) return;
  el.classList.remove("muted");
  el.innerHTML = state.lastTraces
    .map(
      (t) => `
      <div class="item-card">
        <div class="item-head">
          <strong>${escapeHtml(t.agent_name)}</strong>
          <span class="pill ${t.source === "GEMINI_AI" ? "pill-success" : "pill-info"}">${escapeHtml(t.source)}</span>
        </div>
        <div>${escapeHtml(t.summary)}</div>
        <div class="muted" style="font-size:0.78rem;margin-top:4px;">${escapeHtml(t.explanation)}</div>
      </div>`
    )
    .join("");
}

async function reviewProposal(proposalId, decision) {
  clearBanner();
  if (!state.token) {
    setBanner("Sign in as Operator or Coordinator in the top bar before approving dispatch.", true);
    return;
  }
  try {
    await apiFetch(`/api/v1/proposals/${proposalId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        review_notes: `Reviewed via Command Dashboard by ${state.username}`,
      }),
    });
    await refreshAll();
    setBanner(`Proposal ${proposalId.slice(0, 8)} marked ${decision}.`);
  } catch (err) {
    setBanner(`Review failed: ${err.message}`, true);
  }
}

async function loadMapLayers() {
  const data = await apiFetch("/api/v1/gis/layers");
  document.getElementById("graph-source-badge").textContent = data.graph_source;

  layerFlood.clearLayers();
  layerDetections.clearLayers();
  layerUnits.clearLayers();
  layerRoutes.clearLayers();

  const features = data.feature_collection?.features || [];
  features.forEach((f) => {
    const p = f.properties || {};
    if (f.geometry.type === "Polygon" && p.layer === "flood_zone") {
      const latlngs = f.geometry.coordinates[0].map(([lon, lat]) => [lat, lon]);
      L.polygon(latlngs, {
        color: "#ef4444",
        weight: 2,
        fillColor: "#ef4444",
        fillOpacity: 0.24,
      })
        .bindPopup(
          `<strong>${escapeHtml(p.name)}</strong><br/>Severity: ${escapeHtml(p.severity)}<br/>Est. Depth: ${p.water_depth_est_cm} cm`
        )
        .addTo(layerFlood);
    } else if (f.geometry.type === "Point" && p.layer === "georef_detection") {
      const [lon, lat] = f.geometry.coordinates;
      L.circle([lat, lon], {
        radius: Number(p.uncertainty_radius_m || 10),
        color: "#38bdf8",
        weight: 1,
        dashArray: "4 4",
        fillOpacity: 0.12,
      }).addTo(layerDetections);
      L.circleMarker([lat, lon], {
        radius: 5,
        color: "#0284c7",
        fillColor: "#38bdf8",
        fillOpacity: 0.9,
      })
        .bindPopup(
          `<strong>${escapeHtml(p.label)}</strong> (${Math.round(p.confidence * 100)}%)<br/>Uncertainty: &plusmn;${p.uncertainty_radius_m} m<br/>Integrity: ${escapeHtml(p.integrity_status)}`
        )
        .addTo(layerDetections);
    } else if (f.geometry.type === "Point" && p.layer === "resource_unit") {
      const [lon, lat] = f.geometry.coordinates;
      L.circleMarker([lat, lon], {
        radius: 6,
        color: "#065f46",
        fillColor: p.status === "AVAILABLE" ? "#10b981" : "#f59e0b",
        fillOpacity: 0.95,
      })
        .bindPopup(
          `<strong>${escapeHtml(p.callsign)}</strong><br/>${escapeHtml(p.unit_type)} &middot; ${escapeHtml(p.status)}<br/>${escapeHtml(p.station_name)}`
        )
        .addTo(layerUnits);
    } else if (f.geometry.type === "LineString" && p.layer === "dispatch_route") {
      const latlngs = f.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      L.polyline(latlngs, {
        color: p.status === "APPROVED" ? "#10b981" : "#22d3ee",
        weight: 4,
        opacity: 0.85,
      })
        .bindPopup(
          `<strong>Route (${escapeHtml(p.status)})</strong><br/>Distance: ${Math.round(p.distance_m)} m<br/>Flooded edges avoided: ${p.blocked_edges_avoided}`
        )
        .addTo(layerRoutes);
    }
  });
}

async function loadIncidentsAndProposals() {
  const [incidents, proposals, fixes] = await Promise.all([
    apiFetch("/api/v1/incidents"),
    apiFetch("/api/v1/proposals"),
    apiFetch("/api/v1/telemetry/fixes?limit=1"),
  ]);

  if (fixes.length > 0) renderNavicFix(fixes[0], true);

  const incEl = document.getElementById("incidents-list");
  if (!incidents.length) {
    incEl.textContent = "No active incidents yet.";
    incEl.classList.add("muted");
  } else {
    incEl.classList.remove("muted");
    incEl.innerHTML = incidents
      .map(
        (inc) => `
        <div class="item-card">
          <div class="item-head">
            <strong>${escapeHtml(inc.title)}</strong>
            <span class="pill ${inc.severity >= 4 ? "pill-danger" : "pill-warn"}">SEV ${inc.severity}/5</span>
          </div>
          <div>${escapeHtml(inc.hazard_type)} &middot; Status: <strong>${escapeHtml(inc.status)}</strong> &middot; &plusmn;${inc.uncertainty_radius_m}m</div>
          <div class="muted" style="font-size:0.78rem;margin-top:3px;">${escapeHtml(inc.summary)}</div>
        </div>`
      )
      .join("");
  }

  const propEl = document.getElementById("proposals-list");
  if (!proposals.length) {
    propEl.textContent = "No pending dispatch proposals.";
    propEl.classList.add("muted");
  } else {
    propEl.classList.remove("muted");
    propEl.innerHTML = proposals
      .map((p) => {
        const isPending = p.status === "PENDING_APPROVAL";
        const pillCls =
          p.status === "APPROVED"
            ? "pill-success"
            : p.status === "REJECTED"
            ? "pill-danger"
            : "pill-warn";
        return `
        <div class="item-card">
          <div class="item-head">
            <strong>Unit ${escapeHtml(p.unit_id)}</strong>
            <span class="pill ${pillCls}">${escapeHtml(p.status)}</span>
          </div>
          <div>${escapeHtml(p.rationale)}</div>
          ${
            p.cap_alert
              ? `<div class="muted" style="font-size:0.76rem;margin-top:3px;">CAP Draft: ${escapeHtml(p.cap_alert.headline)}</div>`
              : ""
          }
          ${
            isPending
              ? `<div class="proposal-actions">
                   <button class="btn btn-success btn-sm" onclick="reviewProposal('${p.proposal_id}','APPROVED')">Approve Dispatch</button>
                   <button class="btn btn-danger btn-sm" onclick="reviewProposal('${p.proposal_id}','REJECTED')">Reject</button>
                 </div>`
              : `<div class="muted" style="font-size:0.75rem;margin-top:3px;">Reviewed by ${escapeHtml(p.reviewed_by || "-")}</div>`
          }
        </div>`;
      })
      .join("");
  }
}

async function loadAudit() {
  const events = await apiFetch("/api/v1/audit?limit=25");
  const el = document.getElementById("audit-list");
  if (!events.length) {
    el.textContent = "No audit events recorded yet.";
    el.classList.add("muted");
    return;
  }
  el.classList.remove("muted");
  el.innerHTML = events
    .map(
      (ev) =>
        `<div><strong>[${escapeHtml(ev.event_type)}]</strong> ${escapeHtml(ev.summary)} <span class="muted">(${escapeHtml(ev.actor_role)})</span></div>`
    )
    .join("");
}

async function refreshMapAndLists() {
  await Promise.all([loadMapLayers(), loadIncidentsAndProposals(), loadAudit()]);
}

async function refreshAll() {
  clearBanner();
  try {
    await refreshMapAndLists();
  } catch (err) {
    setBanner(`Refresh failed: ${err.message}`, true);
  }
}

document.getElementById("conf-slider").addEventListener("input", (e) => {
  document.getElementById("conf-value").textContent = Number(e.target.value).toFixed(2);
});
document.getElementById("btn-login").addEventListener("click", login);
document.getElementById("upload-form").addEventListener("submit", handleMediaUpload);
document.getElementById("btn-run-scenario").addEventListener("click", runSampleScenario);
document.getElementById("btn-sim-navic").addEventListener("click", stepSimulatedNavic);
document.getElementById("btn-refresh").addEventListener("click", refreshAll);
document.getElementById("btn-assess-upload").addEventListener("click", georefAndAssessUpload);

window.reviewProposal = reviewProposal;
updateAuthUI();
refreshMapAndLists().catch(() => {});
