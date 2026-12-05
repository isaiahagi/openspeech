"use strict";

const $ = (id) => document.getElementById(id);
const text = $("text");
const generate = $("generate");
const select = $("checkpoint");
let audioUrl = null;

const number = (value) => Number(value).toLocaleString("en-US");

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  button.setAttribute("aria-busy", String(busy));
  button.classList.toggle("busy", busy);
  if (label) button.textContent = label;
}

function updateCount() {
  $("count").textContent = `${text.value.length} / ${text.maxLength}`;
  if (!generate.classList.contains("busy")) generate.disabled = !text.value.trim();
}

function renderInfo(info, status) {
  const rows = [];
  if (info) {
    rows.push(["Checkpoint", `${info.group}/${info.name}${info.selected ? " (selected)" : ""}`]);
    rows.push(["Optimizer updates", info.updates == null ? "—" : number(info.updates)]);
    rows.push(["Model version", `OpenSpeech ${info.package_version} · checkpoint format ${info.checkpoint_version}`]);
    rows.push(["Parameters", `${number(info.acoustic_parameters)} acoustic + ${number(info.vocoder_parameters)} vocoder`]);
    rows.push(["Vocoder", info.vocoder]);
    rows.push(["Training clips", info.training_clips ? number(info.training_clips) : "—"]);
    if (info.initialized_from) rows.push(["Warm-started from", info.initialized_from]);
    rows.push(["SHA-256", info.sha256.slice(0, 16) + "…"]);
  } else {
    const reason = { idle: "Unloaded after idle time to free memory", manual: "Unloaded",
                     replaced: "Not loaded" }[status.unloaded_reason] || "Not loaded";
    rows.push(["Status", `${reason} — loads on first generation`]);
    rows.push(["Default", status.default_checkpoint]);
  }
  $("info").replaceChildren(...rows.map(([key, value]) => {
    const div = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = key;
    dd.textContent = value;
    div.append(dt, dd);
    return div;
  }));
}

async function refreshStatus() {
  try {
    const status = await (await fetch("/api/status")).json();
    renderInfo(status.loaded, status);
    if (status.max_text) {
      text.maxLength = status.max_text;
      updateCount();
    }
    const needs = status.loaded ? status.generate_needs_mib : status.load_needs_mib;
    const ok = status.available_mib >= needs;
    $("memory").textContent =
      `RAM available ${number(status.available_mib)} MiB · ${status.loaded ? "generation" : "loading"} needs ` +
      `${number(needs)} MiB${ok ? "" : " — waiting for memory"} · ${status.threads} CPU threads · ` +
      `idle unload after ${status.idle_unload_minutes} min`;
    if (status.loaded) $("pkg-version").textContent = `v${status.loaded.package_version}`;
    return status;
  } catch {
    $("memory").textContent = "Playground server is not responding.";
    return null;
  }
}

async function refreshCheckpoints() {
  let checkpoints, status;
  try {
    const [response, current] = await Promise.all([fetch("/api/checkpoints"), refreshStatus()]);
    if (!response.ok) throw new Error(response.statusText);
    ({ checkpoints } = await response.json());
    status = current;
  } catch {
    showError("Could not list checkpoints. Check that the playground server is running, then rescan.");
    return;
  }
  showError("");
  const current = status?.loaded?.path || select.value || status?.default_checkpoint;
  select.disabled = $("load").disabled = !checkpoints.length;
  if (!checkpoints.length) {
    select.replaceChildren(new Option("No checkpoints found. Train one, then rescan.", ""));
    return;
  }
  select.replaceChildren(...checkpoints.map((item) => {
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = `${item.group} / ${item.name}${item.selected ? "  ★ selected" : ""}`;
    option.selected = item.path === current;
    return option;
  }));
}

async function post(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { message = (await response.json()).error || message; } catch {}
    throw new Error(message);
  }
  return response;
}

async function loadCheckpoint() {
  showError("");
  setBusy($("load"), true);
  try {
    await post("/api/load", { checkpoint: select.value });
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy($("load"), false);
    refreshStatus();
  }
}

async function synthesize() {
  if (generate.disabled) return;
  showError("");
  $("announce").textContent = "";
  setBusy(generate, true, "Generating");
  try {
    const status = await refreshStatus();
    if (status && (!status.loaded || status.loaded.path !== select.value) && select.value) {
      await post("/api/load", { checkpoint: select.value });
    }
    const response = await post("/api/synthesize", { text: text.value });
    const meta = JSON.parse(response.headers.get("X-OpenSpeech-Meta") || "{}");
    const blob = await response.blob();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(blob);
    $("player").src = audioUrl;
    $("gen-time").textContent = `${meta.generation_seconds.toFixed(2)} s`;
    $("audio-len").textContent = `${meta.audio_seconds.toFixed(2)} s`;
    $("rtf").textContent = meta.rtf == null ? "—" : meta.rtf.toFixed(3);
    const stamp = new Date().toISOString().replace(/[:T]/g, "-").slice(0, 19);
    const name = meta.checkpoint.split("/").slice(-2).join("-").replace(/\.pt$/, "");
    $("download").href = audioUrl;
    $("download").download = `openspeech-${name}-${stamp}.wav`;
    $("empty").hidden = true;
    $("result").hidden = false;
    $("announce").textContent = `Speech ready: ${meta.audio_seconds.toFixed(1)} seconds of audio.`;
    $("player").play().catch(() => {});
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(generate, false, "Generate speech");
    updateCount();
    refreshStatus();
  }
}

text.addEventListener("input", updateCount);
text.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    synthesize();
  }
});
document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => { text.value = chip.textContent; updateCount(); text.focus(); }));
generate.addEventListener("click", synthesize);
$("load").addEventListener("click", loadCheckpoint);
$("refresh").addEventListener("click", refreshCheckpoints);

if (/Mac|iPhone|iPad/.test(navigator.platform)) $("shortcut").textContent = "⌘ + Enter";
updateCount();
refreshCheckpoints();
setInterval(refreshStatus, 10000);
