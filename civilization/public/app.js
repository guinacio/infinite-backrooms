import {
  ROOMS,
  EVENTS,
  PERSONAS,
  makeWorld,
  demoWorld,
  demoStep,
  inject,
  worldSummary,
  validateWorld,
  pair,
  dayOf,
  hourOf,
  nextAgent,
  agentById,
  roomById,
} from "./world.js";
const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const time = (t) => "D" + String(dayOf(t)).padStart(2, "0") + " " + hourOf(t);
const KEY = "infinite-backrooms.v2.demo",
  VISIT = "infinite-backrooms.v2.markers";
let state = demoWorld(),
  mode = "demo",
  playing = false,
  speed = 2500,
  timer = null,
  hiddenAt = null,
  lastViewed = state.serial,
  absenceCount = 0,
  selected = "atlas",
  selectedRoom = null,
  tab = "resident",
  filter = "all",
  selectedEvent = "door",
  toastTimer = null,
  local = null,
  poll = null,
  loading = false,
  confirmReset = false;
const store = (k, v) => {
  try {
    localStorage.setItem(k, JSON.stringify(v));
    return true;
  } catch {
    return false;
  }
};
const get = (k) => {
  try {
    return JSON.parse(localStorage.getItem(k));
  } catch {
    return null;
  }
};
let stored = get(KEY);
if (stored) {
  try {
    state = validateWorld(stored.world);
    if (state.mode !== "demo") throw Error("Wrong mode");
    speed = [2500, 900, 250].includes(stored.speed) ? stored.speed : 2500;
    lastViewed = Number.isSafeInteger(stored.lastViewed)
      ? Math.min(stored.lastViewed, state.serial)
      : state.serial;
    if (stored.playing && Number.isFinite(stored.savedAt)) {
      const turns = Math.min(
        120,
        Math.max(0, Math.floor((Date.now() - stored.savedAt) / speed)),
      );
      for (let i = 0; i < turns; i++) demoStep(state);
      absenceCount = turns;
      playing = false;
    }
  } catch {
    state = demoWorld();
    lastViewed = state.serial;
  }
}
$("speed").value = String(speed);
function persist() {
  if (mode === "demo")
    store(KEY, {
      world: state,
      playing,
      speed,
      lastViewed: state.serial,
      savedAt: playing && hiddenAt ? hiddenAt : Date.now(),
    });
}
function markVisit() {
  const m = get(VISIT) || {};
  m[mode] = state.serial;
  store(VISIT, m);
}
function loadMarker() {
  const m = get(VISIT) || {};
  lastViewed = Math.min(
    Number.isSafeInteger(m[mode]) ? m[mode] : state.serial,
    state.serial,
  );
}
function toast(text) {
  $("toast").textContent = text;
  $("toast").classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("show"), 4500);
}
function avatar(a, extra = "") {
  return (
    '<span class="avatar ' +
    extra +
    '" style="--c:' +
    esc(a?.color || "#d5c18b") +
    '">' +
    esc(a?.initials || "✦") +
    "</span>"
  );
}
function agentName(id) {
  return agentById(state, id)?.name || "Observer";
}
function label(e) {
  return (
    {
      move: "movement",
      talk: "conversation",
      cooperate: "cooperation",
      disagree: "disagreement",
      explore: "exploration",
      repair: "repair",
      gather: "gathering",
      reflect: "reflection",
      incident: "incident",
    }[e.kind] || e.kind
  );
}
function renderEntry(e) {
  const a = agentById(state, e.actor),
    target = agentById(state, e.target),
    room = roomById(e.room);
  return (
    '<article class="entry ' +
    (e.kind === "incident" ? "incident" : "") +
    '" style="--c:' +
    esc(a?.color || "#d5c18b") +
    '">' +
    avatar(a) +
    '<div><div class="entry-head"><b>' +
    esc(a?.name || "Observer") +
    '</b><span class="action">' +
    esc(label(e)) +
    "</span><time>" +
    time(e.tick) +
    "</time></div><p>" +
    esc(e.title || "") +
    (e.title ? " · " : "") +
    esc(e.text) +
    '</p><div class="entry-meta">' +
    esc(room?.name || "") +
    (target ? " · " + esc(target.name) : "") +
    (e.detail ? " · " + esc(e.detail) : "") +
    ' <button class="record-link" data-record="' +
    e.id +
    '" aria-label="Inspect record ' +
    e.id +
    '">#' +
    e.id +
    " ↗</button></div></div></article>"
  );
}
function filteredHistory() {
  return state.history.filter(
    (e) =>
      filter === "all" ||
      (filter === "incident"
        ? e.kind === "incident"
        : filter === "social"
          ? ["talk", "cooperate", "disagree"].includes(e.kind)
          : !["incident", "talk", "cooperate", "disagree"].includes(e.kind)),
  );
}
const providerNames = {
  ollama: "Local Ollama",
  openai: "OpenAI",
  anthropic: "Anthropic",
  custom: "OpenAI-compatible",
};
function render() {
  const a = nextAgent(state),
    sum = worldSummary(state),
    running = mode === "demo" ? playing : !!local?.run?.running,
    busy = mode === "server" && !!local?.run?.busy;
  $("mode-badge").innerHTML =
    "<i></i> " +
    (mode === "demo"
      ? "DEMO SIMULATION"
      : local.model
        ? providerNames[local.provider].toUpperCase()
        : "DISCONNECTED");
  $("clock").innerHTML =
    "DAY " +
    String(dayOf(state.tick)).padStart(2, "0") +
    " <span>" +
    hourOf(state.tick) +
    "</span>";
  $("turn-count").textContent =
    state.tick +
    " recorded turns" +
    (mode === "server" && running
      ? " · " + local.run.remaining + " remaining"
      : "");
  $("run-state").textContent = busy
    ? "THINKING"
    : running
      ? "RUNNING"
      : "PAUSED";
  $("live-label").classList.toggle("running", running || busy);
  $("live-label").innerHTML =
    "<i></i> " + (busy ? "THINKING" : running ? "LIVE" : "PAUSED");
  for (const [k, value] of Object.entries({
    ...state.resources,
    cohesion: sum.cohesion,
  })) {
    $(k).textContent = value + "%";
    $(k + "-bar").style.width = value + "%";
  }
  $("next-agent").innerHTML =
    '<div class="next">' +
    avatar(a) +
    "<div><strong>" +
    esc(a.name) +
    "</strong><small>" +
    esc(a.role) +
    "</small></div></div>";
  $("residents").innerHTML = state.agents
    .map(
      (a) =>
        '<button class="resident ' +
        (selected === a.id ? "selected" : "") +
        '" data-agent="' +
        a.id +
        '" aria-pressed="' +
        (selected === a.id) +
        '">' +
        avatar(a) +
        "<span><b>" +
        esc(a.name) +
        "</b><small>" +
        esc(a.role) +
        " · " +
        esc(roomById(a.room).name.replace("The ", "")) +
        '</small></span><span class="resident-dot" style="--c:' +
        esc(a.color) +
        '"></span></button>',
    )
    .join("");
  $("rooms").innerHTML = ROOMS.map((r, i) => {
    const people = state.agents.filter((a) => a.room === r.id);
    return (
      '<button class="room ' +
      (selectedRoom === r.id ? "selected" : "") +
      '" data-room="' +
      r.id +
      '" aria-label="' +
      esc(r.name) +
      ", " +
      people.length +
      ' residents" aria-pressed="' +
      (selectedRoom === r.id) +
      '" style="left:' +
      r.x +
      "%;top:" +
      r.y +
      "%;width:" +
      r.w +
      "%;height:" +
      r.h +
      "%;--r:" +
      r.color +
      '"><span class="room-number">0' +
      (i + 1) +
      " / " +
      esc(r.tag.toUpperCase()) +
      "</span><strong>" +
      esc(r.name) +
      "</strong><small>" +
      people.length +
      " " +
      (people.length === 1 ? "resident" : "residents") +
      '</small><span class="tokens">' +
      (people.length
        ? people
            .slice(0, 4)
            .map(
              (a) =>
                '<span title="' +
                esc(a.name) +
                '" class="token ' +
                (selected === a.id ? "selected" : "") +
                '" style="--c:' +
                esc(a.color) +
                '">' +
                esc(a.initials) +
                "</span>",
            )
            .join("") +
          (people.length > 4
            ? '<span class="empty-room">+' + (people.length - 4) + "</span>"
            : "")
        : '<span class="empty-room">— EMPTY —</span>') +
      "</span></button>"
    );
  }).join("");
  if (selectedRoom) {
    const room = roomById(selectedRoom);
    $("room-info").innerHTML =
      '<span class="small-dot"></span><b>' +
      esc(room.name) +
      "</b> · " +
      esc(room.desc) +
      " · " +
      esc(
        state.agents
          .filter((a) => a.room === room.id)
          .map((a) => a.name)
          .join(", ") || "No residents",
      );
  } else
    $("room-info").innerHTML = state.lastIncident
      ? '<span class="small-dot"></span><b>Latest anomaly: ' +
        esc(state.lastIncident.title) +
        "</b> · " +
        time(state.lastIncident.tick) +
        ' <button class="record-link" data-record="' +
        state.lastIncident.id +
        '">Inspect ↗</button>'
      : '<span class="small-dot"></span> Select a room or resident to inspect their location.';
  const journal = $("journal-list"),
    old = journal.scrollTop;
  journal.innerHTML =
    filteredHistory().slice(-30).reverse().map(renderEntry).join("") ||
    '<p class="empty">No matching events yet. Advance a turn or introduce an incident.</p>';
  journal.scrollTop = old;
  $("play").innerHTML = running
    ? "Ⅱ <span>Pause world</span>"
    : "▶ <span>Run world</span>";
  $("play").disabled =
    loading || (mode === "server" && (!local?.model || (!running && busy)));
  $("step").disabled =
    loading || running || busy || (mode === "server" && !local?.model);
  $("intervene").disabled = loading || (mode === "server" && (running || busy));
  $("speed").disabled = mode === "server";
  $("speed").title =
    mode === "server"
      ? "Local runs use a three-second minimum between turns"
      : "Simulation pace";
  $("footer-status").textContent =
    mode === "demo"
      ? "Local demo · deterministic, no model calls"
      : (local.model ? providerNames[local.provider] : "Settings") +
        " · " +
        (local?.model || "select a model") +
        " · persistent server";
  renderAnalysis();
  if ($("log-dialog").open) renderFullLog();
  if (local?.run?.error && mode === "server" && local.run.error !== lastError) {
    lastError = local.run.error;
    toast("Paused: " + lastError);
  }
}
let lastError = null;
function renderAnalysis() {
  const a = agentById(state, selected) || state.agents[0],
    b = $("analysis-body");
  if (tab === "resident") {
    b.innerHTML =
      '<div class="detail-grid"><div><div class="profile-top">' +
      avatar(a) +
      "<div><b>" +
      esc(a.name) +
      "</b><small>" +
      esc(a.role) +
      " · " +
      esc(roomById(a.room).name) +
      '</small></div></div><div class="trait">' +
      esc(a.traits) +
      "</div><p>" +
      esc(a.drive) +
      "</p>" +
      meter("Energy", a.energy) +
      meter("Mood", a.mood) +
      "</div><div><h3>Current belief</h3><p>“" +
      esc(a.belief) +
      '”</p><div class="section-label" style="margin-top:18px">Closest connections</div>' +
      state.agents
        .filter((x) => x.id !== a.id)
        .sort(
          (x, y) =>
            state.trust[pair(a.id, y.id)] - state.trust[pair(a.id, x.id)],
        )
        .slice(0, 3)
        .map(
          (x) =>
            '<div class="mini-meter"><span>' +
            esc(x.name) +
            '</span><b style="color:' +
            ((state.trust[pair(a.id, x.id)] || 0) < 0
              ? "var(--danger)"
              : "var(--green)") +
            '">' +
            signed(state.trust[pair(a.id, x.id)]) +
            "</b></div>",
        )
        .join("") +
      "</div><div><h3>Recent personal memories</h3>" +
      (a.memories
        .slice(-3)
        .reverse()
        .map(
          (m) =>
            '<div class="memory"><time>' +
            time(m.tick) +
            " · " +
            esc(m.kind) +
            "</time>" +
            esc(m.text) +
            "</div>",
        )
        .join("") || "<p>No memories recorded yet.</p>") +
      "</div></div>";
  } else if (tab === "relationships") {
    const s = worldSummary(state);
    b.innerHTML =
      '<p class="muted" style="margin-bottom:12px">' +
      s.strong +
      " alliances · " +
      s.rifts +
      ' rifts · Trust is changed by actual interactions, not assigned personality scores.</p><div class="relation-grid">' +
      Object.entries(state.trust)
        .sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]))
        .map(([k, v]) => {
          const [id1, id2] = k.split(":"),
            p = agentById(state, id1),
            q = agentById(state, id2);
          return (
            '<div class="relation ' +
            (v > 0 ? "positive" : v < 0 ? "negative" : "") +
            '">' +
            avatar(p) +
            avatar(q) +
            "<span>" +
            esc(p.name) +
            " / " +
            esc(q.name) +
            "</span><b>" +
            signed(v) +
            "</b></div>"
          );
        })
        .join("") +
      "</div>";
  } else if (tab === "lore") {
    b.innerHTML =
      '<p class="muted" style="margin-bottom:12px">Recorded incidents and resident accounts. Interpretations are not necessarily verified facts.</p><div class="lore-grid">' +
      (state.lore
        .map(
          (l) =>
            '<article class="lore-card"><h3>' +
            esc(l.title) +
            "</h3><p>" +
            esc(l.text) +
            "</p><small>" +
            esc(agentName(l.author)) +
            " · " +
            time(l.tick) +
            " · RECORD #" +
            l.id +
            "</small></article>",
        )
        .join("") || '<p class="empty">The record is still blank.</p>') +
      "</div>";
  } else {
    const changes = state.history.filter((e) => e.id > lastViewed);
    const retained =
      state.history.length && lastViewed < state.history[0].id - 1;
    b.innerHTML =
      '<div class="absence-grid"><div><h3 class="section-label">Observation &amp; return</h3><strong>' +
      changes.length +
      " new records</strong><p>" +
      (absenceCount
        ? "The demo simulated " +
          absenceCount +
          " turns on your return from elapsed time. It did not run a model while closed."
        : mode === "server"
          ? "The local server continues a bounded run while your browser is closed, as long as the computer stays on."
          : "Leave a running demo and it will catch up on return, capped at 120 turns.") +
      "</p>" +
      (retained
        ? "<p>Older records were omitted by the 600-entry retention limit.</p>"
        : "") +
      '<button class="secondary" id="mark-read">Mark observed</button></div><div class="absence-list">' +
      (changes.slice().reverse().map(renderEntry).join("") ||
        '<p class="empty">Nothing new since your last observation marker.</p>') +
      "</div></div>";
  }
}
function signed(n) {
  return (n > 0 ? "+" : "") + n;
}
function meter(name, value) {
  return (
    '<div class="mini-meter"><span>' +
    name +
    '</span><div class="bar"><i style="width:' +
    value +
    '%"></i></div><b>' +
    value +
    "%</b></div>"
  );
}
function doDemoStep() {
  demoStep(state);
  persist();
  render();
}
function scheduleDemo() {
  clearTimeout(timer);
  if (playing && !document.hidden)
    timer = setTimeout(() => {
      doDemoStep();
      scheduleDemo();
    }, speed);
}
function pauseDemo() {
  playing = false;
  clearTimeout(timer);
  persist();
  render();
}
async function api(path, data) {
  const options =
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        };
  const res = await fetch("/api/" + path, {
    ...options,
    signal: AbortSignal.timeout(7000),
  });
  if (!res.ok) {
    let error;
    try {
      error = (await res.json()).error;
    } catch {}
    throw Error(
      error || "Local service is not available. Start Node with npm start.",
    );
  }
  return res.json();
}
function setLocal(r) {
  local = r;
  state = validateWorld(r.world);
  render();
  if (!document.hidden) markVisit();
}
async function localAction(path, data) {
  loading = true;
  render();
  try {
    setLocal(await api(path, data));
    return true;
  } catch (e) {
    toast(e.message);
    return false;
  } finally {
    loading = false;
    render();
  }
}
function startPoll() {
  clearInterval(poll);
  poll = setInterval(async () => {
    if (mode !== "server" || loading) return;
    try {
      setLocal(await api("state"));
    } catch (e) {
      if (lastError !== e.message) {
        lastError = e.message;
        toast("Connection lost: " + e.message);
      }
    }
  }, 1100);
}
$("play").addEventListener("click", async () => {
  if (mode === "demo") {
    playing = !playing;
    persist();
    render();
    scheduleDemo();
  } else if (local.run.running) {
    await localAction("pause", {});
  } else {
    const turns = Number($("run-budget").value);
    if (await localAction("run", { turns, delay: 3000 }))
      toast("Run is bounded to " + turns + " turns.");
  }
});
$("step").addEventListener("click", () =>
  mode === "demo" ? doDemoStep() : localAction("step", {}),
);
$("speed").addEventListener("change", () => {
  speed = Number($("speed").value);
  persist();
  scheduleDemo();
});
$("residents").addEventListener("click", (e) => {
  const item = e.target.closest("[data-agent]");
  if (!item) return;
  selected = item.dataset.agent;
  selectedRoom = agentById(state, selected).room;
  setTab("resident");
  render();
});
$("rooms").addEventListener("click", (e) => {
  const item = e.target.closest("[data-room]");
  if (!item) return;
  selectedRoom = item.dataset.room;
  const person = state.agents.find((a) => a.room === selectedRoom);
  if (person) {
    selected = person.id;
    setTab("resident");
  }
  render();
});
document.querySelector(".journal-filters").addEventListener("click", (e) => {
  const item = e.target.closest("[data-filter]");
  if (!item) return;
  filter = item.dataset.filter;
  document
    .querySelectorAll(".filter")
    .forEach((b) => b.classList.toggle("active", b === item));
  $("journal-list").scrollTop = 0;
  render();
});
function setTab(t) {
  tab = t;
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) =>
      b.setAttribute("aria-selected", String(b.dataset.tab === t)),
    );
  renderAnalysis();
}
document.querySelector(".tabs").addEventListener("click", (e) => {
  const item = e.target.closest("[data-tab]");
  if (item) setTab(item.dataset.tab);
});
$("analysis-body").addEventListener("click", (e) => {
  if (e.target.id === "mark-read") {
    lastViewed = state.serial;
    absenceCount = 0;
    persist();
    markVisit();
    renderAnalysis();
  }
});
function renderIncidentOptions() {
  $("incident-options").innerHTML = EVENTS.map(
    (e) =>
      '<button class="event-choice ' +
      (selectedEvent === e.id ? "selected" : "") +
      '" aria-pressed="' +
      (selectedEvent === e.id) +
      '" type="button" data-event="' +
      e.id +
      '"><i>' +
      e.icon +
      "</i><span><b>" +
      esc(e.name) +
      "</b><small>" +
      esc(e.text) +
      "</small></span></button>",
  ).join("");
}
$("intervene").addEventListener("click", () => {
  if (mode === "demo") pauseDemo();
  selectedEvent = "door";
  $("custom-event").value = "";
  renderIncidentOptions();
  $("incident-dialog").showModal();
});
$("incident-options").addEventListener("click", (e) => {
  const el = e.target.closest("[data-event]");
  if (!el) return;
  selectedEvent = el.dataset.event;
  $("custom-event").value = "";
  renderIncidentOptions();
});
$("custom-event").addEventListener("input", () => {
  selectedEvent = null;
  renderIncidentOptions();
});
$("submit-event").addEventListener("click", async () => {
  const custom = $("custom-event").value.trim();
  if (!selectedEvent && !custom) {
    toast("Choose an incident or describe one.");
    return;
  }
  if (mode === "demo") {
    inject(state, selectedEvent, custom);
    persist();
    render();
  } else if (
    !(await localAction("incident", { id: selectedEvent, text: custom }))
  )
    return;
  $("incident-dialog").close();
  toast("Incident recorded. Advance the world to see the response.");
});
const provider = $("provider");
const keyField = $("api-key");
const endpoint = $("base-url");
const modelField = $("model-id");
const modelList = $("model-select");
const status = $("settings-status");
let session;
function reuseKey() {
  return (
    !!session?.hasKey &&
    session.provider === provider.value &&
    (provider.value !== "custom" || endpoint.value.trim() === session.baseUrl)
  );
}
function settingsPayload() {
  return {
    provider: provider.value,
    baseUrl: endpoint.value.trim(),
    apiKey: keyField.value.trim(),
    reuseKey: reuseKey(),
    model: modelField.value.trim(),
  };
}
function resetModels() {
  modelList.hidden = true;
  modelList.replaceChildren();
  modelField.value = "";
  status.textContent = "";
}
function refreshProvider() {
  resetModels();
  const ollama = provider.value === "ollama";
  const custom = provider.value === "custom";
  $("endpoint-group").hidden = !custom;
  $("key-group").hidden = ollama;
  $("key-label").textContent = custom ? "API key (optional)" : "API key";
  keyField.value = "";
  keyField.placeholder = reuseKey()
    ? "Using session key · enter to replace"
    : "";
  modelField.readOnly = ollama;
  modelField.placeholder = ollama
    ? "Load installed models first"
    : "Enter model ID or load models";
  if (
    session?.provider === provider.value &&
    (!custom || endpoint.value === session.baseUrl)
  )
    modelField.value = session.model;
}
provider.onchange = refreshProvider;
endpoint.oninput = refreshProvider;
keyField.oninput = () => {
  modelList.hidden = true;
  modelList.replaceChildren();
  status.textContent = "";
};
modelList.onchange = () => {
  modelField.value = modelList.value;
};
$("settings-dialog").addEventListener("close", () => {
  keyField.value = "";
});
$("settings").addEventListener("click", async () => {
  confirmReset = false;
  $("reset").textContent = "Reset current world";
  $("settings-dialog").showModal();
  $("model-config").hidden = true;
  status.textContent = "Checking model service…";
  try {
    session = await api("state");
    provider.value = session.provider;
    endpoint.value = session.baseUrl || "";
    refreshProvider();
    $("model-config").hidden = false;
    $("disconnect").hidden = !session.model;
    if (session.model)
      status.textContent =
        "Server using " +
        providerNames[session.provider] +
        " · " +
        session.model;
  } catch {
    status.textContent =
      "For model access, run npm start in civilization/ and open the server URL.";
  }
});
async function configure(action) {
  $("model-config").disabled = true;
  $("demo-mode").disabled = true;
  status.textContent =
    action === "models" ? "Loading models…" : "Updating settings…";
  try {
    const r = await api(
      action,
      action === "disconnect" ? {} : settingsPayload(),
    );
    if (action === "models") {
      if (!r.models.length) throw Error("No models found.");
      modelList.replaceChildren(...r.models.map((n) => new Option(n, n)));
      if (provider.value !== "ollama" && !r.models.includes(modelField.value)) {
        modelList.prepend(new Option("Choose a chat model", ""));
        modelList.value = "";
      }
      modelList.hidden = false;
      if (r.models.includes(modelField.value))
        modelList.value = modelField.value;
      modelField.value = modelList.value;
      status.textContent =
        "Choose a chat model that can return JSON, then select Use model.";
      return;
    }
    session = r;
    keyField.value = "";
    $("disconnect").hidden = !r.model;
    if (action === "disconnect") {
      provider.value = "ollama";
      endpoint.value = "";
      refreshProvider();
      if (mode === "server") setLocal(r);
      status.textContent = "Disconnected. Session key cleared.";
      return;
    }
    if (mode === "demo") {
      pauseDemo();
      persist();
    }
    mode = "server";
    store("infinite-backrooms.v2.mode", mode);
    local = r;
    state = validateWorld(r.world);
    loadMarker();
    startPoll();
    render();
    endpoint.value = r.baseUrl || "";
    keyField.placeholder = r.hasKey
      ? "Using session key · enter to replace"
      : "";
    status.textContent =
      providerNames[r.provider] +
      " · " +
      r.model +
      " selected. Try One turn to test it.";
  } catch (e) {
    status.textContent =
      e.message +
      (action === "models" && provider.value !== "ollama"
        ? " You can also enter a model ID manually."
        : "");
  } finally {
    $("model-config").disabled = false;
    $("demo-mode").disabled = false;
  }
}
$("load-models").onclick = () => configure("models");
$("configure-model").onclick = () => configure("config");
$("disconnect").onclick = () => configure("disconnect");
$("demo-mode").addEventListener("click", async () => {
  if (mode === "server" && (local?.run?.running || local?.run?.busy)) {
    $("settings-status").textContent =
      "Pause the local world and wait for the turn to stop first.";
    return;
  }
  if (mode === "server" && local?.provider !== "ollama") {
    await configure("disconnect");
    if (local.model) return;
  }
  keyField.value = "";
  clearInterval(poll);
  mode = "demo";
  store("infinite-backrooms.v2.mode", "demo");
  local = null;
  const saved = get(KEY);
  try {
    state = validateWorld(saved.world);
  } catch {
    state = demoWorld();
  }
  playing = false;
  loadMarker();
  render();
  $("settings-status").textContent = "Demo mode active. No model calls.";
});
$("export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(state, null, 2)], {
    type: "application/json",
  });
  const u = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = u;
  a.download =
    "backrooms-" +
    (local?.provider || mode) +
    "-day-" +
    dayOf(state.tick) +
    ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 5000);
  toast("World snapshot exported.");
});
$("import").addEventListener("click", () => {
  if (mode !== "demo") {
    toast("Switch to demo mode to import a demo snapshot.");
    return;
  }
  $("import-file").click();
});
$("import-file").addEventListener("change", async () => {
  const file = $("import-file").files?.[0];
  if (!file) return;
  try {
    if (file.size > 2_000_000) throw Error("Snapshot is too large");
    const next = validateWorld(JSON.parse(await file.text()));
    if (next.mode !== "demo")
      throw Error("Only demo snapshots can be imported here");
    pauseDemo();
    state = next;
    lastViewed = state.serial;
    persist();
    render();
    toast("World snapshot restored.");
  } catch (e) {
    toast(e.message);
  } finally {
    $("import-file").value = "";
  }
});
$("reset").addEventListener("click", async () => {
  if (!confirmReset) {
    confirmReset = true;
    $("reset").textContent = "Confirm reset (erases current world)";
    return;
  }
  if (mode === "demo") {
    pauseDemo();
    state = makeWorld(Date.now());
    lastViewed = 0;
    absenceCount = 0;
    persist();
    render();
  } else if (!(await localAction("reset", {}))) return;
  else {
    lastViewed = 0;
    absenceCount = 0;
  }
  confirmReset = false;
  $("reset").textContent = "Reset current world";
  toast("A new colony has begun.");
});
function renderFullLog() {
  const q = $("log-search").value.toLowerCase().trim();
  const entries = state.history.filter((e) =>
    [e.text, e.title, e.kind, agentName(e.actor), roomById(e.room)?.name]
      .join(" ")
      .toLowerCase()
      .includes(q),
  );
  $("full-log-list").innerHTML =
    entries.slice().reverse().map(renderEntry).join("") ||
    '<p class="empty">No matching records.</p>';
}
$("full-log").addEventListener("click", () => {
  $("log-search").value = "";
  renderFullLog();
  $("log-dialog").showModal();
});
$("log-search").addEventListener("input", renderFullLog);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    hiddenAt = Date.now();
    clearTimeout(timer);
    persist();
    markVisit();
  } else if (mode === "demo" && playing && hiddenAt) {
    lastViewed = state.serial;
    const turns = Math.min(
      120,
      Math.max(0, Math.floor((Date.now() - hiddenAt) / speed)),
    );
    for (let i = 0; i < turns; i++) demoStep(state);
    absenceCount = turns;
    hiddenAt = null;
    playing = false;
    persist();
    render();
    if (turns)
      toast("While away: " + turns + " simulated turns. See Since you left.");
  }
});
window.addEventListener("pagehide", () => {
  persist();
  markVisit();
});
document.addEventListener("click", (e) => {
  const button = e.target.closest("[data-record]");
  if (!button) return;
  const record = state.history.find(
    (r) => r.id === Number(button.dataset.record),
  );
  if (!record) {
    toast("This record has aged out of the chronicle.");
    return;
  }
  if ($("log-dialog").open) $("log-dialog").close();
  $("record-title").textContent =
    "Record #" + record.id + " · " + label(record);
  $("record-body").innerHTML =
    '<p class="record-text">' +
    esc(record.text) +
    '</p><p class="muted">' +
    time(record.tick) +
    " · " +
    esc(roomById(record.room)?.name) +
    " · " +
    esc(record.source || "observer") +
    '</p><h3 class="section-label" style="margin-top:18px">Recorded witnesses</h3><p>' +
    esc(
      (record.witnesses || [record.actor].filter(Boolean))
        .map(agentName)
        .join(", ") || "Observer",
    ) +
    '</p><h3 class="section-label" style="margin-top:18px">World state changes</h3>' +
    (Array.isArray(record.effects) && record.effects.length
      ? record.effects
          .map(
            (f) =>
              '<div class="effect"><span>' +
              esc(f.label) +
              "</span><b>" +
              esc(f.before) +
              " → " +
              esc(f.after) +
              "</b></div>",
          )
          .join("")
      : '<p class="muted">' +
        esc(
          record.detail || "Narrative observation; no numeric state change.",
        ) +
        "</p>") +
    (record.kind === "move"
      ? '<div class="effect"><span>Location</span><b>' +
        esc(roomById(record.from)?.name) +
        " → " +
        esc(roomById(record.room)?.name) +
        "</b></div>"
      : "");
  $("record-dialog").showModal();
});
render();
persist();
if (["ollama", "server"].includes(get("infinite-backrooms.v2.mode"))) {
  api("state")
    .then((r) => {
      mode = "server";
      state = validateWorld(r.world);
      local = r;
      loadMarker();
      startPoll();
      render();
    })
    .catch(() => {});
}
if (absenceCount)
  toast(
    "While away: " + absenceCount + " simulated turns. See Since you left.",
  );
