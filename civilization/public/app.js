const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const names = {
  ollama: "Ollama",
  openai: "OpenAI",
  anthropic: "Anthropic",
  custom: "OpenAI-compatible",
};
const labels = {
  wall: "Wall inscription",
  object: "Object appeared",
  open: "Room opened",
  close: "Door closed",
  reopen: "Door reopened",
  wander: "Footsteps",
};
const fmt = (n) => n.toLocaleString("en-US");
const time = (t) =>
  new Date(t).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
const options = (list, current) =>
  list
    .map(
      ([v, l]) =>
        '<option value="' +
        esc(v) +
        '" ' +
        (v === current ? "selected" : "") +
        ">" +
        esc(l) +
        "</option>",
    )
    .join("");
const avatar = (p) =>
  '<span class="avatar" style="color:' +
  esc(p.color) +
  '">' +
  esc([...p.name][0]) +
  "</span>";
const templates = await (await fetch("/api/templates")).json();
let state,
  room = "lobby",
  tab = "place",
  focused,
  until = Number(localStorage.getItem("observatory-seen") || 0),
  previous = "",
  timer;
function report(text) {
  if ($("modal").open) {
    $("warning").textContent = text;
    return;
  }
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => ($("toast").hidden = true), 4800);
}
async function post(path, body = {}) {
  const response = await fetch("/api/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error);
  return data;
}
const action = async (path, body) => {
  try {
    await post(path, body);
    return true;
  } catch (e) {
    report(e.message);
    return false;
  }
};
function page(name) {
  document.querySelector("main").dataset.page = name;
  document
    .querySelectorAll("nav button")
    .forEach((b) => b.classList.toggle("active", b.dataset.page === name));
}
function modal(title, html) {
  $("title").textContent = title;
  $("fields").innerHTML = html;
  $("warning").textContent = "";
  $("modal").showModal();
}
$("close").onclick = () => $("modal").close();
$("modal").onclose = () => $("fields").replaceChildren();
function line(l, live = false) {
  const thought = l.thinking
    ? "<details><summary>Visible thinking</summary>" +
      esc(l.thinking) +
      "</details>"
    : "";
  return (
    '<article class="line ' +
    esc(l.kind) +
    '" id="line-' +
    l.id +
    '">' +
    avatar(l) +
    '<div><div class="row"><strong style="color:' +
    esc(l.color) +
    '">' +
    esc(l.name) +
    "</strong><small>" +
    esc(l.role) +
    "</small><time>" +
    (live ? "LIVE" : time(l.at)) +
    "</time></div>" +
    thought +
    "<p>" +
    esc(l.text) +
    "</p></div></article>"
  );
}
function pin() {
  const f = $("feed");
  return f.scrollHeight - f.scrollTop - f.clientHeight < 80;
}
function bottom() {
  $("feed").scrollTop = $("feed").scrollHeight;
}
$("latest").onclick = bottom;
$("feed").onscroll = () => ($("latest").hidden = pin());
function drawDraft() {
  const stick = pin(),
    expanded = $("draft").querySelector("details")?.open;
  $("draft").innerHTML =
    state.draft?.room === room ? line(state.draft, true) : "";
  if (expanded && $("draft").querySelector("details"))
    $("draft").querySelector("details").open = true;
  if (stick) bottom();
}
function render(force = false) {
  const s = state,
    r = s.rooms.find((r) => r.id === room),
    present = s.cast.filter((p) => p.enabled && p.room === room);
  const exits = s.rooms.filter(
    (q) =>
      q !== r &&
      s.doors.some((pair) => pair.includes(room) && pair.includes(q.id)),
  );
  $("status").textContent =
    { "Listening to the room": "Reading room", "Budget reached": "At limit" }[
      s.phase
    ] || s.phase;
  $("status").className = s.running ? "live" : "";
  $("tokens").textContent =
    !s.running && budget !== s.budget
      ? fmt(budget) + " next run"
      : (s.estimated ? "≈ " : "") +
        fmt(s.used) +
        " / " +
        fmt(s.budget) +
        " tokens";
  $("run").textContent = s.running ? "Pause" : "Start";
  $("run").disabled = !s.running && s.busy;
  $("step").disabled = s.running || s.busy;
  $("notice").hidden = true;
  if (
    s.error ||
    !s.cast.some((p) => p.enabled) ||
    s.cast.some((p) => p.enabled && (!s.connected[p.provider] || !p.model)) ||
    s.phase === "Budget reached"
  ) {
    $("notice").hidden = false;
    $("notice").textContent =
      s.error ||
      (s.phase === "Budget reached"
        ? "Next call exceeds budget. Start a new run to continue."
        : "Open Settings to choose models, or edit the cast to enable a voice.");
  }
  const paid = s.cast.some((p) => p.enabled && p.provider !== "ollama");
  $("run-info").hidden = s.running || !paid;
  $("run-info").textContent =
    "Next run · " +
    fmt(budget) +
    " tokens. Up to three calls per turn. Provider charges may continue after closing this tab.";
  const issue = s.diagnostics?.at(-1);
  $("diagnostics").hidden = !issue;
  if (issue)
    $("diagnostics").textContent =
      "Turn " +
      issue.turn +
      " · " +
      issue.stage +
      " skipped. " +
      issue.message +
      "  Details →";
  $("roomCount").textContent = String(s.rooms.length).padStart(2, "0");
  $("rooms").innerHTML = s.rooms
    .map(
      (q, i) =>
        '<button class="' +
        (q === r ? "active" : "") +
        '" data-room="' +
        q.id +
        '"><b>' +
        String(i + 1).padStart(2, "0") +
        "</b>" +
        esc(q.name) +
        '<span class="muted">' +
        s.cast.filter((p) => p.enabled && p.room === q.id).length +
        "</span></button>",
    )
    .join("");
  $("cast").innerHTML = s.cast
    .map(
      (p) =>
        '<button data-person="' +
        p.id +
        '" class="' +
        (p.enabled ? "" : "off") +
        '" title="' +
        esc(p.model || "Choose a model") +
        '">' +
        avatar(p) +
        "<div><strong>" +
        esc(p.name) +
        "</strong><small>" +
        esc(p.enabled ? p.role || "Free voice" : "Off") +
        "</small></div><small>" +
        (p.room === room
          ? "✎"
          : String(s.rooms.findIndex((q) => q.id === p.room) + 1).padStart(
              2,
              "0",
            )) +
        "</small></button>",
    )
    .join("");
  $("camera").textContent =
    "CAM " +
    String(s.rooms.indexOf(r) + 1).padStart(2, "0") +
    "   /   LEVEL 00";
  $("roomName").textContent = r.name;
  $("scene").className = room;
  $("roomInfo").textContent =
    present.length +
    " listening   ·   " +
    (exits.length
      ? "Doors to " + exits.map((x) => x.name).join(", ")
      : "No visible exits");
  $("message").placeholder = "Speak into " + r.name + "…";
  const revision = room + ":" + s.seq;
  if (previous !== revision || force) {
    const stick = force || !previous || pin();
    previous = revision;
    const open = [...$("lines").querySelectorAll("details[open]")].map(
      (x) => x.closest("article").id,
    );
    $("lines").innerHTML =
      s.lines
        .filter((l) => l.room === room)
        .map((l) => line(l))
        .join("") ||
      '<div class="note"><p>The lights are humming.</p><small>Start the conversation or leave the first line below.</small></div>';
    for (const id of open)
      if ($(id)?.querySelector("details"))
        $(id).querySelector("details").open = true;
    $("draft").replaceChildren();
    if (stick) bottom();
  }
  drawDraft();
  notes();
}
function quote(l) {
  return (
    '<div class="note"><span class="eyebrow">' +
    esc(l.name) +
    " · " +
    esc(state.rooms.find((r) => r.id === l.room)?.name) +
    "</span><blockquote>" +
    esc(l.text) +
    '</blockquote><button class="link" data-jump="' +
    l.id +
    '">Line ' +
    l.id +
    " →</button></div>"
  );
}
function notes() {
  const s = state;
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("catchup").innerHTML =
    "Since you left <span>" + (until && s.seq > until ? "● " : "") + "→</span>";
  if (tab === "place") {
    $("notes").innerHTML =
      s.changes
        .filter((c) => c.room === room || c.destination === room)
        .reverse()
        .map(
          (c) =>
            '<div class="note"><span class="eyebrow">' +
            (c.echo ? "Echo on the wall" : labels[c.kind]) +
            "</span><p>" +
            esc(
              c.destination === room && ["close", "reopen"].includes(c.kind)
                ? s.rooms.find((r) => r.id === c.room)?.name
                : c.text,
            ) +
            "</p><blockquote>" +
            esc(c.quote) +
            '</blockquote><button class="link" data-jump="' +
            c.cause +
            '">' +
            esc(c.name) +
            " · Line " +
            c.cause +
            " →</button></div>",
        )
        .join("") ||
      '<p class="note muted">Watch for new doors, objects and writing on the walls. Each change points back to the words that caused it.</p>';
  } else if (tab === "archive") {
    $("notes").innerHTML =
      s.lines
        .filter((l) => l.kind === "archive")
        .reverse()
        .map(quote)
        .join("") ||
      '<p class="note muted">Enable a Note-Taker to collect entries after a stretch of conversation.</p>';
  } else {
    const p = s.cast.find((p) => p.id === focused) || s.cast[0];
    if (!p) {
      $("notes").textContent = "Add a persona to see memories.";
      return;
    }
    $("notes").innerHTML =
      '<select id="focus" aria-label="Whose memory">' +
      options(
        s.cast.map((q) => [q.id, q.name]),
        p.id,
      ) +
      '</select><div class="note eyebrow">Impressions</div>' +
      s.cast
        .filter((q) => q !== p)
        .map((q) => {
          const v = p.views[q.id];
          return (
            '<div class="note"><strong style="color:' +
            q.color +
            '">' +
            esc(q.name) +
            "</strong><p>" +
            esc(
              v && s.turns - v.turn <= 120
                ? v.text
                : v
                  ? "The details have faded."
                  : "Still getting acquainted.",
            ) +
            "</p></div>"
          );
        })
        .join("") +
      '<div class="note eyebrow">Recently heard</div>' +
      s.lines
        .filter(
          (l) =>
            l.heard.includes(p.id) && l.author !== p.id && s.seq - l.id <= 48,
        )
        .slice(-5)
        .reverse()
        .map(quote)
        .join("");
    const older = (p.recalls || []).filter(
      (m) => m.room === p.room && s.seq - m.id > 48 && s.seq - m.id <= 240,
    );
    if (older.length)
      $("notes").insertAdjacentHTML(
        "beforeend",
        '<div class="note eyebrow">Earlier in this room · excerpts</div>' +
          older.reverse().map(quote).join(""),
      );
    $("focus").onchange = () => {
      focused = $("focus").value;
      notes();
    };
  }
}
function catchup() {
  const candidates = state.lines.filter((l) => l.author && l.id > until);
  const score = (l) =>
    Number(state.changes.some((c) => c.cause === l.id)) * 8 +
    Number(l.kind === "archive") * 3 +
    Number(l.text.includes("@")) * 2 +
    Number(l.text.includes("?")) +
    Math.min(1, l.text.length / 120);
  const best = candidates
    .sort((a, b) => score(b) - score(a))
    .slice(0, 6)
    .sort((a, b) => a.id - b.id);
  modal(
    "Since you left",
    best.map(quote).join("") || "<p>No new voices yet.</p>",
  );
  until = state.seq;
  notes();
}
$("catchup").onclick = catchup;
document.addEventListener("visibilitychange", () => {
  if (!state) return;
  if (document.hidden) {
    until = state.seq;
    localStorage.setItem("observatory-seen", until);
  } else notes();
});
window.addEventListener("pagehide", () => {
  if (state && !document.hidden)
    localStorage.setItem("observatory-seen", state.seq);
});
document.onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.page) {
    page(d.page);
    if (d.page === "center") bottom();
  }
  if (d.tab) {
    tab = d.tab;
    notes();
  }
  if (d.room) {
    room = d.room;
    page("center");
    render(true);
  }
  if (d.person) persona(state.cast.find((p) => p.id === d.person));
  if (d.jump) {
    const l = state.lines.find((l) => l.id === Number(d.jump));
    if (!l) {
      const c = state.changes.find((item) => item.cause === Number(d.jump));
      if (c)
        modal(
          "Line " + c.cause + " · " + c.name,
          "<blockquote>" +
            esc(c.quote) +
            "</blockquote><p>" +
            esc(labels[c.kind]) +
            " · " +
            esc(c.text) +
            "</p>",
        );
      else report("Older line available in the JSON export.");
      return;
    }
    $("modal").close();
    room = l.room;
    page("center");
    render(true);
    const el = $("line-" + l.id);
    el.scrollIntoView({ block: "center" });
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 2500);
  }
};
function modelFields(p) {
  return (
    '<label>Provider<select id="provider">' +
    options(
      templates.providers.map((k) => [k, names[k]]),
      p.provider,
    ) +
    '</select></label><div id="credentials"></div><label>Model ID<input id="model" autocomplete="off" maxlength="180" value="' +
    esc(p.model) +
    '" placeholder="Enter ID or load models"></label><div class="row"><button id="load">Load models</button><select hidden id="models" aria-label="Available models"></select></div>'
  );
}
function credentials() {
  const provider = $("provider").value;
  return {
    provider,
    apiKey: $("key")?.value.trim() || "",
    baseUrl: $("url")?.value.trim() || state.connected[provider]?.baseUrl,
    reuseKey: true,
    model: $("model").value.trim(),
  };
}
function modelSetup(settings) {
  function fields() {
    const provider = $("provider").value,
      c = state.connected[provider];
    $("models").hidden = true;
    $("warning").textContent = "";
    $("credentials").innerHTML =
      settings && provider !== "ollama"
        ? (provider === "custom"
            ? '<label>Trusted API base URL<input id="url" placeholder="https://example.com/v1" value="' +
              esc(c?.baseUrl) +
              '"></label>'
            : "") +
          "<label>API key" +
          (provider === "custom" ? " (optional)" : "") +
          '<input id="key" type="password" autocomplete="off" placeholder="' +
          (c?.key ? "Session key in use" : "Enter API key") +
          '"></label>'
        : "";
    if ($("url"))
      $("url").oninput = () => {
        $("key").value = "";
        $("key").placeholder = "Enter API key";
        $("models").hidden = true;
      };
    if ($("disconnect")) $("disconnect").hidden = !c || provider === "ollama";
  }
  fields();
  $("provider").onchange = () => {
    $("model").value = "";
    fields();
  };
  $("load").onclick = async () => {
    const button = $("load"),
      list = $("models");
    button.disabled = true;
    $("warning").textContent = "";
    try {
      const { models } = await post("models", credentials());
      if (!models.length) throw Error("No models found.");
      list.innerHTML = options(
        [["", "Choose a model"], ...models.map((id) => [id, id])],
        $("model").value,
      );
      list.hidden = false;
      list.onchange = () => ($("model").value = list.value);
    } catch (e) {
      report(e.message + " You can enter the ID manually.");
    } finally {
      button.disabled = false;
    }
  };
}
function settings() {
  const p = state.cast[0] || { provider: "ollama", model: "" };
  modal(
    "Settings",
    "<p>Connections are shared by this local server. Keys stay in memory. Remote models receive conversation context and can incur charges while this tab is closed.</p>" +
      modelFields(p) +
      '<label><input type="checkbox" id="apply" ' +
      (state.cast.every((q) => !q.model) ? "checked" : "") +
      '> Use this model for the entire cast</label><p>Leave unchecked to save a connection for individual personas. Only provider-supplied visible thinking appears.</p><div class="row"><button class="gold" id="save">Save connection</button><button id="disconnect">Disconnect</button></div>',
  );
  modelSetup(true);
  $("save").onclick = async () => {
    if (
      await action("config", { ...credentials(), applyAll: $("apply").checked })
    )
      $("modal").close();
  };
  $("disconnect").onclick = async () => {
    if (await action("disconnect", { provider: $("provider").value }))
      $("modal").close();
  };
}
function persona(p) {
  const first = state.cast[0],
    q = p || {
      name: "",
      role: "",
      instructions: "",
      room,
      enabled: true,
      color: "#ebc876",
      provider: first?.provider || "ollama",
      model: first?.model || "",
    };
  modal(
    p ? "Edit persona" : "Add persona",
    '<div class="row"><label>Name<input id="name" maxlength="36" value="' +
      esc(q.name) +
      '"></label><label>Colour<input type="color" id="color" value="' +
      q.color +
      '"></label></div><label>Role or custom title<input list="roles" id="role" maxlength="70" value="' +
      esc(q.role) +
      '"><datalist id="roles">' +
      options(Object.keys(templates.roles).map((k) => [k, k])) +
      '</datalist></label><small id="description"></small><label>Extra instructions<textarea id="instructions" rows="3" maxlength="1600">' +
      esc(q.instructions) +
      '</textarea></label><label>Room<select id="room">' +
      options(
        state.rooms.map((r) => [r.id, r.name]),
        q.room,
      ) +
      "</select></label>" +
      modelFields(q) +
      '<label><input id="enabled" type="checkbox" ' +
      (q.enabled ? "checked" : "") +
      '> Listening and speaking</label><div class="row"><button class="gold" id="save">Save persona</button>' +
      (p ? '<button class="danger" id="remove">Remove</button>' : "") +
      "</div>",
  );
  modelSetup(false);
  $("role").oninput = () =>
    ($("description").textContent = Object.hasOwn(
      templates.roles,
      $("role").value,
    )
      ? templates.roles[$("role").value]
      : "Custom role");
  $("role").oninput();
  $("save").onclick = async () => {
    const body = { id: q.id, enabled: $("enabled").checked };
    for (const k of [
      "name",
      "color",
      "role",
      "room",
      "instructions",
      "provider",
      "model",
    ])
      body[k] = $(k).value;
    if (await action("edit", body)) $("modal").close();
  };
  if (p)
    $("remove").onclick = async () => {
      if (await action("remove", { id: p.id })) $("modal").close();
    };
}
$("settings").onclick = settings;
$("add").onclick = () => persona();
$("presets").onclick = () => {
  modal(
    "Quick-start casts",
    '<p>Replace the cast and their private impressions. Keep the room history and use the first persona’s model.</p><p>Roundtable · Guide, Chronicle, Sage, Eureka, Socrates</p><p>Open circle · Sage, Eureka, Quill, Bright, Quest</p><div class="row">' +
      templates.casts.map((c) => "<button>" + c + "</button>").join("") +
      "</div>",
  );
  $("fields")
    .querySelectorAll("button")
    .forEach(
      (b) =>
        (b.onclick = async () => {
          if (await action("preset", { name: b.textContent }))
            $("modal").close();
        }),
    );
};
$("diagnostics").onclick = () =>
  modal(
    "Skipped background calls",
    "<p>Latest ten skips this run. Completed replies stay in the transcript. Usage is counted even if no text was saved.</p>" +
      state.diagnostics
        .slice()
        .reverse()
        .map(
          (d) =>
            '<div class="note"><strong>Turn ' +
            d.turn +
            " · " +
            esc(d.stage) +
            "</strong><p>" +
            esc(d.message) +
            "</p></div>",
        )
        .join(""),
  );
let budget,
  pendingBudget = false;
$("tokens").onclick = () => {
  modal(
    "Run budget",
    "<p>Provider charges can apply. Each turn may make three calls, including room changes and memories. All count against the limit. The limit is a token allowance, not a currency cap. The server reserves input bytes plus framing and the maximum reply before each call. Missing usage and interrupted requests keep this estimate.</p><p>Lifetime usage including estimates · " +
      fmt(state.total) +
      '</p><label>Tokens per new run<input type="number" id="budget" min="256" max="10000000" value="' +
      budget +
      '"></label><p>Start and One turn each begin a new budget. Pause stops pending generation.</p><button class="gold" id="save">Set budget</button>',
  );
  $("save").onclick = () => {
    if (!$("budget").reportValidity() || !$("budget").value) return;
    budget = Number($("budget").value);
    $("modal").close();
    pendingBudget = true;
    render();
  };
};
$("run").onclick = () =>
  state.running ? action("pause") : action("run", { budget });
$("step").onclick = () => action("step", { budget });
$("message").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("speak").requestSubmit();
  }
};
$("speak").onsubmit = async (e) => {
  e.preventDefault();
  if (
    await action("say", {
      room,
      text: $("message").value,
      event: $("kind").value === "event",
    })
  ) {
    $("message").value = "";
    bottom();
  }
};
const source = new EventSource("/api/events");
source.addEventListener("state", (event) => {
  const first = !state;
  state = JSON.parse(event.data);
  if (state.running && state.budget === budget) pendingBudget = false;
  if (!pendingBudget) budget = state.budget;
  render(first);
  if (first && until > state.seq) until = 0;
});
source.addEventListener("draft", (event) => {
  state.draft = JSON.parse(event.data);
  drawDraft();
});
source.onerror = () => {
  $("status").textContent = "Reconnecting";
};
