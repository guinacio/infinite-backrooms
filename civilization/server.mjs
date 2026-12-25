import http from "node:http";
import { createInterface } from "node:readline";
import {
  statSync,
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  renameSync,
  createReadStream,
} from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import {
  fresh,
  edit,
  remove,
  preset,
  casts,
  roles,
  providers,
  choose,
  record,
  dialogue,
  reflection,
  remember,
  placePrompt,
  readPlace,
  heard,
  clean,
} from "./conversation.mjs";
import { connection, listModels, stream } from "./providers.mjs";
const root = fileURLToPath(new URL(".", import.meta.url)),
  dir = process.env.BACKROOMS_DATA || join(root, "data");
const port = Number(process.env.PORT || 5187);
mkdirSync(dir, { recursive: true, mode: 0o700 });
const file = join(dir, "observatory.json"),
  log = join(dir, "transcript.jsonl");
const s = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : fresh();
const connections = new Map([["ollama", connection({})]]);
for (const provider of ["openai", "anthropic"])
  if (process.env[provider.toUpperCase() + "_API_KEY"])
    connections.set(provider, connection({ provider }));
const listeners = new Set();
const limits = {
  Speech: 1024,
  Archive: 1536,
  "Room reader": 384,
  Impression: 512,
};
const sideTimeout = Number(process.env.SIDE_TIMEOUT_MS) || 45000;
s.diagnostics ??= [];
const checkedLocalModels = new Set();
let running = false,
  task = null,
  timer,
  phase = "Paused",
  draft = null,
  error = "",
  one = false;
function save() {
  writeFileSync(file + ".tmp", JSON.stringify(s), { mode: 0o600 });
  renameSync(file + ".tmp", file);
}
function append(entry) {
  appendFileSync(log, JSON.stringify(entry) + "\n", { mode: 0o600 });
}
function view() {
  const connected = Object.fromEntries(
    [...connections].map(([k, v]) => [
      k,
      { baseUrl: k === "custom" ? v.root : undefined, key: !!v.apiKey },
    ]),
  );
  return { ...s, connected, running, busy: !!task, phase, draft, error };
}
function notify(event = "state", value = view()) {
  const frame = "event: " + event + "\ndata: " + JSON.stringify(value) + "\n\n";
  for (const res of listeners)
    if (!res.write(frame) && res.writableLength > 2_000_000) res.destroy();
}
function pause(reason = "Paused") {
  running = false;
  clearTimeout(timer);
  task?.abort();
  phase = reason;
  draft = null;
  save();
  notify();
}
function live(signal) {
  signal.throwIfAborted();
}
async function generate(p, messages, stage, signal, background = false) {
  const cap = limits[stage];
  live(signal);
  const config = connections.get(p.provider);
  if (!config || !p.model)
    throw Error(
      "Set a connection and model for " + p.name + " in Settings or Cast.",
    );
  // Reserve one token per UTF-8 byte plus framing before any outbound call.
  const reserve = Buffer.byteLength(messages.join("\n")) + 128;
  const limit = Math.min(cap, s.budget - s.used - reserve);
  if (limit < 32) {
    pause("Budget reached");
    live(signal);
  }
  const held = reserve + limit;
  s.used += held;
  s.total += held;
  phase = stage;
  draft = !background
    ? { room: p.room, name: p.name, color: p.color, text: "", thinking: "" }
    : null;
  const previous = s.estimated;
  s.estimated = true;
  save();
  notify();
  const timeout = AbortSignal.timeout(background ? sideTimeout : 120000);
  let actual;
  try {
    const result = await stream(
      config,
      p.model,
      messages,
      limit,
      AbortSignal.any([signal, timeout]),
      (chunk) => {
        live(signal);
        if (draft) {
          Object.assign(draft, chunk);
          notify("draft", draft);
        }
      },
      background,
    );
    actual = result.usage;
    live(signal);
    return result;
  } catch (e) {
    actual = e.usage;
    live(signal);
    const message = timeout.aborted
      ? "Provider timed out."
      : e.message.slice(0, 200);
    if (!background) throw Error(stage + " · " + message);
    s.diagnostics.push({ stage, turn: s.turns, message });
    s.diagnostics = s.diagnostics.slice(-10);
    return null;
  } finally {
    draft = null;
    if (actual) {
      s.used += actual - held;
      s.total += actual - held;
      s.estimated = previous;
    }
  }
}
async function turn() {
  if (!running || task) return;
  const controller = (task = new AbortController()),
    signal = controller.signal;
  try {
    const selection = choose(s),
      { p, archive } = selection;
    if (p.provider === "ollama" && !checkedLocalModels.has(p.model)) {
      const models = await listModels(connections.get("ollama"), signal);
      live(signal);
      if (!models.includes(p.model))
        throw Error(
          "Choose an installed local Ollama model for " + p.name + ".",
        );
      checkedLocalModels.add(p.model);
    }
    const through = s.seq;
    const answer = await generate(
      p,
      dialogue(s, selection),
      archive ? "Archive" : "Speech",
      signal,
    );
    live(signal);
    if (selection.pivot && !archive) {
      s.lastPivot ??= {};
      s.lastPivot[p.room] = s.turns + 1;
    }
    s.answered ??= {};
    s.answered[p.room] = through;
    const line = record(
      s,
      p.room,
      archive ? "archive" : "speech",
      answer.text,
      p,
      answer.thinking,
    );
    append(line);
    save();
    notify();
    const room = p.room;
    const others = s.cast.filter(
      (q) =>
        q !== p &&
        q.enabled &&
        q.room === room &&
        heard(s, p).some((l) => l.author === q.id),
    );
    const target = others.sort(
      (a, b) => (p.views[a.id]?.turn || 0) - (p.views[b.id]?.turn || 0),
    )[0];
    const movement =
      /\b(walk|head|step|wander|slip|go|enter|leave|drift|follow|move)\w*\b/i.test(
        line.text,
      );
    if (s.turns % 2 === 0 || movement || s.turns === 1) {
      // Let an unambiguous first-person departure stand on its own.
      const departure = movement && readPlace(s, room, line, "none");
      const result =
        !departure &&
        (await generate(p, placePrompt(s, room), "Room reader", signal, true));
      live(signal);
      const change =
        departure || (result && readPlace(s, room, line, result.text));
      if (change) {
        append({ kind: "place", change });
        save();
        notify();
      }
    }
    if (target && p.room === room) {
      const result = await generate(
        p,
        reflection(s, p, target),
        "Impression",
        signal,
        true,
      );
      live(signal);
      if (result) remember(s, p, target, result.text, line.id);
    }
    if (s.used >= s.budget) pause("Budget reached");
    else if (one) pause();
  } catch (e) {
    if (!signal.aborted) {
      error =
        e.name === "TimeoutError"
          ? "Provider timed out."
          : e.message.slice(0, 220);
      pause("Stopped");
    }
  } finally {
    task = null;
    draft = null;
    if (running) {
      phase = "Listening";
      timer = setTimeout(
        turn,
        Math.max(10, Number(process.env.TURN_DELAY_MS) || 1500),
      );
    }
    save();
    notify();
  }
}
function interrupt() {
  if (task) {
    task.abort();
    draft = null;
  }
}
function modify(path, b) {
  switch (path) {
    case "pause":
      pause();
      return;
    case "run":
    case "step": {
      if (task || running) throw Error("Wait for the current request to stop.");
      if (
        !Number.isSafeInteger(b.budget) ||
        b.budget < 256 ||
        b.budget > 10000000
      )
        throw Error("Use a budget of 256–10,000,000 tokens.");
      const active = s.cast.filter((p) => p.enabled);
      if (!active.length) throw Error("Enable a persona first.");
      const missing = active.find(
        (p) => !connections.has(p.provider) || !p.model,
      );
      if (missing)
        throw Error(
          "Choose a provider and model for " +
            missing.name +
            " in Settings or Cast.",
        );
      checkedLocalModels.clear();
      one = path === "step";
      s.budget = b.budget;
      s.diagnostics = [];
      s.used = 0;
      s.estimated = false;
      error = "";
      running = true;
      void turn();
      return;
    }
    case "say": {
      const entry = record(
        s,
        b.room,
        b.event ? "event" : "observer",
        clean(b.text, 2000),
      );
      append(entry);
      break;
    }
    case "edit":
      edit(s, b);
      interrupt();
      break;
    case "remove":
      remove(s, b.id);
      interrupt();
      break;
    case "preset": {
      if (running || task) throw Error("Pause before replacing the cast.");
      const { provider, model } = s.cast[0] || {
        provider: "ollama",
        model: "",
      };
      preset(s, b.name, { provider, model });
      break;
    }
    case "config": {
      if (running || task) throw Error("Pause before changing connections.");
      const config = connection(b, connections.get(b.provider));
      const model = clean(b.model, 180);
      if (b.applyAll && !model) throw Error("Select a model or enter its ID.");
      connections.set(config.provider, config);
      if (b.applyAll)
        for (const p of s.cast)
          Object.assign(p, { model, provider: config.provider });
      error = "";
      break;
    }
    case "disconnect":
      if (running || task) throw Error("Pause first.");
      if (b.provider !== "ollama") connections.delete(b.provider);
      break;
    default:
      throw Error("Unknown action.");
  }
  save();
  notify();
}
const files = {
  "/": "index.html",
  "/app.js": "app.js",
  "/style.css": "style.css",
  "/favicon.svg": "favicon.svg",
  "/corridor.svg": "corridor.svg",
};
const mime = {
  html: "text/html",
  js: "text/javascript",
  css: "text/css",
  svg: "image/svg+xml",
};
const server = http.createServer(async (req, res) => {
  const host = req.headers.host;
  const send = (value, status = 200) => {
    res.writeHead(status, {
      "Content-Type": "application/json; charset=utf-8",
    });
    res.end(JSON.stringify(value));
  };
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader(
    "Content-Security-Policy",
    "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
  );
  if (!["localhost:" + port, "127.0.0.1:" + port].includes(host))
    return send({ error: "Local access only" }, 403);
  try {
    const path = req.url;
    if (req.method === "GET") {
      if (Object.hasOwn(files, path)) {
        const name = files[path];
        res.setHeader(
          "Content-Type",
          mime[name.split(".").pop()] + "; charset=utf-8",
        );
        return res.end(readFileSync(join(root, "public", name)));
      }
      if (path === "/api/state") return send(view());
      if (path === "/api/templates")
        return send({ roles, casts: Object.keys(casts), providers });
      if (path === "/api/events") {
        res.writeHead(200, {
          "Content-Type": "text/event-stream",
          Connection: "keep-alive",
        });
        listeners.add(res);
        res.on("close", () => listeners.delete(res));
        res.write("event: state\ndata: " + JSON.stringify(view()) + "\n\n");
        return;
      }
      if (path === "/api/export") {
        res.setHeader(
          "Content-Disposition",
          'attachment; filename="observatory.json"',
        );
        res.setHeader("Content-Type", "application/json");
        res.write('{"snapshot":' + JSON.stringify(s) + ',"transcript":[');
        if (existsSync(log)) {
          const lines = createInterface({
            input: createReadStream(log, {
              end: Math.max(0, statSync(log).size - 1),
            }),
          });
          let first = true;
          for await (const line of lines) {
            if (!line) continue;
            res.write((first ? "" : ",") + line);
            first = false;
          }
        }
        return res.end("]}");
      }
    }
    if (req.method === "POST" && path.startsWith("/api/")) {
      if (
        req.headers.origin !== "http://" + host ||
        req.headers["content-type"]?.split(";")[0] !== "application/json"
      )
        return send({ error: "Same-origin JSON required." }, 403);
      let raw = "";
      req.setEncoding("utf8");
      for await (const chunk of req) {
        raw += chunk;
        if (raw.length > 16000) throw Error("Request too large.");
      }
      let b;
      try {
        b = JSON.parse(raw || "{}");
      } catch {
        throw Error("Invalid request.");
      }
      if (path === "/api/models")
        return send({
          models: await listModels(connection(b, connections.get(b.provider))),
        });
      modify(path.slice(5), b);
      return send({ ok: true });
    }
    send({ error: "Not found" }, 404);
  } catch (e) {
    if (!res.headersSent) send({ error: e.message.slice(0, 240) }, 400);
    else res.destroy();
  }
});
server.listen(port, "127.0.0.1", () =>
  console.log("Observatory at http://127.0.0.1:" + port),
);
for (const sig of ["SIGINT", "SIGTERM"])
  process.on(sig, () => {
    pause();
    for (const res of listeners) res.end();
    server.closeAllConnections();
    server.close(() => process.exit(0));
  });
