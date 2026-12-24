import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, ms = 11000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    try {
      const v = await fn();
      if (v) return v;
    } catch {}
    await sleep(25);
  }
  throw Error("Timed out");
}
async function listen(server) {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return server.address().port;
}
test("local service: real HTTP path, mock Ollama, validation, limits, cancel and restart", async (t) => {
  let response = {
      type: "reflect",
      text: "I reviewed my memories.",
      belief: "Observation requires patience.",
    },
    delay = 0,
    requests = 0,
    lastPrompt;
  const mock = createServer(async (req, res) => {
    res.setHeader("Content-Type", "application/json");
    if (req.url === "/api/tags")
      return res.end(
        JSON.stringify({
          models: [
            { name: "fixture:latest", size: 1024 },
            { name: "fixture:cloud", size: 1 },
            { name: "remote:alias", size: 1, remote_host: "elsewhere" },
          ],
        }),
      );
    let body = "";
    for await (const b of req) body += b;
    if (req.url === "/v1/models")
      return res.end(JSON.stringify({ data: [{ id: "fixture-chat" }] }));
    if (req.url === "/v1/chat/completions") {
      if (req.headers.authorization !== "Bearer test-session-secret") {
        res.writeHead(401);
        return res.end("Invalid credentials");
      }
      return res.end(
        JSON.stringify({
          choices: [
            {
              message: {
                content: "```json\n" + JSON.stringify(response) + "\n```",
              },
            },
          ],
        }),
      );
    }
    requests++;
    lastPrompt = JSON.parse(body);
    await sleep(delay);
    res.end(JSON.stringify({ message: { content: JSON.stringify(response) } }));
  });
  const mockPort = await listen(mock);
  const temp = createServer();
  const port = await listen(temp);
  await new Promise((r) => temp.close(r));
  const data = await mkdtemp(join(tmpdir(), "backrooms-test-"));
  let child;
  t.after(async () => {
    child?.kill();
    mock.closeAllConnections();
    mock.close();
    await rm(data, { recursive: true, force: true });
  });
  const url = "http://127.0.0.1:" + port;
  const get = async (endpoint) =>
    (await fetch(url + "/api/" + endpoint)).json();
  const post = async (endpoint, input = {}, origin = url) => {
    const r = await fetch(url + "/api/" + endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Origin: origin },
      body: JSON.stringify(input),
    });
    return { status: r.status, body: await r.json() };
  };
  async function start() {
    child = spawn(process.execPath, ["server.mjs"], {
      cwd: new URL("..", import.meta.url),
      env: {
        ...process.env,
        PORT: String(port),
        OLLAMA_URL: "http://127.0.0.1:" + mockPort,
        BACKROOMS_DATA: data,
      },
      stdio: "ignore",
    });
    await waitFor(async () => {
      const r = await get("state");
      return r.world;
    });
  }
  await start();
  assert.deepEqual((await get("models")).models, ["fixture:latest"]);
  assert.equal((await post("config", { model: "fixture:cloud" })).status, 400);
  assert.equal(
    (await post("config", { model: "fixture:latest" }, "https://evil.test"))
      .status,
    403,
  );
  assert.equal((await post("config", { model: "fixture:latest" })).status, 200);
  assert.equal((await post("run", { turns: 121 })).status, 400);
  assert.equal((await post("step")).status, 200);
  await waitFor(async () => {
    const r = await get("state");
    return r.world.tick === 1 && !r.run.busy;
  });
  assert.equal(requests, 1);
  assert.equal(lastPrompt.format, "json");
  assert.equal(lastPrompt.stream, false);
  assert.equal(JSON.parse(lastPrompt.messages[1].content).resident.id, "atlas");
  assert.equal(
    (await get("state")).world.agents[0].belief,
    "Observation requires patience.",
  );
  response = { type: "move", target: "unknown", text: "Invalid" };
  await post("step");
  await waitFor(async () => {
    const r = await get("state");
    return r.run.error && !r.run.busy;
  });
  assert.equal((await get("state")).world.tick, 1);
  response = { type: "reflect", text: "Thinking again." };
  await post("run", { turns: 2, delay: 3000 });
  await waitFor(async () => {
    const r = await get("state");
    return r.world.tick === 3 && !r.run.running && !r.run.busy;
  });
  assert.equal((await get("state")).run.remaining, 0);
  delay = 1000;
  await post("run", { turns: 2 });
  await waitFor(async () => {
    const r = await get("state");
    return r.run.busy;
  });
  await post("pause");
  await waitFor(async () => !(await get("state")).run.busy);
  assert.equal((await get("state")).world.tick, 3);
  await post("incident", { id: "blackout" });
  assert.equal((await get("state")).world.lastIncident.title, "Lights out");
  const exit = new Promise((r) => child.once("exit", r));
  child.kill();
  await exit;
  await start();
  const restored = await get("state");
  assert.equal(restored.world.tick, 3);
  assert.equal(restored.world.lastIncident.title, "Lights out");
  assert.equal(restored.model, "fixture:latest");
  assert.equal(restored.run.running, false);

  const config = {
    provider: "custom",
    baseUrl: "http://127.0.0.1:" + mockPort + "/v1",
    apiKey: "test-session-secret",
    model: "fixture-chat",
  };
  assert.deepEqual((await post("models", config)).body.models, [
    "fixture-chat",
  ]);
  const selected = await post("config", config);
  assert.equal(selected.status, 200);
  assert.ok(!JSON.stringify(selected.body).includes(config.apiKey));
  await post("step");
  await waitFor(async () => (await get("state")).world.tick === 4);
  const snapshot = await get("state");
  assert.equal(snapshot.world.history.at(-1).source, "custom");
  assert.ok(!JSON.stringify(snapshot).includes(config.apiKey));
  const saved = await readFile(join(data, "world.json"), "utf8");
  assert.ok(!saved.includes(config.apiKey));
  assert.ok(!saved.includes(config.baseUrl));
  assert.equal(JSON.parse(saved).model, "");
  assert.equal((await post("disconnect")).body.hasKey, false);
  assert.equal((await post("step")).status, 400);
});
