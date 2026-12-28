import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import { setTimeout as sleep } from "node:timers/promises";
export async function waitFor(fn, timeout = 15000) {
  for (let i = 0; i < timeout / 15; i++) {
    const result = await fn();
    if (result) return result;
    await sleep(15);
  }
  throw Error("Timed out waiting for simulation");
}
export async function fixture(mode, delay = 10) {
  const dir = await mkdtemp(join(tmpdir(), "observatory-test-"));
  const ctl = { dir, block: false, cancelled: 0, requests: [], serial: 0 };
  const mock = createServer(async (req, res) => {
    if (req.url === "/api/tags")
      return res.end(
        JSON.stringify({ models: [{ name: "fixture", size: 10 }] }),
      );
    let raw = "";
    for await (const b of req) raw += b;
    const {
      messages: [{ content: system }, { content: prompt }],
    } = JSON.parse(raw);
    ctl.requests.push({ system, prompt });
    const name = system.split(",")[0].replace("You are ", "");
    const write = (obj) => res.write(JSON.stringify(obj) + "\n");
    write({ message: { thinking: "Visible thought" } });
    write({ message: { content: " " } });
    if (ctl.block) {
      res.on("close", () => ctl.cancelled++);
      return;
    }
    const id = prompt
      .split("\n")
      .findLast((row) => row.startsWith("Line "))
      ?.split(" ")[1];
    const text = system.includes("architecture of the Backrooms")
      ? (ctl.placeReply?.(id) ?? "object | " + id + " | Echo " + id)
      : prompt.includes("private first-person")
        ? name +
          " feels " +
          (ctl.serial % 2 ? "fond" : "wary") +
          " about " +
          prompt.split("feel about ").at(-1).split(" now")[0]
        : "I am " +
          name +
          " and I hear note " +
          ++ctl.serial +
          ". <img src=x onerror=alert(1)>";
    write({ message: { content: text } });
    write({ done: true, prompt_eval_count: 140, eval_count: 20 });
    res.end();
  });
  mock.listen(0, "127.0.0.1");
  await once(mock, "listening");
  const probe = createServer().listen(0, "127.0.0.1");
  await once(probe, "listening");
  const port = probe.address().port;
  await new Promise((resolve) => probe.close(resolve));
  const url = (ctl.url = "http://127.0.0.1:" + port);
  let child;
  ctl.start = async () => {
    child = spawn(
      process.execPath,
      mode
        ? ["--import", "./test/mock-claude.mjs", "server.mjs"]
        : ["server.mjs"],
      {
        cwd: new URL("..", import.meta.url),
        env: {
          ...process.env,
          MOCK_MODE: mode,
          SIDE_TIMEOUT_MS: mode === "timeout" ? "50" : "30000",
          OPENAI_API_KEY: "",
          ANTHROPIC_API_KEY: "",
          BACKROOMS_DATA: dir,
          PORT: String(port),
          TURN_DELAY_MS: String(delay),
          OLLAMA_URL: "http://127.0.0.1:" + mock.address().port,
        },
        stdio: ["ignore", "pipe", "inherit"],
      },
    );
    await once(child.stdout, "data");
  };
  ctl.stop = async () => {
    child.kill();
    await once(child, "exit");
  };
  ctl.close = async () => {
    await ctl.stop();
    mock.closeAllConnections();
    mock.close();
    await rm(dir, { recursive: true, force: true });
  };
  ctl.state = async () => (await fetch(url + "/api/state")).json();
  ctl.post = async (path, data = {}, origin = url) =>
    fetch(url + "/api/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Origin: origin },
      body: JSON.stringify(data),
    });
  await ctl.start();
  return ctl;
}
