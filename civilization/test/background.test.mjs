import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fixture, waitFor } from "./fixture.mjs";
async function setup(t, mode) {
  const f = await fixture(mode);
  t.after(f.close);
  await f.post("config", {
    provider: "anthropic",
    apiKey: "fake-key",
    model: "claude-haiku-5-5",
    applyAll: true,
  });
  f.calls = async () =>
    (await readFile(f.dir + "/calls", "utf8"))
      .trim()
      .split("\n")
      .map((x) => JSON.parse(x));
  f.done = () =>
    waitFor(async () => {
      const s = await f.state();
      return !s.busy && !s.running && s;
    });
  return f;
}
test("thinking-only room response does not end speech or lose usage", async (t) => {
  const f = await setup(t, "partial");
  await f.post("run", { budget: 5500 });
  const s = await f.done();
  assert.equal(s.error, "");
  assert.equal(s.phase, "Budget reached");
  assert.ok(s.turns >= 2);
  assert.ok(
    s.diagnostics.some(
      (d) => d.stage === "Room reader" && d.message.includes("max_tokens"),
    ),
  );
  assert.ok(s.diagnostics.some((d) => d.stage === "Impression"));
  assert.ok(s.cast.every((p) => !Object.keys(p.views).length));
  const calls = await f.calls();
  assert.ok(
    calls
      .filter((c) => c.kind !== "speech")
      .every((c) => c.thinking.type === "disabled"),
  );
  assert.equal(
    s.used,
    calls.reduce((n, c) => n + 120 + (c.kind === "speech" ? 20 : c.cap), 0),
  );
  assert.equal(s.estimated, false);
  assert.ok(s.used <= s.budget);
});
test("timeout skips the room reader and conservatively retains the reservation", async (t) => {
  const f = await setup(t, "timeout");
  await f.post("run", { budget: 5500 });
  const s = await f.done();
  assert.ok(s.turns >= 2);
  assert.equal(s.phase, "Budget reached");
  assert.ok(s.diagnostics.some((d) => d.message.includes("timed out")));
  assert.ok(s.estimated && s.used <= s.budget);
});
test("pause during a side call cancels the loop without a skip or a second speaker", async (t) => {
  const f = await setup(t, "pause");
  await f.post("run", { budget: 12000 });
  await waitFor(async () => (await f.state()).phase === "Room reader");
  await f.post("pause");
  const s = await f.done();
  assert.equal(s.phase, "Paused");
  assert.equal(s.turns, 1);
  assert.ok(!s.error && !s.diagnostics.length);
});
test("a capped primary reply is charged and stopped without a transcript line", async (t) => {
  const f = await setup(t, "primary");
  await f.post("run", { budget: 12000 });
  const s = await f.done();
  assert.equal(s.phase, "Stopped");
  assert.match(s.error, /Speech.*max_tokens/);
  assert.equal(s.lines.length, 0);
  assert.equal(s.used, 1144);
  assert.equal(s.estimated, false);
});
test("new default respects a saved lower budget on restart", async (t) => {
  const f = await setup(t, "normal");
  assert.equal((await f.state()).budget, 96000);
  await f.post("step", { budget: 12000 });
  await f.done();
  await f.stop();
  await f.start();
  assert.equal((await f.state()).budget, 12000);
});
test("truncated Note-Taker archive is not recorded or retried silently", async (t) => {
  const f = await setup(t, "archive");
  const { cast } = await f.state();
  for (const p of cast)
    if (p.role !== "Note-Taker") await f.post("remove", { id: p.id });
  for (let i = 0; i < 8; i++)
    await f.post("say", { room: "lobby", text: "Observation " + i });
  await f.post("step", { budget: 9000 });
  const s = await f.done();
  assert.match(s.error, /Archive.*max_tokens/);
  assert.equal(s.turns, 0);
  assert.equal(s.lines.length, 8);
  assert.equal(s.used, 1536 + 120);
  assert.equal((await f.calls()).length, 1);
});
test("HTTP failure in optional work stays local to that stage", async (t) => {
  const f = await setup(t, "http");
  await f.post("run", { budget: 6400 });
  const s = await f.done();
  assert.ok(s.turns > 1 && !s.error);
  assert.match(s.diagnostics[0].message, /429/);
  assert.ok(!JSON.stringify(s).includes("secret diagnostic"));
});
