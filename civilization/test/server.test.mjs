import test from "node:test";
import assert from "node:assert/strict";
import { fixture, waitFor } from "./fixture.mjs";
const config = { provider: "ollama", model: "fixture", applyAll: true };
test("SSE, cancellation, live edits, room isolation, token exhaustion and restart", async (t) => {
  const f = await fixture();
  t.after(f.close);
  assert.equal(
    (await f.post("config", config, "https://evil.test")).status,
    403,
  );
  await f.post("config", config);
  await f.post("say", { text: "secret-room", room: "pool", event: true });
  const feed = await fetch(f.url + "/api/events");
  const reader = feed.body.pipeThrough(new TextDecoderStream()).getReader();
  f.block = true;
  await f.post("run", { budget: 20000 });
  let events = "";
  while (!events.includes("Visible thought"))
    events += (await reader.read()).value;
  assert.match(events, /event: draft/);
  await reader.cancel();
  await f.post("pause");
  await waitFor(async () => f.cancelled && !(await f.state()).busy);
  assert.equal((await f.state()).turns, 0);
  await f.post("run", { budget: 40000 });
  await waitFor(async () => (await f.state()).draft?.thinking);
  const person = { ...(await f.state()).cast[0], id: undefined, name: "River" };
  await f.post("edit", person);
  await waitFor(() => f.cancelled >= 2);
  let river = (await f.state()).cast.at(-1);
  assert.equal(river.name, "River");
  await f.post("edit", { ...river, role: "Artist", enabled: false });
  assert.equal((await f.state()).cast.at(-1).role, "Artist");
  await f.post("remove", { id: river.id });
  assert.equal((await f.state()).cast.length, 5);
  assert.ok((await f.state()).running);
  await f.post("pause");
  await waitFor(async () => !(await f.state()).busy);
  f.block = false;
  await f.post("run", { budget: 3400 });
  await waitFor(
    async () => !(await f.state()).busy && !(await f.state()).running,
  );
  const s = await f.state();
  assert.equal(s.phase, "Budget reached");
  assert.ok(s.used <= 3400 && s.turns > 0);
  assert.ok(
    f.requests.every((r) => !JSON.stringify(r).includes("secret-room")),
  );
  assert.ok(s.changes.length);
  await f.post("config", {
    provider: "custom",
    baseUrl: "https://example.test/v1",
    apiKey: "fixture-secret",
  });
  const dump = await (await fetch(f.url + "/api/export")).text();
  assert.ok(!dump.includes("fixture-secret"));
  assert.ok(JSON.parse(dump).transcript.length >= 2);
  await f.stop();
  await f.start();
  const restored = await f.state();
  assert.deepEqual(restored.lines, s.lines);
  assert.equal(restored.running, false);
  assert.ok(!restored.connected.custom);
});
test("long unattended HTTP mock run retains distinct directed impressions and archive", async (t) => {
  const f = await fixture();
  t.after(f.close);
  await f.post("config", config);
  await f.post("run", { budget: 200000 });
  await waitFor(async () => {
    const s = await f.state();
    if (s.error) throw Error(s.error);
    return s.turns >= 125;
  }, 35000);
  await f.post("pause");
  const s = await f.state();
  assert.equal(s.running, false);
  assert.ok(s.lines.some((l) => l.kind === "archive"));
  const views = s.cast.flatMap((p) =>
    Object.values(p.views).map((v) => v.text),
  );
  assert.ok(new Set(views).size >= 8);
  assert.ok(
    views.some((x) => x.includes("fond")) &&
      views.some((x) => x.includes("wary")),
  );
  assert.ok(s.cast.every((p) => Object.keys(p.views).length > 0));
});
