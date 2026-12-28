import test from "node:test";
import assert from "node:assert/strict";
import {
  fresh,
  record,
  applyPlace,
  neighbors,
  placePrompt,
  readPlace,
} from "../conversation.mjs";
import { fixture, waitFor } from "./fixture.mjs";
import { readFile, writeFile } from "node:fs/promises";

function change(s, room, kind, name) {
  const line = record(s, room, "event", kind + " " + name);
  return applyPlace(s, room, kind + " | " + line.id + " | " + name);
}

test("a sealed door works from either side across cycles at the cap", () => {
  const s = fresh();
  for (let i = 0; i < 13; i++) change(s, "lobby", "open", "Gallery " + i);
  assert.equal(s.rooms.length, 16);
  const rooms = structuredClone(s.rooms);
  for (const [side, name] of [
    ["r1", "The Lobby"],
    ["lobby", "Gallery 0"],
    ["lobby", "Gallery 0"],
  ]) {
    assert.equal(change(s, "lobby", "close", "Gallery 0").kind, "close");
    assert.equal(neighbors(s, "r1").length, 0);
    assert.equal(change(s, "lobby", "open", "Gallery 0"), undefined);
    assert.equal(change(s, "r1", "open", "New wing"), undefined);
    const c = change(s, side, "reopen", name);
    assert.equal(c.kind, "reopen");
    assert.equal(c.cause, s.seq);
    assert.equal(c.quote, s.lines.at(-1).text);
    assert.deepEqual(neighbors(s, "r1"), [s.rooms[0]]);
    assert.equal(change(s, "r1", "reopen", "The Lobby"), undefined);
    assert.equal(s.doors.length, 15);
    assert.deepEqual(s.rooms, rooms);
  }
});

test("reopen requires an unused recent local source after closure and the exact sealed edge", () => {
  const s = fresh();
  record(s, "hall", "event", "Before");
  change(s, "lobby", "close", "Long Hall");
  assert.match(placePrompt(s, "hall")[1], /Sealed exits: The Lobby/);
  assert.doesNotMatch(placePrompt(s, "pool")[1], /Sealed exits/);
  assert.equal(applyPlace(s, "hall", "reopen | 1 | The Lobby"), undefined);
  const old = record(s, "hall", "event", "Tap");
  for (let i = 0; i < 6; i++) record(s, "hall", "event", "Wait");
  assert.equal(
    applyPlace(s, "hall", "reopen | " + old.id + " | The Lobby"),
    undefined,
  );
  const local = record(s, "lobby", "event", "Knock");
  assert.equal(
    applyPlace(s, "hall", "reopen | " + local.id + " | The Lobby"),
    undefined,
  );
  for (const name of ["The Lobby", "Poolrooms", "Unknown", "Long", "<script>"])
    assert.equal(change(s, "lobby", "reopen", name), undefined);
  assert.equal(change(s, "hall", "reopen", "Poolrooms"), undefined);
  const used = change(s, "hall", "object", "Key");
  assert.equal(
    applyPlace(s, "hall", "reopen | " + used.cause + " | The Lobby"),
    undefined,
  );
  assert.deepEqual(s.doors, [["hall", "pool"]]);
});

test("reopening after Place history rolls off leaves hearing local until a voluntary crossing", () => {
  let s = fresh();
  const [p, q] = s.cast;
  q.room = "hall";
  change(s, "hall", "close", "The Lobby");
  for (let i = 0; i < 101; i++) change(s, "pool", "object", "Foam " + i);
  s = JSON.parse(JSON.stringify(s));
  assert.ok(s.changes.every((c) => c.kind === "object"));
  const line = record(
    s,
    "lobby",
    "speech",
    "I walk into Long Hall.",
    s.cast[0],
  );
  assert.equal(readPlace(s, "lobby", line, "none"), undefined);
  assert.equal(change(s, "lobby", "reopen", "long hall").destination, "hall");
  assert.equal(s.cast[0].room, "lobby");
  const walk = record(
    s,
    "lobby",
    "speech",
    "I walk into Long Hall.",
    s.cast[0],
  );
  assert.ok(!walk.heard.includes(q.id));
  assert.equal(readPlace(s, "lobby", walk, "none").kind, "wander");
  assert.equal(s.cast[0].room, "hall");
  assert.deepEqual(record(s, "hall", "speech", "Hello", s.cast[0]).heard, [
    p.id,
    q.id,
  ]);
});

test("legacy saves recover recorded closures only, without changing old events", () => {
  const s = fresh();
  change(s, "hall", "close", "Poolrooms");
  delete s.sealed;
  const old = structuredClone(s.changes);
  assert.equal(change(s, "pool", "reopen", "The Lobby"), undefined);
  assert.equal(change(s, "pool", "reopen", "Long Hall").destination, "hall");
  assert.deepEqual(s.changes.slice(0, 1), old);
});

test("server loads an old closure and saves the reopened door across restart", async (t) => {
  const f = await fixture();
  t.after(f.close);
  const s = fresh();
  change(s, "lobby", "close", "Long Hall");
  delete s.sealed;
  await f.stop();
  await writeFile(f.dir + "/observatory.json", JSON.stringify(s));
  await f.start();
  await f.post("config", {
    provider: "ollama",
    model: "fixture",
    applyAll: true,
  });
  f.placeReply = (id) => "reopen | " + id + " | Long Hall";
  await f.post("step", { budget: 12000 });
  await waitFor(async () => {
    const v = await f.state();
    return v.turns === 1 && !v.busy;
  });
  const log = await readFile(f.dir + "/transcript.jsonl", "utf8");
  assert.match(log, /"kind":"reopen"/);
  await f.stop();
  await f.start();
  const saved = await f.state();
  assert.equal(saved.changes.at(-1).kind, "reopen");
  assert.deepEqual(saved.sealed, []);
  assert.equal(neighbors(saved, "lobby")[0].id, "hall");
  assert.equal(await readFile(f.dir + "/transcript.jsonl", "utf8"), log);
});

test("a departure cannot evict the only evidence of a legacy closure", () => {
  const s = fresh();
  change(s, "pool", "close", "Long Hall");
  for (let i = 0; i < 99; i++) change(s, "pool", "object", "Tile " + i);
  delete s.sealed;
  const walk = record(s, "lobby", "speech", "I walk into Long Hall.", s.cast[0]);
  assert.equal(readPlace(s, "lobby", walk, "none").kind, "wander");
  assert.ok(s.changes.every((c) => c.kind !== "close"));
  assert.equal(change(s, "hall", "reopen", "Poolrooms").destination, "pool");
});
