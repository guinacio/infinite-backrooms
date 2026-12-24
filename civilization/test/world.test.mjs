import test from "node:test";
import assert from "node:assert/strict";
import {
  makeWorld,
  demoWorld,
  demoStep,
  inject,
  applyAction,
  validateAction,
  nextAgent,
  validateWorld,
  pair,
  MAX_HISTORY,
  MAX_MEMORY,
  MAX_LORE,
} from "../public/world.js";
test("same seed and same interventions produce identical worlds", () => {
  const a = makeWorld(53),
    b = makeWorld(53);
  for (let i = 0; i < 250; i++) {
    if (i % 21 === 0) {
      inject(a, "door");
      inject(b, "door");
    }
    demoStep(a);
    demoStep(b);
  }
  assert.deepEqual(a, b);
  validateWorld(a);
});
test("initial demo has meaningful records and stable seeded world", () => {
  const s = demoWorld();
  assert.equal(s.tick, 32);
  assert(s.history.some((e) => e.kind === "incident"));
  assert(s.lore.length > 0);
  assert.deepEqual(s, demoWorld());
  validateWorld(s);
});
test("no starved persona and bounded retained state after 2400 turns", () => {
  const s = makeWorld();
  for (let i = 0; i < 2400; i++) {
    if (i % 10 === 0) inject(s, "door");
    demoStep(s);
  }
  assert(
    s.agents.every((a) => a.turns === 400 && a.memories.length <= MAX_MEMORY),
  );
  assert(s.history.length <= MAX_HISTORY);
  assert(s.lore.length <= MAX_LORE);
  validateWorld(s);
});
test("intervention changes resources and all residents witness it", () => {
  const s = makeWorld(),
    before = s.resources.power,
    e = inject(s, "blackout");
  assert.equal(s.resources.power, before - 25);
  assert(s.agents.every((a) => a.memories.some((m) => m.id === e.id)));
  assert.equal(s.lore[0].id, e.id);
  assert.equal(s.tick, 0);
});
test("different observer interventions create different world trajectories", () => {
  const a = makeWorld(33),
    b = makeWorld(33);
  inject(a, "blackout");
  inject(b, "gift");
  for (let i = 0; i < 48; i++) {
    demoStep(a);
    demoStep(b);
  }
  assert.notDeepEqual(a.resources, b.resources);
  assert.notDeepEqual(a.history, b.history);
});
test("invalid/out-of-turn proposal never changes world", () => {
  const s = makeWorld(),
    before = structuredClone(s);
  for (const p of [
    { type: "hack", text: "x" },
    { type: "move", target: "unknown", text: "x" },
    { type: "talk", target: "moss", text: "x" },
    { type: "repair", text: "x" },
    { type: "reflect", text: "" },
  ])
    assert.throws(() => applyAction(s, "atlas", p));
  assert.throws(() => applyAction(s, "reed", { type: "reflect", text: "x" }));
  assert.deepEqual(s, before);
});
test("valid social action changes only the intended trust edge and memories", () => {
  const s = makeWorld();
  applyAction(s, "atlas", {
    type: "move",
    target: "archive",
    text: "Meet Vesper",
  });
  applyAction(s, "vesper", {
    type: "cooperate",
    target: "atlas",
    text: "Compare records",
    belief: "Trust can be earned.",
    lore: "We compared records.",
  });
  assert.equal(s.trust[pair("atlas", "vesper")], 8);
  assert.equal(s.trust[pair("atlas", "moss")], 0);
  assert(s.agents[0].memories.at(-1).text.includes("Compare"));
  assert.equal(s.agents[1].belief, "Trust can be earned.");
  assert.equal(s.lore.length, 1);
});
test("snapshot validation defends incompatible or malicious fields", () => {
  const s = demoWorld();
  assert.deepEqual(validateWorld(JSON.parse(JSON.stringify(s))), s);
  for (const mutate of [
    (x) => (x.version = 9),
    (x) => (x.agents[0].color = '";onclick="alert(1)'),
    (x) => (x.lore[0].id = "<img>"),
    (x) => x.tick++,
    (x) => (x.resources.power = -1),
    (x) => (x.history[0].text = null),
  ]) {
    const x = structuredClone(s);
    mutate(x);
    assert.throws(() => validateWorld(x));
  }
});
test("irrelevant action targets are discarded, output bounded", () => {
  const s = makeWorld(),
    p = validateAction(s, nextAgent(s), {
      type: "reflect",
      target: "moss",
      text: "a".repeat(800),
      lore: "b".repeat(800),
    });
  assert.equal(p.target, null);
  assert.equal(p.text.length, 420);
  assert.equal(p.lore.length, 180);
});
