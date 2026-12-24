import test from "node:test";
import assert from "node:assert/strict";
import {
  fresh,
  record,
  edit,
  choose,
  context,
  dialogue,
  remember,
  opinion,
  readPlace,
  applyPlace,
  neighbors,
  roles,
} from "../conversation.mjs";
test("original roles, custom instructions and mentions bias without fixed rotation", () => {
  const s = fresh();
  assert.equal(Object.keys(roles).length, 18);
  const p = edit(s, {
    name: "Ana M.",
    role: "Cartographer",
    instructions: "Draw maps",
    color: "#abcdef",
    room: "lobby",
    provider: "ollama",
    enabled: true,
  });
  assert.match(context(s, p), /Cartographer\nDraw maps/);
  record(s, "lobby", "observer", "Hey @Ana M.!");
  const hits = Array.from({ length: 100 }, (_, i) =>
    choose(s, () => i / 100),
  ).filter((x) => x.p === p).length;
  assert.ok(hits > 70 && hits < 100);
});
test("stale conversations summon a moderator and substantial ones an archivist", () => {
  const s = fresh();
  for (let i = 0; i < 8; i++)
    record(s, "lobby", "speech", "Another yellow question repeated", s.cast[2]);
  assert.equal(choose(s, () => 0).moderator, true);
  assert.equal(choose(s, () => 0.7).archive, true);
});
test("a persona cannot hear across rooms, while away, or while off", () => {
  const s = fresh(),
    p = s.cast[1];
  p.room = "pool";
  record(s, "lobby", "observer", "secret-A");
  p.room = "lobby";
  p.enabled = false;
  record(s, "lobby", "event", "secret-B");
  p.enabled = true;
  record(s, "pool", "event", "secret-C");
  record(s, "lobby", "observer", "audible");
  const prompt = dialogue(s, { p }).join(" ");
  assert.doesNotMatch(prompt, /secret/);
  assert.match(prompt, /audible/);
});
test("reversible impressions and fading recall", () => {
  const s = fresh(),
    [p, q] = s.cast;
  remember(s, p, q, "I trust them", 1);
  assert.equal(opinion(s, p, q), "I trust them");
  remember(s, p, q, "They betrayed me", 2);
  assert.equal(opinion(s, p, q), "They betrayed me");
  for (let i = 0; i < 60; i++) record(s, "lobby", "speech", "time passes", q);
  assert.equal(opinion(s, p, q), "");
});
test("only bounded, local, linked changes and actual exits are accepted", () => {
  const s = fresh(),
    p = s.cast[0];
  record(s, "lobby", "speech", "A room made of static.", p);
  for (const out of [
    "open | 1 | <script>",
    "close | 3 | Long Hall",
    "wander | 1 | Long Hall",
    "open | 1 | " + "a".repeat(128),
    "run | 1 | command",
  ])
    assert.equal(applyPlace(s, "lobby", out), undefined);
  assert.equal(applyPlace(s, "pool", "wall | 1 | leak"), undefined);
  assert.equal(applyPlace(s, "lobby", "open | 1 | Static").cause, 1);
  record(s, "lobby", "speech", "I walk into Static.", p);
  applyPlace(s, "lobby", "wander | 2 | Static");
  assert.equal(p.room, "r1");
  record(s, "lobby", "event", "Door clicks shut");
  applyPlace(s, "lobby", "close | 3 | Static");
  assert.equal(neighbors(s, p.room).length, 0);
});

test("room reader follows explicit departures and echoes only repeated phrases", () => {
  const s = fresh(),
    [p, q] = s.cast;
  record(s, "lobby", "speech", "We have an appointment with yesterday.", p);
  const joke = record(
    s,
    "lobby",
    "speech",
    "An appointment with yesterday. What time?",
    q,
  );
  assert.equal(readPlace(s, "lobby", joke, "bad format"), undefined);
  const repeated = record(
    s,
    "lobby",
    "speech",
    "An appointment with yesterday. Impossible.",
    p,
  );
  assert.equal(readPlace(s, "lobby", repeated, "bad format").echo, true);
  const walk = record(s, "lobby", "speech", "I step into Long Hall.", q);
  assert.equal(readPlace(s, "lobby", walk, "none").destination, "hall");
  assert.equal(q.room, "hall");
});
