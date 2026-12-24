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
  assert.equal(choose(s, () => 0.7).moderator, true);
  record(s, "lobby", "speech", "What is your favorite city?", s.cast[0]);
  s.lastPivot = { lobby: s.turns };
  assert.ok(
    Array.from({ length: 100 }, (_, i) => choose(s, () => i / 100)).some(
      (x) => x.archive,
    ),
  );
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
  assert.equal(opinion(s, p, q), "They betrayed me");
  for (let i = 0; i < 61; i++) record(s, "lobby", "speech", "time passes", q);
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

test("room reader follows explicit departures without manufacturing a fallback inscription", () => {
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
  assert.equal(readPlace(s, "lobby", repeated, "bad format"), undefined);
  const walk = record(s, "lobby", "speech", "I step into Long Hall.", q);
  assert.equal(readPlace(s, "lobby", walk, "none").destination, "hall");
  assert.equal(q.room, "hall");
});

test("Sentinel regression: 23 replies about the paper cup, every one addressing Chronicle", () => {
  for (let seed = 1; seed <= 12; seed++) {
    const s = fresh(),
      count = Object.fromEntries(s.cast.map((p) => [p.name, 0]));
    let x = seed,
      shifts = 0,
      archives = 0;
    const rand = () =>
      (x = (Math.imul(x, 1664525) + 1013904223) >>> 0) / 2 ** 32;
    record(s, "lobby", "event", "@Chronicle, why is this paper cup humming?");
    for (let i = 0; i < 23; i++) {
      const pick = choose(s, rand);
      const { p, archive, pivot } = pick;
      count[p.name]++;
      s.answered = { lobby: s.seq };
      if (pivot && !archive) {
        s.lastPivot = { lobby: s.turns + 1 };
        if (p.role === "Moderator") {
          assert.match(dialogue(s, pick)[1], /unrelated topic/);
          shifts++;
        }
      }
      if (archive) archives++;
      record(
        s,
        "lobby",
        archive ? "archive" : "speech",
        "@Chronicle, did you feel the paper cup humming again? " + i,
        p,
      );
    }
    assert.ok(shifts >= 2, JSON.stringify({ seed, count, shifts }));
    assert.ok(
      count.Chronicle <= 6 &&
        count.Sage >= 3 &&
        Math.min(...Object.values(count)) >= 2,
      JSON.stringify({ seed, count }),
    );
    assert.ok(archives >= 1 && archives <= 3);
  }
});
test("Admit Two: shared question form breaks a loop even without a Moderator", () => {
  const s = fresh();
  s.cast = s.cast.slice(2);
  const replies = [
    "Did you feel the cold spot?",
    "Did you feel the hum?",
    "Did you feel it pause?",
    "Did you feel it drop?",
    "Did you feel the silence?",
  ];
  replies.forEach((text, i) =>
    record(s, "lobby", "speech", text, s.cast[i % 3]),
  );
  const pick = choose(s, () => 0.45);
  assert.ok(pick.pivot);
  assert.match(dialogue(s, pick)[1], /unrelated topic/);
});
test("wall text is a literal contiguous span of the cited line, with a local cooldown", () => {
  const s = fresh();
  record(s, "lobby", "speech", "I said *two* touches, not one.", s.cast[0]);
  record(s, "pool", "event", "Only in the pool");
  record(s, "lobby", "speech", "A second sentence.", s.cast[1]);
  for (const suggestion of [
    "wall | 1 | I said two touches",
    "wall | 1 | Two",
    "wall | 1 | two touches",
    "wall | 1 | A second sentence.",
    "wall | 2 | Only in the pool",
    "wall | 1 | invented",
    "wall | 1 | “touches”",
  ])
    assert.equal(applyPlace(s, "lobby", suggestion), undefined);
  assert.equal(
    applyPlace(s, "lobby", "wall | 1 | *two* touches, not one.").cause,
    1,
  );
  assert.equal(applyPlace(s, "lobby", "wall | 3 | second sentence"), undefined);
  assert.equal(
    applyPlace(s, "lobby", "object | 3 | An alarm clock made of commas").kind,
    "object",
  );
});
test("no movement from questions, suggestions, quoted dialogue or imaginary destinations", () => {
  const s = fresh(),
    p = s.cast[2];
  for (const text of [
    "Should I walk into Long Hall?",
    "I walk into Long Hall?",
    "I walk away from Long Hall.",
    "I walk into Long Hallway.",
    "If I walk into Long Hall",
    "I walk into the kitchen and see Long Hall.",
    "He said “I walk into Long Hall.”",
    "I do not walk into Long Hall.",
  ]) {
    const line = record(s, "lobby", "speech", text, p);
    assert.equal(
      readPlace(s, "lobby", line, "wander | " + line.id + " | Long Hall"),
      undefined,
      text,
    );
    assert.equal(p.room, "lobby");
  }
});
test("older attributed memories are relevant, scoped, bounded and forgotten", () => {
  const s = fresh(),
    [p, q, out] = s.cast;
  out.room = "pool";
  record(s, "lobby", "speech", "@Guide the sapphire was my sister’s.", q);
  for (let i = 0; i < 60; i++) record(s, "lobby", "speech", "Time passes.", q);
  assert.doesNotMatch(context(s, p), /sister/);
  record(s, "lobby", "speech", "I found a sapphire.", q);
  assert.match(context(s, p), /Chronicle said .*sister/);
  p.room = "pool";
  assert.doesNotMatch(context(s, p), /sister/);
  p.room = out.room = "lobby";
  assert.doesNotMatch(context(s, out), /sister/);
  for (let i = 0; i < 185; i++) record(s, "lobby", "speech", "A sapphire", q);
  assert.doesNotMatch(context(s, p), /sister/);
});
test("a multiline room reading commits at most one validated candidate", () => {
  const s = fresh(),
    p = s.cast[0];
  const first = record(s, "lobby", "speech", "A paper cup", p);
  const second = record(s, "lobby", "speech", "A whole sea in there", p);
  assert.equal(
    readPlace(
      s,
      "lobby",
      second,
      "wall | 1 | forged\nopen | Line 2 | Paper Sea\nobject | 1 | Raft",
    ).kind,
    "open",
  );
  assert.equal(s.changes.length, 1);
  assert.equal(s.changes[0].cause, second.id);
  assert.equal(
    readPlace(s, "lobby", first, "none\nobject | 1 | Raft"),
    undefined,
  );
});
