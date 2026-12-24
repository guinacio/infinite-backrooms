// A persona proposes exactly one action; only the reducer changes the world.
export const VERSION = 1;
export const ROOMS = [
  {
    id: "atrium",
    name: "The Atrium",
    tag: "Assembly hall",
    x: 48,
    y: 44,
    w: 26,
    h: 25,
    color: "#9eaab1",
    desc: "A meeting place beneath the humming lights.",
  },
  {
    id: "archive",
    name: "The Archive",
    tag: "Knowledge",
    x: 15,
    y: 20,
    w: 27,
    h: 26,
    color: "#aab5d6",
    desc: "Shelves of fragments, recorded beliefs and disputed history.",
  },
  {
    id: "garden",
    name: "The Garden",
    tag: "Supplies",
    x: 80,
    y: 20,
    w: 27,
    h: 26,
    color: "#83ac8c",
    desc: "An improbable pocket of life in an impossible building.",
  },
  {
    id: "workshop",
    name: "The Workshop",
    tag: "Infrastructure",
    x: 15,
    y: 78,
    w: 27,
    h: 26,
    color: "#cfb58d",
    desc: "Tools and spare components for keeping the lights on.",
  },
  {
    id: "threshold",
    name: "The Threshold",
    tag: "Unexplored",
    x: 80,
    y: 78,
    w: 27,
    h: 26,
    color: "#b49ac4",
    desc: "A doorway that was not there yesterday.",
  },
];
export const PERSONAS = [
  {
    id: "atlas",
    name: "Atlas",
    role: "Cartographer",
    color: "#dfbc78",
    initials: "AT",
    traits: "curious · methodical",
    drive: "Make sense of the geometry and chart safe routes.",
    room: "threshold",
    belief: "The building has a discoverable pattern.",
  },
  {
    id: "vesper",
    name: "Vesper",
    role: "Archivist",
    color: "#aeb9e8",
    initials: "VE",
    traits: "observant · cautious",
    drive: "Preserve reliable knowledge and question rumors.",
    room: "archive",
    belief: "Memories need independent evidence.",
  },
  {
    id: "moss",
    name: "Moss",
    role: "Caretaker",
    color: "#92c9a6",
    initials: "MO",
    traits: "empathetic · practical",
    drive: "Keep the colony fed and protect the vulnerable.",
    room: "garden",
    belief: "Cooperation is the only sustainable path.",
  },
  {
    id: "bolt",
    name: "Bolt",
    role: "Engineer",
    color: "#df947d",
    initials: "BO",
    traits: "inventive · direct",
    drive: "Maintain the infrastructure and build useful things.",
    room: "workshop",
    belief: "Problems should be solved with experiments.",
  },
  {
    id: "echo",
    name: "Echo",
    role: "Philosopher",
    color: "#c4a4e1",
    initials: "EC",
    traits: "reflective · unconventional",
    drive: "Explore meaning and challenge rigid assumptions.",
    room: "atrium",
    belief: "Uncertainty can be a source of possibility.",
  },
  {
    id: "reed",
    name: "Reed",
    role: "Mediator",
    color: "#87c9d3",
    initials: "RE",
    traits: "diplomatic · vigilant",
    drive: "Mediate disagreement and help the colony coordinate.",
    room: "atrium",
    belief: "A society survives through trust.",
  },
];
export const EVENTS = [
  {
    id: "blackout",
    name: "Lights out",
    icon: "⌁",
    text: "The fluorescent lights fail. A distant backup generator starts clicking.",
    effects: { power: -25 },
  },
  {
    id: "door",
    name: "A new door",
    icon: "◫",
    text: "A previously blank wall at the Threshold now conceals a sealed door.",
    effects: { mystery: 18 },
  },
  {
    id: "scarcity",
    name: "Supply shortage",
    icon: "◈",
    text: "The Garden inventory is unexpectedly depleted.",
    effects: { supplies: -26 },
  },
  {
    id: "signal",
    name: "Unknown signal",
    icon: "◉",
    text: "A repeating transmission arrives from beyond the known rooms.",
    effects: { mystery: 12 },
  },
  {
    id: "gift",
    name: "A cache of supplies",
    icon: "✦",
    text: "A sealed container in the Atrium holds food and spare parts.",
    effects: { supplies: 24, power: 8 },
  },
];
export const ACTIONS = [
  "move",
  "talk",
  "cooperate",
  "disagree",
  "explore",
  "repair",
  "gather",
  "reflect",
];
export const MAX_HISTORY = 600,
  MAX_MEMORY = 24,
  MAX_LORE = 50;
const cap = (n, min = 0, max = 100) => Math.max(min, Math.min(max, n));
const bounded = (x, max) =>
  typeof x === "string" ? x.trim().slice(0, max) : "";
export const pair = (a, b) => [a, b].sort().join(":");
export const roomById = (id) => ROOMS.find((r) => r.id === id);
export const agentById = (s, id) => s.agents.find((a) => a.id === id);
export const dayOf = (t) => Math.floor(t / 24) + 1;
export const hourOf = (t) => String(t % 24).padStart(2, "0") + ":00";
export function random(s) {
  s.seed = (Math.imul(s.seed, 1664525) + 1013904223) >>> 0;
  return s.seed / 4294967296;
}
export function makeWorld(seed = 831702, mode = "demo") {
  const agents = PERSONAS.map((p, i) => ({
    ...p,
    mood: 72 + (i % 3) * 4,
    energy: 80,
    memories: [],
    turns: 0,
  }));
  const trust = {};
  agents.forEach((a, i) =>
    agents.slice(i + 1).forEach((b) => (trust[pair(a.id, b.id)] = 0)),
  );
  return {
    version: VERSION,
    mode,
    seed: seed >>> 0,
    tick: 0,
    agents,
    trust,
    resources: { supplies: 76, power: 82, mystery: 20 },
    history: [],
    lore: [],
    lastIncident: null,
    serial: 0,
  };
}
function log(s, e) {
  const r = { id: ++s.serial, tick: s.tick, ...e };
  s.history.push(r);
  if (s.history.length > MAX_HISTORY) s.history.shift();
  return r;
}
function remember(a, r) {
  a.memories.push({ id: r.id, tick: r.tick, text: r.text, kind: r.kind });
  if (a.memories.length > MAX_MEMORY) a.memories.shift();
}
function addLore(s, title, text, author, source) {
  s.lore.unshift({
    id: source.id,
    tick: s.tick,
    title: bounded(title, 70),
    text: bounded(text, 400),
    author,
  });
  if (s.lore.length > MAX_LORE) s.lore.pop();
}
export function inject(s, eventId, custom = "") {
  const event = EVENTS.find((e) => e.id === eventId),
    text = event?.text || bounded(custom, 280);
  if (!text) throw Error("Choose an incident or enter a description.");
  const prior = { ...s.resources };
  if (event)
    for (const [key, delta] of Object.entries(event.effects))
      s.resources[key] = cap(s.resources[key] + delta);
  const r = log(s, {
    kind: "incident",
    title: event?.name || "Observer intervention",
    text,
    actor: null,
    room: "atrium",
    witnesses: s.agents.map((a) => a.id),
    effects: Object.keys(prior)
      .filter((k) => prior[k] !== s.resources[k])
      .map((k) => ({ label: k, before: prior[k], after: s.resources[k] })),
  });
  s.lastIncident = { title: r.title, text: r.text, tick: s.tick, id: r.id };
  for (const a of s.agents) remember(a, r);
  addLore(s, r.title, r.text, "Observer", r);
  return r;
}
export function nextAgent(s) {
  return s.agents.reduce((a, b) => (a.turns <= b.turns ? a : b));
}
export function validateAction(s, actor, raw) {
  if (!raw || typeof raw !== "object" || !ACTIONS.includes(raw.type))
    throw Error("Unknown action");
  const type = raw.type,
    target =
      ["move", "talk", "cooperate", "disagree"].includes(raw.type) &&
      typeof raw.target === "string"
        ? raw.target
        : null,
    text = bounded(raw.text, 420);
  if (!text) throw Error("A persona must explain its action");
  if (type === "move" && (!roomById(target) || target === actor.room))
    throw Error("Invalid destination");
  if (["talk", "cooperate", "disagree"].includes(type)) {
    const a = agentById(s, target);
    if (!a || a.id === actor.id || a.room !== actor.room)
      throw Error("Interaction requires another resident in the room");
  }
  if (type === "repair" && actor.room !== "workshop")
    throw Error("Repair at the Workshop");
  if (type === "gather" && actor.room !== "garden")
    throw Error("Gather at the Garden");
  if (type === "explore" && actor.room !== "threshold")
    throw Error("Explore at the Threshold");
  return {
    type,
    target,
    text,
    belief: bounded(raw.belief, 180) || null,
    lore: bounded(raw.lore, 180) || null,
  };
}
export function applyAction(s, actorId, raw, source = s.mode) {
  const actor = agentById(s, actorId);
  if (!actor || nextAgent(s).id !== actorId) throw Error("Unexpected actor");
  const action = validateAction(s, actor, raw),
    other = agentById(s, action.target),
    oldRoom = actor.room,
    prior = { ...s.resources },
    beforeEnergy = actor.energy,
    beforeMood = actor.mood,
    beforeTrust = other ? s.trust[pair(actor.id, other.id)] : null;
  s.tick++;
  actor.turns++;
  actor.energy = cap(actor.energy - 5);
  let delta = 0,
    detail = "";
  switch (action.type) {
    case "move":
      actor.room = action.target;
      detail = "Moved to " + roomById(actor.room).name;
      break;
    case "talk":
      delta = 3;
      detail = "Shared a perspective";
      break;
    case "cooperate":
      delta = 8;
      actor.mood = cap(actor.mood + 6);
      other.mood = cap(other.mood + 4);
      detail = "Strengthened an alliance";
      break;
    case "disagree":
      delta = -7;
      actor.mood = cap(actor.mood - 3);
      other.mood = cap(other.mood - 4);
      detail = "Challenged a perspective";
      break;
    case "explore":
      s.resources.mystery = cap(s.resources.mystery - 7);
      detail = "Investigated the unknown";
      break;
    case "repair":
      s.resources.power = cap(s.resources.power + 12);
      detail = "Power restored";
      break;
    case "gather":
      s.resources.supplies = cap(s.resources.supplies + 12);
      detail = "Supplies replenished";
      break;
    case "reflect":
      actor.energy = cap(actor.energy + 24);
      actor.mood = cap(actor.mood + 5);
      detail = "Reflected and recovered";
      break;
  }
  if (delta) {
    const key = pair(actor.id, other.id);
    s.trust[key] = cap((s.trust[key] || 0) + delta, -100, 100);
  }
  if (s.tick % 4 === 0) {
    s.resources.supplies = cap(s.resources.supplies - 3);
    s.resources.power = cap(s.resources.power - 2);
  }
  if (s.resources.supplies < 25 || s.resources.power < 25)
    actor.mood = cap(actor.mood - 4);
  const effects = Object.keys(prior)
    .filter((k) => prior[k] !== s.resources[k])
    .map((k) => ({ label: k, before: prior[k], after: s.resources[k] }));
  if (beforeEnergy !== actor.energy)
    effects.push({
      label: actor.name + " energy",
      before: beforeEnergy,
      after: actor.energy,
    });
  if (beforeMood !== actor.mood)
    effects.push({
      label: actor.name + " mood",
      before: beforeMood,
      after: actor.mood,
    });
  if (delta && beforeTrust !== s.trust[pair(actor.id, other.id)])
    effects.push({
      label: actor.name + " / " + other.name + " trust",
      before: beforeTrust,
      after: s.trust[pair(actor.id, other.id)],
    });
  const r = log(s, {
    witnesses: [actor.id, ...(other && delta ? [other.id] : [])],
    effects,
    kind: action.type,
    actor: actor.id,
    target: action.target,
    room: actor.room,
    from: oldRoom,
    text: action.text,
    detail,
    source,
  });
  remember(actor, r);
  if (other && delta) remember(other, r);
  if (action.belief) actor.belief = action.belief;
  if (action.lore)
    addLore(
      s,
      action.type === "explore"
        ? "Field observation"
        : action.type === "reflect"
          ? "Personal reflection"
          : "Shared account",
      action.lore,
      actor.id,
      r,
    );
  return r;
}
function pick(s, list) {
  return list[Math.floor(random(s) * list.length)];
}
const notes = {
  atlas: [
    "A route is only real when someone else can repeat it.",
    "The usual passage bends in a way I cannot account for.",
    "I marked the floor. We should compare it after the next cycle.",
  ],
  vesper: [
    "I cannot corroborate that account yet. Let the record show the uncertainty.",
    "Two testimonies agree; that is more useful than one confident claim.",
    "I will file this as a hypothesis, not as a fact.",
  ],
  moss: [
    "We can afford a little curiosity, but not at the expense of food.",
    "I would like everyone to leave enough for the next resident.",
    "The Garden looks healthier when we share the work.",
  ],
  bolt: [
    "A failed test is still a test. I want to isolate the variables.",
    "The power draw tells a different story from the lights.",
    "Let us make one change at a time and measure what happens.",
  ],
  echo: [
    "Perhaps the corridor changes because our idea of it changes.",
    "An unexplained thing need not be a threat.",
    "If we only record what is useful, what will we forget?",
  ],
  reed: [
    "We can disagree about what happened without becoming enemies.",
    "Before we commit, I want to hear the other account.",
    "A small agreement is worth more than a grand promise.",
  ],
};
export function demoProposal(s, a = nextAgent(s)) {
  const others = s.agents.filter((b) => b.id !== a.id && b.room === a.room),
    recent =
      s.lastIncident && s.tick - s.lastIncident.tick < 12
        ? s.lastIncident
        : null;
  const context = recent ? "Since " + recent.title.toLowerCase() + ", " : "",
    own = pick(s, notes[a.id] || notes.reed);
  if (a.energy < 35)
    return {
      type: "reflect",
      text: context + "I need a moment to think. " + own,
      lore:
        a.turns % 3 === 0
          ? "Rest is part of keeping the colony functional."
          : null,
    };
  if (s.resources.power < 50 && ["bolt", "atlas"].includes(a.id))
    return a.room === "workshop"
      ? {
          type: "repair",
          text:
            context +
            "I am checking the generator and restoring the damaged circuit.",
        }
      : {
          type: "move",
          target: "workshop",
          text: context + "The Workshop needs attention. I am heading there.",
        };
  if (s.resources.supplies < 55 && ["moss", "reed"].includes(a.id))
    return a.room === "garden"
      ? {
          type: "gather",
          text:
            context +
            "I sorted the remaining stores and replenished our shared supplies.",
        }
      : {
          type: "move",
          target: "garden",
          text: context + "I should check the Garden inventory.",
        };
  if (a.id === "atlas" && s.resources.mystery > 25 && random(s) < 0.7)
    return a.room === "threshold"
      ? {
          type: "explore",
          text:
            context +
            "I measured the distance to the new boundary and left a marker.",
          lore: "Atlas recorded a marker at the Threshold; its position needs a second observation.",
          belief: "The geometry is testable, even when it surprises us.",
        }
      : {
          type: "move",
          target: "threshold",
          text: "I want to compare the current Threshold against my last map.",
        };
  const roll = random(s);
  if (others.length && roll < 0.72) {
    const b = pick(s, others),
      trust = s.trust[pair(a.id, b.id)] || 0,
      disagreement =
        (a.id === "vesper" && b.id === "echo") || (roll < 0.14 && trust < 18);
    const type = disagreement ? "disagree" : roll > 0.32 ? "cooperate" : "talk";
    const lead =
      type === "disagree"
        ? "@" + b.name + ", I see it differently. "
        : type === "cooperate"
          ? "@" + b.name + ", let's work on this together. "
          : "@" + b.name + ", consider this: ";
    return {
      type,
      target: b.id,
      text: lead + context + own,
      belief:
        type === "cooperate" && trust >= 8
          ? "Trust grows through repeated, practical cooperation."
          : null,
      lore:
        type === "disagree" && a.turns % 2 === 0
          ? "The colony has competing interpretations; neither is yet established."
          : null,
    };
  }
  if (roll > 0.77 && a.room === "threshold")
    return {
      type: "explore",
      text: "I surveyed the corridor without crossing the unknown boundary.",
      lore: "A survey of the boundary found no verified exit.",
    };
  if (roll > 0.78) return { type: "reflect", text: own };
  const occupied = ROOMS.filter(
      (r) => r.id !== a.room && s.agents.some((b) => b.room === r.id),
    ),
    dest = pick(
      s,
      occupied.length ? occupied : ROOMS.filter((r) => r.id !== a.room),
    );
  return {
    type: "move",
    target: dest.id,
    text:
      context +
      "I am heading to " +
      dest.name +
      " to " +
      (a.id === "vesper"
        ? "compare accounts."
        : a.id === "moss"
          ? "see if anyone needs help."
          : "see what has changed."),
  };
}
export function demoStep(s) {
  const actor = nextAgent(s);
  return applyAction(s, actor.id, demoProposal(s, actor), "demo");
}
export function demoWorld() {
  const s = makeWorld();
  for (let i = 0; i < 13; i++) demoStep(s);
  inject(s, "door");
  for (let i = 0; i < 19; i++) demoStep(s);
  return s;
}
export function worldSummary(s) {
  const e = Object.values(s.trust);
  return {
    strong: e.filter((v) => v >= 12).length,
    rifts: e.filter((v) => v <= -12).length,
    cohesion: Math.round(
      cap(50 + e.reduce((n, v) => n + v, 0) / Math.max(1, e.length) / 2),
    ),
    events: s.history.filter((r) => r.kind === "incident").length,
  };
}
export function validateWorld(s) {
  const fail = () => {
    throw Error("Invalid or incompatible world file");
  };
  if (
    !s ||
    s.version !== VERSION ||
    !["demo", "ollama", "server"].includes(s.mode) ||
    !Number.isSafeInteger(s.tick) ||
    s.tick < 0 ||
    !Number.isSafeInteger(s.serial) ||
    s.serial < s.tick ||
    !Number.isSafeInteger(s.seed) ||
    s.seed < 0 ||
    s.seed > 4294967295 ||
    !Array.isArray(s.agents) ||
    s.agents.length !== PERSONAS.length ||
    !Array.isArray(s.history) ||
    s.history.length > MAX_HISTORY ||
    !Array.isArray(s.lore) ||
    s.lore.length > MAX_LORE
  )
    fail();
  const stat = (v) => Number.isFinite(v) && v >= 0 && v <= 100;
  if (
    !s.resources ||
    !["power", "supplies", "mystery"].every((k) => stat(s.resources[k])) ||
    !s.trust ||
    typeof s.trust !== "object" ||
    Object.keys(s.trust).length !== 15 ||
    Object.keys(s.resources).length !== 3
  )
    fail();
  for (let i = 0; i < PERSONAS.length; i++) {
    const p = PERSONAS[i],
      a = s.agents[i];
    if (
      !a ||
      a.id !== p.id ||
      a.name !== p.name ||
      a.color !== p.color ||
      !roomById(a.room) ||
      !stat(a.mood) ||
      !stat(a.energy) ||
      !Number.isSafeInteger(a.turns) ||
      a.turns < 0 ||
      !Array.isArray(a.memories) ||
      a.memories.length > MAX_MEMORY ||
      typeof a.belief !== "string" ||
      a.belief.length > 180 ||
      a.role !== p.role ||
      a.traits !== p.traits ||
      a.drive !== p.drive ||
      a.initials !== p.initials
    )
      fail();
    for (const m of a.memories)
      if (!m || typeof m.text !== "string" || !Number.isSafeInteger(m.tick))
        fail();
  }
  for (const a of s.agents)
    for (const b of s.agents)
      if (a.id !== b.id) {
        const v = s.trust[pair(a.id, b.id)];
        if (!Number.isFinite(v) || v < -100 || v > 100) fail();
      }
  for (let i = 0; i < s.history.length; i++) {
    const e = s.history[i];
    if (
      !e ||
      !Number.isSafeInteger(e.id) ||
      !Number.isSafeInteger(e.tick) ||
      typeof e.text !== "string" ||
      !["incident", ...ACTIONS].includes(e.kind) ||
      !roomById(e.room) ||
      (e.actor && !agentById(s, e.actor)) ||
      e.id > s.serial ||
      e.tick > s.tick ||
      e.text.length > 420 ||
      (i > 0 && e.id <= s.history[i - 1].id) ||
      (e.witnesses !== undefined &&
        (!Array.isArray(e.witnesses) ||
          e.witnesses.length > 6 ||
          !e.witnesses.every((id) => agentById(s, id)))) ||
      (e.effects !== undefined &&
        (!Array.isArray(e.effects) ||
          e.effects.length > 8 ||
          !e.effects.every(
            (f) =>
              f &&
              typeof f.label === "string" &&
              Number.isFinite(f.before) &&
              Number.isFinite(f.after),
          )))
    )
      fail();
  }
  for (const l of s.lore)
    if (
      !l ||
      !Number.isSafeInteger(l.id) ||
      typeof l.title !== "string" ||
      typeof l.text !== "string" ||
      typeof l.author !== "string" ||
      !Number.isSafeInteger(l.tick)
    )
      fail();
  if (s.agents.reduce((n, a) => n + a.turns, 0) !== s.tick) fail();
  if (
    s.lastIncident !== null &&
    (!s.lastIncident ||
      !Number.isSafeInteger(s.lastIncident.id) ||
      typeof s.lastIncident.title !== "string" ||
      typeof s.lastIncident.text !== "string" ||
      !Number.isSafeInteger(s.lastIncident.tick) ||
      s.lastIncident.tick > s.tick)
  )
    fail();
  return s;
}
