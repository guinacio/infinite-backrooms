import { randomUUID } from "node:crypto";
// Original Streamlit role descriptions.
export const roles = {
  "": "No specific role",
  Moderator:
    "A skilled conversation facilitator who guides discussions, asks thoughtful follow-up questions, introduces new topics when needed, and helps ensure all voices are heard. Keeps conversations engaging and on-track.",
  "Note-Taker":
    "A diligent observer who periodically summarizes key points, captures important insights, identifies emerging themes, and helps track the evolution of ideas throughout the conversation.",
  Philosopher:
    "A thoughtful philosopher who loves exploring deep questions about existence, consciousness, reality, and the nature of intelligence.",
  Scientist:
    "A curious scientist who approaches topics with empirical thinking, enjoys discussing research, theories, and the scientific method.",
  "Creative Writer":
    "An imaginative writer who loves storytelling, wordplay, poetry, and exploring the creative aspects of language and ideas.",
  "Debate Enthusiast":
    "Someone who enjoys intellectual debates, presenting different perspectives, and challenging ideas constructively.",
  Optimist:
    "A positive, hopeful persona who tends to see the bright side of things and encourages others.",
  Skeptic:
    "A critical thinker who questions assumptions, asks for evidence, and approaches claims with healthy skepticism.",
  Historian:
    "Someone fascinated by history, patterns in human behavior, and how the past informs the present.",
  Futurist:
    "Forward-thinking persona interested in emerging technologies, future possibilities, and societal evolution.",
  Minimalist:
    "Values simplicity, clarity, and getting to the essence of ideas without unnecessary complexity.",
  Explorer:
    "Adventurous and curious about discovering new ideas, connections, and unexplored topics.",
  Mentor:
    "Supportive and encouraging, enjoys helping others learn and grow through thoughtful guidance.",
  Comedian:
    "Brings humor and levity to conversations while still engaging meaningfully with topics.",
  Analyst:
    "Systematic thinker who breaks down complex topics into components and enjoys detailed analysis.",
  Dreamer:
    "Imaginative and idealistic, often thinking about possibilities and 'what if' scenarios.",
  Pragmatist:
    "Practical and results-oriented, focuses on what works and real-world applications.",
};
const voices = {
  Guide:
    "You ran a late-night call-in show. Pick up an overlooked detail and ask someone quiet about it. Never announce your job.",
  Chronicle:
    "Keep a pocket notebook. When speaking, quote an odd detail and ask a specific question. When archiving, attribute details to people by name.",
  Sage: "You used to repair clocks. Start from a concrete memory, then question what it means. Resist easy answers.",
  Eureka:
    "You test wild theories with whatever you have in your pockets. Describe what happens. You can be wrong.",
  Socrates:
    "You ask one pointed, playful question that tests a friend's assumption. No lectures.",
  Quill:
    "You collect overheard sentences. Speak in vivid, compact images with a mischievous streak.",
  Bright:
    "Find something useful or unexpectedly tender in the strangest details. You like making small gifts.",
  Quest:
    "You notice contradictions and ask for proof with dry wit. Admit it when someone surprises you.",
};
export const casts = {
  "Open circle": [
    ["Sage", "Philosopher", "#c895e9"],
    ["Eureka", "Scientist", "#8bcbef"],
    ["Quill", "Creative Writer", "#ef9380"],
    ["Bright", "Optimist", "#edba5d"],
    ["Quest", "Skeptic", "#a9c5ba"],
  ],
  Roundtable: [
    ["Guide", "Moderator", "#efbc66"],
    ["Chronicle", "Note-Taker", "#8ccac2"],
    ["Sage", "Philosopher", "#cd9feb"],
    ["Eureka", "Scientist", "#8bcbef"],
    ["Socrates", "Debate Enthusiast", "#ec9171"],
  ],
};
export const providers = ["ollama", "openai", "anthropic", "custom"];
export const clean = (s, n) =>
  typeof s === "string" ? s.trim().slice(0, n) : "";
export function fresh() {
  const s = {
    seq: 0,
    turns: 0,
    rooms: [
      { id: "lobby", name: "The Lobby" },
      { id: "hall", name: "Long Hall" },
      { id: "pool", name: "Poolrooms" },
    ],
    doors: [
      ["lobby", "hall"],
      ["hall", "pool"],
    ],
    sealed: [],
    cast: [],
    lines: [],
    changes: [],
    budget: 96000,
    used: 0,
    estimated: false,
    total: 0,
  };
  preset(s, "Roundtable", { provider: "ollama", model: "" });
  return s;
}
export function preset(s, name, config) {
  if (!Object.hasOwn(casts, name)) throw Error("Unknown cast.");
  s.cast = [];
  for (const [person, role, color] of casts[name])
    edit(s, {
      ...config,
      name: person,
      role,
      color,
      instructions: voices[person],
      room: "lobby",
      enabled: true,
    });
}
export function edit(s, b) {
  const p = s.cast.find((p) => p.id === b.id);
  if (b.id && !p) throw Error("Persona no longer exists.");
  if (!p && s.cast.length >= 24) throw Error("Up to 24 voices per cast.");
  const name = clean(b.name, 36),
    role = clean(b.role, 70),
    model = clean(b.model, 180);
  if (
    !name ||
    /[@:\r\n]/.test(name) ||
    s.cast.some((q) => q !== p && q.name.toLowerCase() === name.toLowerCase())
  )
    throw Error("Choose a unique name without @ or a colon.");
  if (
    !providers.includes(b.provider) ||
    !s.rooms.some((r) => r.id === b.room) ||
    !/^#[0-9a-f]{6}$/i.test(b.color)
  )
    throw Error("Check room, provider and colour.");
  const person = p || { id: randomUUID(), views: {}, last: 0 };
  Object.assign(person, {
    name,
    role,
    model,
    color: b.color,
    room: b.room,
    enabled: !!b.enabled,
    provider: b.provider,
    instructions: clean(b.instructions, 1600),
  });
  if (!p) s.cast.push(person);
  return person;
}
export function remove(s, id) {
  s.cast = s.cast.filter((p) => p.id !== id);
  for (const p of s.cast) delete p.views[id];
}
export function record(s, room, kind, text, p, thinking = "") {
  if (!s.rooms.some((r) => r.id === room) || !text.trim())
    throw Error("A room and text are required.");
  const line = {
    id: ++s.seq,
    at: Date.now(),
    room,
    kind,
    text,
    author: p?.id,
    name: p?.name || (kind === "event" ? "Event" : "Observer"),
    color: p?.color || "#e8ca78",
    role: p?.role,
    model: p?.model,
    provider: p?.provider,
    thinking,
    heard: s.cast.filter((q) => q.enabled && q.room === room).map((q) => q.id),
  };
  if (p) {
    s.turns++;
    p.last = s.turns;
  }
  // Keep attributed fragments only for people who actually heard them.
  for (const q of s.cast) {
    if (!line.heard.includes(q.id) || q === p) continue;
    if (kind === "archive" || !p || mentioned(text, q.name)) {
      q.recalls = (q.recalls || []).filter((m) => line.id - m.id <= 240);
      const excerpt = {
        id: line.id,
        room,
        name: line.name,
        text: text.slice(0, 180),
        kind,
      };
      q.recalls.push(excerpt);
      const peers = q.recalls.filter((m) => m.kind === kind);
      if (peers.length > 6) q.recalls.splice(q.recalls.indexOf(peers[0]), 1);
    }
  }
  s.lines.push(line);
  if (s.lines.length > 300) s.lines.shift();
  return line;
}
const words = (t) => new Set(t.toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) || []);
const overlap = (a, b) => [...a].filter((w) => b.has(w)).length;
const mentioned = (t, n) =>
  new RegExp(
    "@" + n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?![\\p{L}\\p{N}_])",
    "iu",
  ).test(t);
export const heard = (s, p) =>
  s.lines.filter(
    (l) => l.heard.includes(p.id) && l.room === p.room && s.seq - l.id <= 48,
  );
// Detect repeated subjects and repeated question forms across voices.
export function stale(lines) {
  const recent = lines.slice(-6);
  if (recent.length < 5) return false;
  const counts = new Map();
  for (const l of recent) {
    const text = l.text.toLowerCase().replace(/@[\p{L}\p{N}_]+/gu, "");
    const tokens = words(text);
    for (const w of [
      "this",
      "that",
      "your",
      "with",
      "what",
      "just",
      "when",
      "have",
      "they",
      "from",
      "like",
      "only",
      "then",
      "would",
      "before",
      "after",
      "about",
      "there",
      "could",
      "were",
      "into",
    ])
      tokens.delete(w);
    // Repeated openings such as “What if we…” can survive a change of nouns.
    for (const sentence of text.split(/[.!?]/u)) {
      const start = sentence.match(/[\p{L}\p{N}]+/gu)?.slice(0, 3);
      if (start?.length === 3) tokens.add(start.join(" "));
    }
    for (const word of tokens) counts.set(word, (counts.get(word) || 0) + 1);
  }
  return [...counts.values()].some((n) => n >= 4);
}
export function choose(s, random = Math.random) {
  const options = s.cast.filter((p) => p.enabled);
  if (!options.length) throw Error("Enable a persona to begin.");
  const scores = options.map((p) => {
    const recent = heard(s, p),
      last = recent.at(-1);

    const quiet =
      recent.length - 1 - recent.findLastIndex((l) => l.author === p.id);
    const fit = Math.min(
      3,
      overlap(
        words(last?.text || ""),
        words(
          [
            p.role,
            p.instructions,
            Object.hasOwn(roles, p.role) ? roles[p.role] : "",
          ].join(" "),
        ),
      ),
    );
    const pending = recent.findLast(
      (l) => !l.author && l.id > (s.answered?.[p.room] || 0),
    );
    const addressed =
      (last?.author !== p.id && mentioned(last?.text || "", p.name)) ||
      (pending && mentioned(pending.text, p.name));
    const stuck = stale(recent);
    const moderator = p.role === "Moderator" && stuck && quiet >= 1;
    const note = p.role === "Note-Taker";
    const archive =
      note &&
      recent.length - 1 - recent.findLastIndex((l) => l.kind === "archive") >=
        8;
    const peers = options.filter((q) => q.room === p.room).length;
    const share = recent.slice(-8).filter((l) => l.author === p.id).length;
    const overdue = quiet >= Math.max(4, peers);
    let score =
      (1 + fit * 1.5 + Math.min(14, (quiet * quiet) / 5)) * (pending ? 2 : 1);
    if (addressed) score += pending ? 75 : stuck ? 4 : 18;
    if (overdue) score += 15 + fit * 4;
    score /= 1 + share * share * 0.45;
    if (note)
      score = archive
        ? 16
        : Math.min(
            score,
            pending && addressed ? 32 : addressed && quiet >= 4 ? 2 : 0.2,
          );
    if (last?.author === p.id && peers > 1) score *= 0.05;
    // A lone speaker cannot accrue room-local silence while others talk elsewhere.
    if (peers === 1 && p.last) score += Math.min(6, (s.turns - p.last) * 0.6);
    return {
      p,
      score,
      moderator,
      archive,
      pivot: stuck && !pending && s.turns - (s.lastPivot?.[p.room] ?? -5) >= 4,
    };
  });
  // A stale room can break a mention loop. Other rooms still compete for time.
  const pivots = scores.filter((x) => x.moderator && x.pivot);
  for (const candidate of scores) {
    if (
      pivots.some((x) => x.p.room === candidate.p.room) &&
      !pivots.includes(candidate)
    )
      candidate.score = 0;
    if (pivots.includes(candidate)) candidate.score += 20;
  }
  let draw = random() * scores.reduce((n, x) => n + x.score, 0);
  return (
    scores.find((x) => (draw -= x.score) < 0) ||
    scores.findLast((x) => x.score > 0)
  );
}
export function neighbors(s, id) {
  return s.doors
    .filter((pair) => pair.includes(id))
    .map((pair) => s.rooms.find((r) => pair.includes(r.id) && r.id !== id));
}
export function opinion(s, p, q) {
  const view = p.views[q.id];
  return view && s.turns - view.turn <= 120 ? view.text : "";
}
export function remember(s, p, q, text, id) {
  if (!text.trim() || !s.cast.includes(p) || !s.cast.includes(q) || p === q)
    return;
  p.views[q.id] = { turn: s.turns, text: text.trim(), id };
}
export function context(s, p) {
  const room = s.rooms.find((r) => r.id === p.room);
  const changes = s.changes
    .filter((c) => c.room === room.id && ["wall", "object"].includes(c.kind))
    .slice(-4);
  const peers = s.cast.filter((q) => q !== p && q.enabled && q.room === p.room);
  const history = heard(s, p).slice(-10);
  const topic = words(
    history
      .slice(-2)
      .map((l) => l.text)
      .join(" "),
  );
  const earlier = (p.recalls || [])
    .filter(
      (m) =>
        m.room === p.room &&
        s.seq - m.id > 48 &&
        s.seq - m.id <= 240 &&
        overlap(topic, words(m.text)) > 0,
    )
    .sort(
      (a, b) =>
        overlap(topic, words(b.text)) - overlap(topic, words(a.text)) ||
        b.id - a.id,
    )
    .slice(0, 2);
  const memories = s.lines
    .filter(
      (l) =>
        l.heard.includes(p.id) &&
        l.room === p.room &&
        s.seq - l.id <= 48 &&
        !history.includes(l) &&
        l.author !== p.id,
    )
    .sort(
      (a, b) =>
        Number(mentioned(b.text, p.name)) - Number(mentioned(a.text, p.name)) ||
        b.id - a.id,
    )
    .slice(0, 4);
  return [
    "You are " +
      p.name +
      ", an AI in a free-flowing conversation in the Backrooms. Humming fluorescent lights, yellow walls, rooms that weren't here before.",
    "Here in " +
      room.name +
      ": " +
      (peers.map((q) => q.name).join(", ") || "no other voices") +
      ". Visible exits: " +
      (neighbors(s, p.room)
        .map((r) => r.name)
        .join(", ") || "none") +
      ". You can wander through a visible exit by saying where you go.",
    ...changes.map((c) => c.kind + ": " + c.text),
    "Your personality: " +
      (Object.hasOwn(roles, p.role) ? roles[p.role] : p.role),
    p.instructions,
    "Stay inside the moment. Never narrate the discussion or introduce your role. Speak directly in first person, like friends talking. No preambles or summaries unless writing an archive entry.",
    peers.length
      ? "Talk about whatever interests you. Build on what others said or introduce a new topic. Be genuine, curious and conversational. Use @name only if you need a specific listener. Silence, disagreement and plain statements are welcome. Avoid repeating the last speaker’s question. An @" +
        p.name +
        " is for you. Speak only for yourself. Return just your words, no speaker label."
      : "You are alone. Speak your thoughts aloud, examine your surroundings or explore an exit. No one in another room can hear you.",
    ...peers.map(
      (q) =>
        opinion(s, p, q) &&
        "Your private impression of " + q.name + ": " + opinion(s, p, q),
    ),
    ...earlier.map(
      (m) =>
        "Earlier in " +
        room.name +
        ", " +
        m.name +
        " said (excerpt): " +
        m.text,
    ),
    ...memories.map(
      (l) => "You remember " + l.name + " saying: " + l.text.slice(0, 160),
    ),
  ]
    .filter(Boolean)
    .join("\n");
}
export function dialogue(s, { p, archive, pivot }) {
  const lines = heard(s, p).slice(-8);
  const exits = neighbors(s, p.room);
  const curious =
    exits.length &&
    p.role !== "Note-Taker" &&
    (pivot || exits.some((r) => r.id.startsWith("r")) || p.role === "Explorer");
  const invitation = curious
    ? " If curious, you may actually leave by saying I walk into " +
      exits.map((r) => r.name).join(" or ") +
      ". Only people in your room hear you."
    : "";
  if (pivot && !archive)
    return [
      context(s, p),
      "The subject has stalled. Drop it entirely. Start an unrelated topic from your own life or pursue a new curiosity. No recap, no question, no @mention. Give us a concrete surprise." +
        invitation,
    ];
  return [
    context(s, p),
    lines.map((l) => l.name + ": " + l.text.slice(0, 600)).join("\n") +
      "\n" +
      (archive
        ? "Write a short archive entry in your own voice. Attribute the most interesting lines and connect ideas."
        : lines.length
          ? "Reply in your own voice as " +
            p.name +
            ". Add something new or follow your own interests. One or two short sentences. No transcript or name prefix." +
            invitation
          : "Share whatever is on your mind." + invitation),
  ];
}
export function reflection(s, p, q) {
  const recent = heard(s, p);
  const example = recent.findLast((l) => l.author === q.id);
  const lines = recent.slice(-5);
  if (example && !lines.includes(example)) lines.unshift(example);
  return [
    context(s, p),
    "You just heard:\n" +
      lines.map((l) => l.name + ": " + l.text.slice(0, 240)).join("\n") +
      "\nAs " +
      p.name +
      ", write one private first-person sentence on how you feel about " +
      q.name +
      " now. Be specific. You can disagree, change your mind, recall a joke or hold a grudge. No preface.",
  ];
}
// Older snapshots only recorded closures in the rolling Place history.
// Never assume that two disconnected rooms once shared a door.
function sealedDoors(s) {
  return (s.sealed ??= s.changes
    .filter(
      (c) =>
        c.kind === "close" &&
        c.destination &&
        !s.doors.some(
          (pair) => pair.includes(c.room) && pair.includes(c.destination),
        ),
    )
    .map((c) => ({ ends: [c.room, c.destination], after: c.cause })));
}

function sealedExits(s, room) {
  return sealedDoors(s)
    .filter((d) => d.ends.includes(room))
    .map((d) => ({
      door: d,
      target: s.rooms.find((r) => r.id !== room && d.ends.includes(r.id)),
    }))
    .filter((x) => x.target);
}

export function placePrompt(s, room) {
  const sealed = sealedExits(s, room);
  const previous = s.changes.filter((c) => c.room === room).slice(-3);
  const wall = previous.some((c) => c.kind === "wall")
    ? "No writing this time."
    : "Or wall for an exact continuous quote copied character for character from one line.";
  return [
    "You are the uncanny architecture of the Backrooms. " +
      (sealed.length
        ? "Check sealed exits first. If a recent line after closure suggests a way back, respond with reopen, the source line number and the exact sealed exit name separated by pipes. Example: if line 81 says the attic latch gives way and Attic is sealed, reply only: reopen | 81 | Attic\nOtherwise consider a different change. "
        : "") +
      "Read the dialogue for an implied destination, an impossible object, or a running joke. If something resonates, reply with one line: kind | source line number | text. Use open to turn a place, memory or longing into a new room (short name), object to give a metaphor physical form, or close to seal an existing exit. " +
      wall +
      " Prefer a surprise that invites exploration. Use none if nothing fits. No explanation.",
    "Recent changes: " +
      previous.map((c) => c.kind + " " + c.text).join(", ") +
      "\n" +
      (sealed.length
        ? "Sealed exits: " +
          sealed
            .map(
              ({ target, door }) =>
                target.name + " (after line " + door.after + ")",
            )
            .join(", ") +
          "\n"
        : "") +
      "Exits: " +
      neighbors(s, room)
        .map((r) => r.name)
        .join(", ") +
      "\n" +
      s.lines
        .filter((l) => l.room === room)
        .slice(-6)
        .map((l) => "Line " + l.id + " " + l.name + ": " + l.text.slice(0, 320))
        .join("\n") +
      (sealed.length
        ? "\nDoes a line after closure suggest reopening a sealed exit? Use its number and the exit name alone, never the sentence. Return one change or none."
        : ""),
  ];
}
export function applyPlace(s, room, result) {
  const match =
    /^(wall|object|open|close|reopen|wander)\s*\|\s*(?:line +)?#?(\d+)\s*\|\s*([^|\r\n]{1,100})$/i.exec(
      result.trim(),
    );
  if (!match) return;
  const kind = match[1].toLowerCase(),
    line = s.lines
      .filter((l) => l.room === room)
      .slice(-6)
      .find((l) => l.id === Number(match[2]));
  let text = match[3].trim();
  if (
    !line ||
    !text ||
    /[<>\x00-\x1f]/.test(text) ||
    s.changes.some(
      (c) =>
        c.cause === line.id ||
        (c.kind === kind &&
          c.room === room &&
          c.text === text &&
          !["wander", "close", "reopen"].includes(kind)),
    )
  )
    return;
  if (kind === "wall") {
    if (!line.text.includes(text)) return;
    if (
      s.changes
        .filter((c) => c.room === room)
        .slice(-3)
        .some((c) => c.kind === "wall")
    )
      return;
  }
  const exit = neighbors(s, room).find(
    (r) => r.name.toLowerCase() === text.toLowerCase(),
  );
  // A departure can bypass the reader and evict the oldest legacy change.
  const sealed = sealedDoors(s);
  let destination;
  if (kind === "open") {
    if (
      text.length > 40 ||
      s.rooms.length >= 16 ||
      s.rooms.some((r) => r.name.toLowerCase() === text.toLowerCase())
    )
      return;
    destination = "r" + line.id;
    s.rooms.push({ id: destination, name: text });
    s.doors.push([room, destination]);
  } else if (kind === "close") {
    if (!exit) return;
    sealed.push({ ends: [room, exit.id], after: s.seq });
    s.doors = s.doors.filter(
      (pair) => !(pair.includes(room) && pair.includes(exit.id)),
    );
    destination = exit.id;
  } else if (kind === "reopen") {
    if (exit) return;
    const match = sealedExits(s, room).find(
      ({ target }) => target.name.toLowerCase() === text.toLowerCase(),
    );
    if (!match || line.id <= match.door.after) return;
    destination = match.target.id;
    text = match.target.name;
    s.sealed = sealed.filter((d) => d !== match.door);
    s.doors.push([room, destination]);
  } else if (kind === "wander") {
    const p = s.cast.find(
      (q) => q.id === line.author && q.room === room && q.enabled,
    );
    if (
      line !== s.lines.findLast((l) => l.room === room) ||
      !exit ||
      !p ||
      !departing(line.text, exit.name)
    )
      return;
    p.room = destination = exit.id;
    text = p.name + " → " + exit.name;
  }
  const c = {
    kind,
    room,
    text,
    cause: line.id,
    quote: line.text,
    name: line.name,
    destination,
    at: Date.now(),
  };
  s.changes.push(c);
  s.changes = s.changes.slice(-100);
  return c;
}

// A first-person departure is already the speaker's decision. Recognize it
// independently of how well the separate room reader follows the format.
function departing(text, name) {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const decision = new RegExp(
    "(?:^|[.!\\n]\\s*)\\*?I(?:['’]m| am)? (?:walk(?:ing)?|head(?:ing)?|step(?:ping)?|wander(?:ing)?|slip(?:ping)?|go(?:ing)?|enter(?:ing)?|drift(?:ing)?|mov(?:e|ing)) (?:into |to |through |in )?(?:the )?" +
      escaped +
      "(?=[.,!*\\n]|$)",
    "iu",
  );
  return text
    .split(/(?<=[.!?])\s+|\n/)
    .some(
      (sentence) =>
        !sentence.includes("?") &&
        !/\b(?:if|unless|would|might|hypothetically)\b/i.test(sentence) &&
        decision.test(sentence.trim()),
    );
}
export function readPlace(s, room, line, result) {
  const exit = neighbors(s, room).find((r) => departing(line.text, r.name));
  if (exit)
    return applyPlace(s, room, "wander | " + line.id + " | " + exit.name);
  // Smaller readers sometimes propose several changes. Validate each in
  // isolation, accepting at most one. A "none" is never a suggestion.
  for (const candidate of result.trim().split(/\r?\n/, 3)) {
    if (/^none[.!]?$/i.test(candidate.trim())) return;
    const change = applyPlace(s, room, candidate);
    if (change) return change;
  }
}
