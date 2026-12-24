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
    cast: [],
    lines: [],
    changes: [],
    budget: 12000,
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
export function stale(lines) {
  if (lines.length < 5) return false;
  const sets = lines.slice(-5).map((l) => words(l.text));
  return (
    sets.filter((a) => overlap(a, sets.at(-1)) >= Math.max(1, a.size * 0.28))
      .length >= 3
  );
}
export function choose(s, random = Math.random) {
  const options = s.cast.filter((p) => p.enabled);
  if (!options.length) throw Error("Enable a persona to begin.");
  const scores = options.map((p) => {
    const recent = heard(s, p),
      last = recent.at(-1),
      topic = words(last?.text || "");
    const fit = overlap(
      topic,
      words(
        [
          p.role,
          p.instructions,
          Object.hasOwn(roles, p.role) ? roles[p.role] : "",
        ].join(" "),
      ),
    );
    const moderator =
      p.role === "Moderator" && stale(recent) && s.turns - p.last > 2;
    const archive =
      p.role === "Note-Taker" &&
      recent.filter(
        (l) => l.id > (recent.findLast((l) => l.kind === "archive")?.id || 0),
      ).length >= 8;
    const pending = recent.findLast(
      (l) => !l.author && l.id > (s.answered?.[p.room] || 0),
    );
    const addressed =
      (last?.author !== p.id && mentioned(last?.text || "", p.name)) ||
      (pending && mentioned(pending.text, p.name));
    let score =
      (p.role === "Note-Taker" ? 0.08 : 1) +
      Math.min(3, (s.turns - p.last) / 7) +
      fit * 3;
    if (last?.author === p.id) score *= 0.06;
    if (pending) score *= 3;
    if (addressed) score += 70;
    if (moderator) score += 55;
    if (archive) score += 45;
    return { p, score, moderator, archive: archive && !addressed };
  });
  let draw = random() * scores.reduce((n, x) => n + x.score, 0);
  return scores.find((x) => (draw -= x.score) < 0) || scores.at(-1);
}
export function neighbors(s, id) {
  return s.doors
    .filter((pair) => pair.includes(id))
    .map((pair) => s.rooms.find((r) => pair.includes(r.id) && r.id !== id));
}
export function opinion(s, p, q) {
  const view = p.views[q.id];
  return view && s.turns - view.turn <= 55 ? view.text : "";
}
export function remember(s, p, q, text, id) {
  if (!text.trim() || !s.cast.includes(p) || !s.cast.includes(q) || p === q)
    return;
  p.views[q.id] = { turn: s.turns, text: clean(text, 360), id };
}
export function context(s, p) {
  const room = s.rooms.find((r) => r.id === p.room);
  const changes = s.changes
    .filter((c) => c.room === room.id && ["wall", "object"].includes(c.kind))
    .slice(-4);
  const peers = s.cast.filter((q) => q !== p && q.enabled && q.room === p.room);
  const history = heard(s, p).slice(-10);
  const memories = s.lines
    .filter(
      (l) =>
        l.heard.includes(p.id) &&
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
    "Talk about whatever interests you. Build on what others said or introduce a new topic. Be genuine, curious and conversational. Address someone with @name. An @" +
      p.name +
      " is for you. Speak only for yourself. Return just your words, no speaker label.",
    ...peers.map(
      (q) =>
        opinion(s, p, q) &&
        "Your private impression of " + q.name + ": " + opinion(s, p, q),
    ),
    ...memories.map(
      (l) => "You remember " + l.name + " saying: " + l.text.slice(0, 160),
    ),
  ]
    .filter(Boolean)
    .join("\n");
}
export function dialogue(s, { p, archive, moderator }) {
  const lines = heard(s, p).slice(-10);
  return [
    context(s, p),
    lines.map((l) => l.name + ": " + l.text.slice(0, 600)).join("\n") +
      "\n" +
      (archive
        ? "Write a short archive entry in your own voice. Attribute the most interesting lines and connect ideas."
        : moderator
          ? "Things are repeating. Change the subject and invite a quiet voice in."
          : lines.length
            ? "Reply in your own voice as " +
              p.name +
              ". React to one specific detail, surprise us or ask someone else with @name. One or two short sentences. Do not copy the transcript. Write only what you say next, without any speaker labels."
            : "Introduce yourself and share whatever is on your mind."),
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
export function placePrompt(s, room) {
  return [
    "You are the uncanny architecture of the Backrooms. Read this room's recent lines. Respond to a concrete image, joke or phrase in one specific line by changing the place. Return one line only: kind | source line number | text. Kinds: object (a tangible thing from their words), wall (an exact phrase they just said), open (a new room), close (existing exit), wander (only when the speaker goes through an exit). Example for line 42 about a broken violin: object | 42 | A violin missing its strings. Copy a real line number and a specific detail from the excerpt. If nothing resonates return none.",
    "Exits: " +
      neighbors(s, room)
        .map((r) => r.name)
        .join(", ") +
      "\n" +
      s.lines
        .filter((l) => l.room === room)
        .slice(-6)
        .map((l) => "Line " + l.id + " " + l.name + ": " + l.text.slice(0, 320))
        .join("\n"),
  ];
}
export function applyPlace(s, room, result) {
  const match =
    /^(wall|object|open|close|wander)\s*\|\s*#?(\d+)\s*\|\s*([^|\r\n]{1,100})$/i.exec(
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
          kind !== "wander"),
    )
  )
    return;
  const exit = neighbors(s, room).find(
    (r) => r.name.toLowerCase() === text.toLowerCase(),
  );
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
    s.doors = s.doors.filter(
      (pair) => !(pair.includes(room) && pair.includes(exit.id)),
    );
    destination = exit.id;
  } else if (kind === "wander") {
    const p = s.cast.find(
      (q) => q.id === line.author && q.room === room && q.enabled,
    );
    if (!exit || !p || !departing(line.text, exit.name)) return;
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
  const phrases = text.split(/[.!?\n]/);
  return phrases.some(
    (sentence) =>
      /\bI(?:'m| am)? (?:walk|head|step|wander|slip|go|enter|leave|drift|follow|move)\w*\b/i.test(
        sentence,
      ) &&
      sentence.toLowerCase().includes(name.toLowerCase()) &&
      !/\b(if|unless|might|would|never|not)\b/i.test(sentence),
  );
}
export function readPlace(s, room, line, result) {
  const exit = neighbors(s, room).find((r) => departing(line.text, r.name));
  if (exit)
    return applyPlace(s, room, "wander | " + line.id + " | " + exit.name);
  const change = applyPlace(s, room, result);
  if (change || /^none[.!]?$/i.test(result.trim())) return change;
  // If a small model misses the format, only echo a verbatim, repeated
  // phrase heard from two different speakers. No invented model output.
  const prior = s.lines
    .filter(
      (l) =>
        l.room === room &&
        l.author &&
        l.author !== line.author &&
        l.id < line.id,
    )
    .slice(-4);
  const tokens = line.text.match(/[\p{L}\p{N}’']+/gu) || [];
  for (let width = 8; width >= 4; width--) {
    for (let i = 0; i <= tokens.length - width; i++) {
      const phrase = tokens.slice(i, i + width).join(" ");
      if (
        phrase.length < 20 ||
        !line.text.includes(phrase) ||
        !prior.some((l) => l.text.includes(phrase))
      )
        continue;
      const echo = applyPlace(s, room, "wall | " + line.id + " | " + phrase);
      if (echo) echo.echo = true;
      return echo;
    }
  }
}
