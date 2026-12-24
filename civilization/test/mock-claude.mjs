// Preloaded only in the isolated server test child. No outbound traffic.
import { appendFileSync } from "node:fs";
import { join } from "node:path";
globalThis.fetch = async (url, { body, signal }) => {
  if (url !== "https://api.anthropic.com/v1/messages")
    throw Error("Unexpected endpoint");
  const request = JSON.parse(body);
  const kind = request.system.includes("architecture of the Backrooms")
    ? "room"
    : request.messages[0].content.includes("private first-person")
      ? "memory"
      : "speech";
  appendFileSync(
    join(process.env.BACKROOMS_DATA, "calls"),
    JSON.stringify({
      kind,
      thinking: request.thinking,
      cap: request.max_tokens,
    }) + "\n",
  );
  const mode = process.env.MOCK_MODE;
  if (kind === "room" && ["timeout", "pause"].includes(mode)) {
    return new Promise((_, reject) =>
      signal.addEventListener("abort", () => reject(signal.reason), {
        once: true,
      }),
    );
  }
  const capped =
    mode === "primary"
      ? kind === "speech"
      : mode === "archive"
        ? request.messages[0].content.includes("Write a short archive entry")
        : kind === "room" || (kind === "memory" && mode === "partial");
  if (mode === "http" && kind === "room")
    return new Response("secret diagnostic", { status: 429 });
  const text = capped
    ? kind === "room"
      ? ""
      : "Unfinished sentence"
    : "I hear the lift.";
  const events = [
    {
      type: "message_start",
      message: {
        usage: {
          input_tokens: 100,
          cache_creation_input_tokens: 9,
          cache_read_input_tokens: 11,
        },
      },
    },
    {
      type: "content_block_delta",
      delta: { type: "thinking_delta", thinking: "Thinking" },
    },
    { type: "content_block_delta", delta: { type: "text_delta", text } },
    {
      type: "message_delta",
      delta: { stop_reason: capped ? "max_tokens" : "end_turn" },
      usage: { output_tokens: capped ? request.max_tokens : 20 },
    },
    { type: "message_stop" },
  ];
  return new Response(
    events.map((x) => "data: " + JSON.stringify(x) + "\n\n").join(""),
  );
};
