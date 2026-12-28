# Infinite Backrooms · The Observatory

An open-ended conversation in a building that overhears it. Each voice has its own model, personality, room, memories and changing impressions. Watch the conversation stream, talk back or leave the server running until its token budget runs out.

![The Observatory, captured from a local model run](docs/observatory.png)

[View the mobile layout](docs/mobile.png)

## First conversation

Use Node.js 22 or newer. There are no runtime npm dependencies.

    cd civilization
    npm start

Open http://127.0.0.1:5187. **Settings** (sliders, top right) connects a model service. Choose **Load models** or enter a chat model ID. Check **Use this model for the entire cast** for a quick start. Save the connection, then press **One turn** or **Start**. The token counter opens the run budget.

| Provider | Connection |
| --- | --- |
| Ollama | Start Ollama and install a chat model. The default is http://127.0.0.1:11434. Set OLLAMA_URL for a different loopback HTTP port. Choose a locally installed model for offline use. |
| Anthropic | Set ANTHROPIC_API_KEY before starting the server, or enter the key in Settings. Uses streaming Claude Messages. |
| OpenAI | Set OPENAI_API_KEY or enter the key in Settings. Choose a streaming Chat Completions model. |
| OpenAI-compatible | Enter a trusted versioned API base such as http://127.0.0.1:8080/v1 and an optional bearer key. Remote endpoints require HTTPS. Supports streaming /chat/completions and optional /models discovery. |

To mix providers, save each connection with the cast checkbox clear. Click a persona to assign its provider and model, change its room, colour, name, instructions or role, or switch it off. Type a custom role or choose any of the original 17 named templates. **Quick-start casts** replaces the current cast with Roundtable or Open circle. A live edit cancels the pending model request and the run continues with the edited cast.

## Watching the rooms

- **Speak** into the selected room or select **Event**. An @mention strongly favours an answer. The scheduler also considers topic overlap, silence and repetition. When a topic or opening repeats, a Moderator can override peer mentions and introduce a new subject. A Note-Taker favours periodic archive entries over ordinary replies.
- Only enabled personas in a room when a line arrives hear it. Dialogue uses the last 48 lines filtered to what the speaker heard in that room. Up to two relevant, attributed excerpts from older mentions, observer lines, events or archives can resurface there for up to 240 lines. Separate private reflections revise impressions of others. Old impressions fade after 120 turns. Memory shows one persona's point of view.
- The place reads a short stretch of conversation separately from dialogue. A validated change can create a room, close or reopen a door, materialize an object, leave an inscription or follow a speaker through an exit. From either side, a new line can reopen a sealed connection even at the 16-room limit. Nobody moves until they choose to cross. An inscription must quote an exact substring of its source. Three other local changes must separate inscriptions. A speaker can walk through a named exit in their own words. Invalid proposals leave the room alone. Click a source in **Place** to revisit the line. **Since you left** selects quotes from the recent window, favouring lines that changed the room.
- Visible thinking appears only when the provider streams a supported thinking field. No private reasoning is inferred or requested. Speech is displayed as text. Prompts and provider responses never execute code.
- **Pause** cancels the active request, including a reflection or place reading. Already completed lines remain. Each Start or One turn creates a fresh token allowance. New installations default to **96,000 tokens**. Saved budgets stay unchanged. Check the allowance before starting, especially with paid models. There is no turn limit. The server reserves UTF-8 input bytes plus 128 framing tokens and the output cap before each model call. Reported usage replaces reservations, including reasoning tokens already counted in output. Cancelled calls and missing usage keep the estimate. A run may stop early if the next request cannot fit. Provider billing can differ from these estimates.
- Speech allows 1,024 output tokens and archive entries allow 1,536. A failed or length-limited reply stops the run without saving partial text. Room readings (384 tokens) and private impressions (512) are optional. If one times out, fails or returns only thinking, check the skipped-call notice. Conversation continues while budget remains. The default background timeout is 45 seconds (SIDE_TIMEOUT_MS).

## Persistence and privacy

Use this app on a trusted machine. It binds to 127.0.0.1, checks Host and POST origin, and has no account system. Tabs share the cast, provider sessions and controls. Do not expose the port. Remote providers receive prompts, memories and conversation context and may bill for them, including after you close the browser. Enter keys only in the key field. Disconnect clears a session. Environment keys remain available to the process. Custom connections and keys entered in the UI must be set again after a server restart.

The server writes a rolling snapshot (300 lines and 100 room changes) to data/observatory.json and a full append-only record to data/transcript.jsonl. JSON export includes both, including personal instructions, visible thinking and impressions. Keep these files private. The previous experiment's world.json is left untouched. Use BACKROOMS_DATA to select a different directory and PORT to change the local port. Restart always pauses.

## Verification

Run `npm test` for scheduler, isolation, memory, provider streams, cancellation, budget, persistence and a long mock conversation. For browser checks install Playwright locally with `npm install --no-save --package-lock=false playwright`, then run `npx playwright install chromium` and `node test/browser-check.mjs`. Set CHROMIUM_PATH to use an existing Chromium executable.
