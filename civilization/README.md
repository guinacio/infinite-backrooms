# Infinite Backrooms — The Observatory

A living fictional colony rather than a chat transcript. Six residents inhabit an interconnected facility, pursue distinct motives, interact with one another, accumulate memories, change their beliefs and leave a record of what happened.

![The Observatory desktop interface](docs/observatory.png)

The original Streamlit Infinite AI Backroom remains in the repository root. This v2 experiment is independent and does not change its dependencies, data or behavior.

## Start in seconds

Requires Node.js 22 or newer. There are no runtime npm dependencies.

    cd civilization
    npm run demo

Open http://127.0.0.1:5188. The demo starts on day two, with a seeded incident and 32 turns already simulated. It uses a deterministic rule-based policy — **no LLM calls**. Explore a room, select a resident, run or advance the world, inject an incident, inspect the chronicle, relationships and lore, and export or restore JSON snapshots from Settings. To compare outcomes, export a moment, introduce different incidents and restore the same snapshot between experiments.

Demo state is browser-local. If you leave a running demo, it computes up to 120 missed turns when you return, pauses and displays the new records in “Since you left.” This is simulated catch-up, not an actual background model run. Browser storage can be cleared; export important worlds.

## Use a model

Run the local server from the repository root.

    cd civilization
    npm start

Open http://127.0.0.1:5187 and choose **Settings → Provider**. The static demo on port 5188 has no model access.

| Provider | What to enter |
| --- | --- |
| Local Ollama | Start Ollama, install a local model, then choose **Load models**. No key is needed. |
| OpenAI | Supply an OpenAI API key and choose a Chat Completions model supporting JSON mode. |
| Anthropic | Supply an Anthropic API key and choose a Claude Messages model. |
| Custom OpenAI-compatible | Enter a trusted API base URL such as `http://127.0.0.1:1234/v1` and an optional bearer key. Use HTTPS for remote endpoints. |

Choose **Load models** and select a chat model, or type a model ID directly for non-Ollama providers. Model catalogs may include unsupported models. Custom servers must support `POST /chat/completions` relative to the base URL. Listing via `GET /models` is optional. URLs containing credentials, query strings or fragments are rejected and redirects are disabled.

Select **Use model**, then **One turn** to test generation. Each turn sends resident context, memories and recent events (including observer input) to the active provider. Switching providers continues the same server world. Only use endpoints you trust and avoid sensitive world content.

**Remote calls may cost money.** An unattended run makes up to 120 calls (default 48) and continues while the tab is closed if the server stays up. Pause before changing models. A provider error or invalid action stops the run without advancing the world.

The local server holds one shared connection for all tabs. Keys are kept in server memory and excluded from saved worlds, browser storage and exports. **Disconnect** clears the active connection. Restarting restores the world and any local Ollama selection, with runs paused. Re-enter remote settings after a restart.

Ollama uses loopback HTTP only. The app excludes cloud-tagged and remote models reported by Ollama. For offline operation, disable cloud features in Ollama itself.

| Environment variable | Default                     |
| -------------------- | --------------------------- |
| PORT                 | 5187 (server) / 5188 (demo) |
| OLLAMA_URL           | http://127.0.0.1:11434      |
| BACKROOMS_DATA       | civilization/data           |

The local server binds to 127.0.0.1. It refuses non-loopback Host headers and cross-origin mutations. No authentication is implemented, so do not expose the server to a LAN or the public internet.

## How it works

Both engines propose the same typed action. The shared reducer validates the current resident, allowed destinations, room-specific activities and co-location for social interactions. One accepted action changes the world, records its cause, updates relevant personal memories and advances the clock. The model cannot directly mutate world state, call tools, change trust values, create rooms or execute instructions hidden in other residents' utterances.

- **Agency:** six independent roles, goals, beliefs, energy and mood; fair turn scheduling; one action per turn.
- **Space:** five rooms. Gather in the Garden, repair in the Workshop, explore at the Threshold, and talk only with co-located residents.
- **Relationships:** symmetric trust changes due to cooperation, conversation and disagreement, not model-invented scores.
- **Memory:** up to 24 observations per resident; current belief; last 600 chronicle records and last 50 lore records. Incidents are visible to everyone. Model context contains only relevant recent events and personal memories.
- **Interventions:** supply shortages, blackouts, discoveries, signals, gifts or arbitrary narrative events. Predefined incidents affect the resource state; free-text incidents are narrative observations.
- **Persistence:** structured snapshots in demo localStorage or atomic local-server JSON saves. The old log format remains separate.
- **Bounds:** 120 turns per unattended run, minimum 3 seconds between model calls, a two-minute timeout per inference, explicit pause, and fail-closed validation. No model fallback is disguised as real inference.

The model can write in-character interpretations and lore; the UI distinguishes these from observed deterministic world changes. This is an experimental fictional simulation, not a claim of consciousness or actual autonomous social behavior.

## Test

    npm test

The Node test suite includes reproducibility, alternate incident trajectories, fairness over 2,400 turns, bounded retention, resource changes, social trust, snapshot validation and provider request and key isolation checks, and a local HTTP integration test with mock Ollama and OpenAI-compatible endpoints covering generation, rejection, cancellation, run limits and restart persistence.

Optional browser acceptance test: install Playwright locally with `npm install --no-save --package-lock=false playwright`, then `npx playwright install chromium` and `node test/browser-check.mjs`. Set `CHROMIUM_PATH` if using your own Chromium binary. This covers desktop and mobile layout, event evidence, relationship/lore views, export/import, reload, bounded absence and text escaping.

Run `node test/provider-browser.mjs` with the same Playwright setup to exercise Settings, model listing, a mock turn, reload and disconnect on mobile.

Live model quality and cross-model behavior are **not yet benchmarked**. No real Ollama model was run during development in the hosted environment. A useful next evaluation would compare a fixed set of incident scenarios across local models, testing valid-action rate, repetition, memory coherence and whether interventions change behavior.

## Layout

- public/world.js: deterministic world rules and demo policy
- public/app.js: interactive observer UI, snapshots, history and provider controls
- server.mjs: bounded simulation and persisted world state
- providers.mjs: OpenAI, Anthropic and custom model requests
- demo.mjs: no-key static preview server
- test/: reducer and server tests

The contents of public/ can also be hosted on a static site, with the demo engine only.
