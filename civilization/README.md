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

## Let local models inhabit the colony

1. Start Ollama locally and install an instruction-following model that fits your hardware.
2. Run:

       cd civilization
       npm start

3. Open http://127.0.0.1:5187. In Settings, choose **Connect local Ollama**, select an installed local model and confirm it.
4. Advance one turn, or start an unattended run (1–120 turns, default 48). Pause at any time. The application saves each completed turn before advancing; failures stop the run without inventing a model response.
5. Keep the server and Ollama running to continue after closing the browser. Reopening the local UI reconnects to the saved local world. Restarting the server restores the world but does **not** automatically restart inference.

The app uses Ollama's [chat endpoint](https://docs.ollama.com/api/chat) and [installed model list](https://docs.ollama.com/api/tags). The server accepts only loopback Ollama URLs. Cloud-tagged and remote models reported by Ollama are excluded; for an offline guarantee, configure Ollama itself to disable cloud features. No API keys or external tools are used by the app.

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

The Node test suite includes reproducibility, alternate incident trajectories, fairness over 2,400 turns, bounded retention, resource changes, social trust, snapshot validation and a local HTTP integration test with a mock Ollama endpoint covering generation, rejection, cancellation, run limits and restart persistence.

Optional browser acceptance test: install Playwright locally with `npm install --no-save --package-lock=false playwright`, then `npx playwright install chromium` and `node test/browser-check.mjs`. Set `CHROMIUM_PATH` if using your own Chromium binary. This covers desktop and mobile layout, event evidence, relationship/lore views, export/import, reload, bounded absence and text escaping.

Live model quality and cross-model behavior are **not yet benchmarked**. No real Ollama model was run during development in the hosted environment. A useful next evaluation would compare a fixed set of incident scenarios across local models, testing valid-action rate, repetition, memory coherence and whether interventions change behavior.

## Layout

- public/world.js: deterministic world rules and demo policy
- public/app.js: interactive observer UI, snapshots, history and local model controls
- server.mjs: bounded local Ollama inference and persisted world state
- demo.mjs: no-key static preview server
- test/: reducer and server tests

The contents of public/ can also be hosted on a static site, with the demo engine only.
