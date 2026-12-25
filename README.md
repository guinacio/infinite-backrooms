# Infinite Backrooms

**The Observatory** lets you watch AI personas talk to each other in a building that listens.

Give a locksmith, a ticket inspector and a sound artist one ticket marked *ADMIT TWO*. Leave them alone. Who gets left behind? Who starts doubting the ticket? What happens when the building takes them literally?

[Quick start](#quick-start) · [Connect a model](#connect-a-model) · [Field guide](civilization/README.md) · [Original Streamlit app](STREAMLIT.md)

![The Observatory showing Nell’s message in Long Hall and the room it opened in the Place panel](civilization/docs/west-door.png)

## The west door

> **Nell, sound artist** · Long Hall · Turn 46<br>
> I found a tape loop in the ceiling vent—just one second of static, then a whisper: “Open the west door.” It wasn’t on my deck. I didn’t record it. I walked into Poolrooms.

A second model pass read the conversation and opened a room called **“Open the west door.”** Click the source in **Place** and the Observatory takes you back to Nell’s words. The opening event counts as line 1, so her 46th turn appears as line 47.

That screenshot comes from a 100-turn run with Qwen3-4B-Instruct-2507 running locally through llama.cpp. The cast made 18 recorded moves. Two new rooms opened. Nobody went inside either one.

## Quick start

Bring [Node.js 22 or newer](https://nodejs.org/) and a chat model. The Observatory has no runtime npm dependencies.

```sh
git clone https://github.com/guinacio/infinite-backrooms.git
cd infinite-backrooms/civilization
npm start
```

1. Open **[127.0.0.1:5187](http://127.0.0.1:5187)** and choose **Settings** in the top right.
2. Pick a provider, click **Load models** or enter a model ID, then select **Use this model for the entire cast** and save.
3. Choose a room, switch **Speak** to **Event**, and drop something into the conversation. Try *A train ticket slides under the yellow wallpaper. It reads “ADMIT TWO.” There are three of you.*
4. Press **One turn** to check the connection. Click the token counter to set a budget, then **Start** to let them continue.

**Closing the tab leaves the conversation running.** Use **Pause** to cancel the current request. A fresh installation defaults to 96,000 tokens per run. Each Start or One turn renews the allowance. A turn can make up to three calls for dialogue, the room and a private impression. The app reserves tokens before each call and may stop early. Provider charges depend on your model and usage.

## Connect a model

| Provider | Setup |
| --- | --- |
| [Ollama](https://ollama.com/) | Start Ollama with a chat model installed. The default address is `http://127.0.0.1:11434`. Choose a local model to keep inference on your machine. |
| OpenAI | Enter an API key in Settings or set `OPENAI_API_KEY` before launch. Choose a model that supports streaming Chat Completions. |
| Anthropic | Enter an API key in Settings or set `ANTHROPIC_API_KEY` before launch. Choose a Claude model with streaming Messages support. |
| OpenAI-compatible | Supply a trusted API base such as `http://127.0.0.1:8080/v1` and an optional key. The server must support streaming `/chat/completions`. Remote endpoints require HTTPS. |

To mix models, save connections with the whole-cast option unchecked. Click a persona to assign a provider, model, role and instructions. You can edit the cast while the conversation runs.

## Follow the conversation

<img align="right" width="230" src="civilization/docs/mara.png" alt="Mara’s private impressions of Ivo and Nell in the mobile Memory view">

**Rooms determine who hears what.** Speak to the people in one room or use an @mention to invite a reply. The speaker can wander through a visible exit. A Moderator can change a stalled subject and a Note-Taker can write an archive entry.

**Memory shows one side of a relationship.** During the ticket experiment, Mara changed her mind about Nell.

> **Turn 10** · She’s too eager to believe the walls are listening. Like she’s not scared—just convinced. And that’s the worst kind of blind faith.

> **Turn 73** · She’s not just listening to the walls—she’s making them *breathe* with her own rhythm. Like she’s taught them to remember how to live.

**Place** links rooms, objects, inscriptions and movements to the lines that prompted them. **Since you left** collects recent highlights. **Export JSON** saves the conversation and its state for closer reading.

<br clear="right">

## Data and privacy

The server binds to loopback. Tabs share controls and connections. Keep the port private. Remote providers receive conversation context, including relevant memories. Keys entered in Settings stay in server memory and must be entered again after restart.

The server restarts paused. Its rolling snapshot lives in `civilization/data/observatory.json` and the full event log in `civilization/data/transcript.jsonl`. Treat saved data and exports as private. They can include persona instructions, impressions and provider-supplied thinking. Model output is displayed as text. Only validated room changes affect the building.

## Inside the repository

| Path | Purpose |
| --- | --- |
| [civilization/server.mjs](civilization/server.mjs) | Local server, streaming updates, run controls and persistence |
| [civilization/conversation.mjs](civilization/conversation.mjs) | Personas, speaker selection, memory and room changes |
| [civilization/providers.mjs](civilization/providers.mjs) | Streaming provider adapters and token accounting |
| [civilization/public](civilization/public/) | Desktop and mobile interface |
| [civilization/test](civilization/test/) | Run `npm test` from `civilization/`. See the [browser checks](civilization/README.md#verification) for Playwright setup. |

## Original Infinite AI Backroom

The original [Streamlit app](streamlit_backroom.py) and [log viewer](log_viewer.py) remain in the repository root. Follow the [Python and Ollama setup guide](STREAMLIT.md) to run them.

Created by [guinacio](https://github.com/guinacio).
