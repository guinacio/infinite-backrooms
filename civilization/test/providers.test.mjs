import test from "node:test";
import assert from "node:assert/strict";
import { connection, stream, listModels } from "../providers.mjs";

const messages = [
  { role: "system", content: "rules" },
  { role: "user", content: "world" },
];
const apiKey = "fixture-secret";
for (const [provider, root] of Object.entries({
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com/v1",
  custom: "http://localhost:1234/proxy/v1",
})) {
  test(provider + " model discovery and generation", async (t) => {
    const config = connection({
      provider,
      apiKey,
      baseUrl: provider === "custom" ? root + "/" : "https://ignored.test",
    });
    const claude = provider === "anthropic";
    const calls = [];
    t.mock.method(globalThis, "fetch", async (url, options) => {
      calls.push({ url, options });
      if (!options.body) return Response.json({ data: [{ id: "test-model" }] });
      const rows = claude
        ? [
            { type: "message_start", message: { usage: { input_tokens: 10 } } },
            {
              type: "content_block_delta",
              delta: { type: "thinking_delta", thinking: "Visible" },
            },
            {
              type: "content_block_delta",
              delta: { type: "text_delta", text: "Hello" },
            },
            { type: "message_delta", usage: { output_tokens: 2 } },
            { type: "message_stop" },
          ]
        : [
            { choices: [{ delta: { content: "Hello" } }] },
            { usage: { prompt_tokens: 10, completion_tokens: 2 } },
          ];
      return new Response(
        rows.map((obj) => "data: " + JSON.stringify(obj) + "\n\n").join("") +
          "data: [DONE]\n\n",
      );
    });
    assert.deepEqual(await listModels(config), ["test-model"]);
    const reply = await stream(
      config,
      "test-model",
      ["rules", "world"],
      128,
      AbortSignal.timeout(1000),
      () => {},
    );
    assert.equal(reply.text, "Hello");
    assert.equal(reply.usage, 12);
    assert.equal(reply.thinking, claude ? "Visible" : "");
    assert.deepEqual(
      calls.map((c) => c.url),
      [root + "/models", root + (claude ? "/messages" : "/chat/completions")],
    );
    for (const { options } of calls) {
      assert.equal(options.redirect, "error");
      if (claude) {
        assert.equal(options.headers["x-api-key"], apiKey);
        assert.equal(options.headers["anthropic-version"], "2023-06-01");
      } else assert.equal(options.headers.Authorization, "Bearer " + apiKey);
    }
    const payload = JSON.parse(calls[1].options.body);
    assert.equal(payload.model, "test-model");
    assert.deepEqual(payload.messages, claude ? messages.slice(1) : messages);
    if (claude) assert.equal(payload.system, "rules");
    assert.ok(!calls[1].options.body.includes(apiKey));
  });
}
test("credentials are bound to one provider and one base URL", () => {
  const input = {
    provider: "custom",
    baseUrl: "https://example.test/v1",
    reuseKey: true,
  };
  const current = connection({ ...input, apiKey });
  assert.equal(connection(input, current).apiKey, apiKey);
  assert.equal(
    connection({ ...input, baseUrl: "https://example.test/v2" }, current)
      .apiKey,
    "",
  );
  for (const provider of ["unknown"])
    assert.throws(() => connection({ provider, reuseKey: true }, current));
  for (const baseUrl of [
    "http://example.test",
    "https://user:pass@example.test",
    "https://example.test/?key=secret",
    "file:///tmp/test",
    "https://example.test/#secret",
  ])
    assert.throws(() => connection({ ...input, baseUrl }));
});
test("provider errors never echo raw upstream diagnostics", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response(apiKey, { status: 401 }),
  );
  await assert.rejects(listModels(connection({ provider: "openai", apiKey })), {
    message: "Provider HTTP 401. Check API key and permissions.",
  });
});
test("custom UTF-8 stream handles split frames and missing usage without inventing thinking", async (t) => {
  const bytes = new TextEncoder().encode(
    'data: {"choices":[{"delta":{"content":"The door…"}}]}\n\ndata: [DONE]\n\n',
  );
  t.mock.method(
    globalThis,
    "fetch",
    async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            for (const b of bytes) controller.enqueue(Uint8Array.of(b));
            controller.close();
          },
        }),
      ),
  );
  const cfg = connection({
    provider: "custom",
    baseUrl: "http://localhost:4321/v1",
  });
  const result = await stream(
    cfg,
    "chat",
    ["prompt", "content"],
    64,
    AbortSignal.timeout(1000),
    () => {},
  );
  assert.deepEqual(result, { text: "The door…", thinking: "", usage: null });
});
test("Anthropic environment credential is confined to Anthropic", () => {
  const before = process.env.ANTHROPIC_API_KEY;
  try {
    process.env.ANTHROPIC_API_KEY = "fixture-anthropic";
    const config = connection({ provider: "anthropic" });
    assert.equal(config.apiKey, "fixture-anthropic");
    assert.equal(
      connection(
        {
          provider: "custom",
          baseUrl: "https://example.test/v1",
          reuseKey: true,
        },
        config,
      ).apiKey,
      "",
    );
  } finally {
    if (before === undefined) delete process.env.ANTHROPIC_API_KEY;
    else process.env.ANTHROPIC_API_KEY = before;
  }
});
test("OpenAI keeps the finish reason through the final usage frame and counts reasoning once", async (t) => {
  const config = connection({ provider: "openai", apiKey });
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    const req = JSON.parse(opts.body);
    assert.equal(req.reasoning_effort, "low");
    const frames = [
      {
        choices: [
          { delta: { content: "Unfinished" }, finish_reason: "length" },
        ],
      },
      {
        choices: [],
        usage: {
          prompt_tokens: 72,
          completion_tokens: 180,
          completion_tokens_details: { reasoning_tokens: 160 },
          total_tokens: 252,
        },
      },
    ];
    return new Response(
      frames.map((f) => "data: " + JSON.stringify(f) + "\n\n").join("") +
        "data: [DONE]\n\n",
    );
  });
  await assert.rejects(
    stream(
      config,
      "gpt-5",
      ["task", "input"],
      180,
      AbortSignal.timeout(2000),
      () => {},
      true,
    ),
    (e) => e.usage === 252 && e.message.includes("length"),
  );
});
test("Ollama side calls disable thinking and reject length stops", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    assert.equal(JSON.parse(opts.body).think, false);
    return new Response(
      JSON.stringify({
        message: { content: "Not yet" },
        done: true,
        done_reason: "length",
        prompt_eval_count: 100,
        eval_count: 120,
      }) + "\n",
    );
  });
  await assert.rejects(
    stream(
      { provider: "ollama", root: "http://localhost" },
      "fixture",
      ["task", "input"],
      120,
      AbortSignal.timeout(2000),
      () => {},
      true,
    ),
    (e) => e.usage === 220 && e.message.includes("length"),
  );
});
test("A missing stop reason at the full output cap cannot certify a complete reply", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () =>
      new Response(
        'data: {"choices":[{"delta":{"content":"Maybe"}}],"usage":{"prompt_tokens":20,"completion_tokens":120}}\n\ndata: [DONE]\n\n',
      ),
  );
  await assert.rejects(
    stream(
      connection({ provider: "custom", baseUrl: "http://localhost:4321/v1" }),
      "chat",
      ["task", "input"],
      120,
      AbortSignal.timeout(2000),
      () => {},
    ),
    (e) => e.usage === 140 && e.message.includes("without a finish reason"),
  );
});
