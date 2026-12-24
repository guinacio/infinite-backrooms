import test from "node:test";
import assert from "node:assert/strict";
import { connection, generate, listModels } from "../providers.mjs";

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
    const content = '{"type":"reflect","text":"Thinking"}';
    t.mock.method(globalThis, "fetch", async (url, options) => {
      calls.push({ url, options });
      return Response.json(
        !options.body
          ? { data: [{ id: "test-model" }] }
          : claude
            ? { content: [{ type: "text", text: content }] }
            : { choices: [{ message: { content } }] },
      );
    });
    assert.deepEqual(await listModels(config), ["test-model"]);
    assert.equal(
      await generate(config, "test-model", messages, AbortSignal.timeout(1000)),
      content,
    );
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
  for (const provider of ["openai", "anthropic", "unknown"])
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
