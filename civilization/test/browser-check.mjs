import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { fixture, waitFor } from "./fixture.mjs";
const { chromium } = createRequire(import.meta.url)("playwright");
const f = await fixture(undefined, 250),
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    headless: true,
  });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 920 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(15000);
  await page.goto(f.url);
  await page.waitForSelector("[data-person]");
  await page.click("#settings");
  for (const provider of ["anthropic", "openai", "custom"]) {
    await page.selectOption("#provider", provider);
    assert.equal(await page.inputValue("#key"), "");
    await page.fill("#key", "fake-credential");
  }
  await page.selectOption("#provider", "ollama");
  await page.click("#load");
  await page.selectOption("#models", "fixture");
  await page.click("#save");
  await page.click("#add");
  await page.fill("#name", "Hazel");
  await page.fill("#role", "Visitor");
  await page.click("#save");
  await page.getByText("Hazel", { exact: true }).click();
  await page.click("#remove");
  await page.fill("#message", "@Guide, can you hear this?");
  await page.press("#message", "Enter");
  await page.click("#run");
  await waitFor(async () => (await f.state()).turns >= 4);
  await page.click("#run");
  await waitFor(async () => !(await f.state()).busy);
  await page.waitForSelector("#notes [data-jump]");
  await page.click("#notes [data-jump]");
  await page.waitForSelector(".flash");
  assert.equal(await page.locator("#feed img").count(), 0);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click("nav [data-page=left]");
  await page.click('[data-room="pool"]');
  await page.selectOption("#kind", "event");
  await page.fill("#message", "A towel falls");
  await page.press("#message", "Enter");
  await page.getByText("A towel falls").waitFor();
  assert.equal(await page.locator("#lines article").count(), 1);
  await page.click("nav [data-page=right]");
  await page.click('[data-tab="memory"]');
  await page.waitForSelector("#focus");
  await page.click("#catchup");
  await page.waitForSelector("#fields blockquote");
  await page.click("#close");
  await page.click("nav [data-page=center]");
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  const claude = await fixture("partial", 100);
  try {
    await claude.post("config", {
      provider: "anthropic",
      apiKey: "mock-only",
      model: "claude-haiku-5-5",
      applyAll: true,
    });
    for (const viewport of [
      { width: 1440, height: 920 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(viewport);
      await page.goto(claude.url);
      await page.waitForSelector("#run-info");
      assert.match(await page.textContent("#run-info"), /charges/);
      await page.click("#tokens");
      await page.fill("#budget", "5500");
      await page.click("#save");
      assert.match(await page.textContent("#run-info"), /5,500/);
      await page.click("#run");
      await waitFor(async () => {
        const s = await claude.state();
        return !s.running && !s.busy && s.diagnostics.length > 0;
      });
      await page.click("#diagnostics");
      await page
        .getByText(/Room reader/)
        .first()
        .waitFor();
      assert.match(await page.textContent("#fields"), /max_tokens/);
      await page.click("#close");
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      assert.ok(
        await page.locator("#feed").evaluate((x) => x.clientHeight > 100),
      );
    }
  } finally {
    await claude.close();
  }
  assert.deepEqual(errors, []);
  console.log(
    "Browser passed: provider switching, model discovery, cast, stream, pause, source jump, inert text, mobile rooms and memories.",
  );
} finally {
  await browser.close();
  await f.close();
}
