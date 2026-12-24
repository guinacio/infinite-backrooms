// Run with Playwright installed. All traffic stays on loopback.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { createServer } from "node:http";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
const { chromium } = createRequire(import.meta.url)("playwright");
const temp = await mkdtemp(join(tmpdir(), "backrooms-ui-"));
const fixture = createServer((req, res) => {
  res.setHeader("Content-Type", "application/json");
  if (req.url === "/api/tags")
    return res.end(JSON.stringify({ models: [{ name: "local", size: 100 }] }));
  if (req.headers.authorization !== "Bearer browser-fixture") {
    res.writeHead(401);
    return res.end();
  }
  if (req.url === "/v1/models")
    return res.end(JSON.stringify({ data: [{ id: "a" }, { id: "b" }] }));
  res.end(
    JSON.stringify({
      choices: [
        {
          message: {
            content: JSON.stringify({ type: "reflect", text: "It is quiet." }),
          },
        },
      ],
    }),
  );
});
fixture.listen(0, "127.0.0.1");
await once(fixture, "listening");
const root = "http://127.0.0.1:" + fixture.address().port;
const probe = createServer().listen(0, "127.0.0.1");
await once(probe, "listening");
const port = probe.address().port;
await new Promise((resolve) => probe.close(resolve));
const child = spawn(process.execPath, ["server.mjs"], {
  cwd: new URL("..", import.meta.url),
  env: {
    ...process.env,
    PORT: String(port),
    OLLAMA_URL: root,
    BACKROOMS_DATA: temp,
  },
});
let browser;
try {
  await once(child.stdout, "data");
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.setDefaultTimeout(5000);
  page.on("pageerror", console.error);
  await page.goto("http://127.0.0.1:" + port);
  await page.click("#settings");
  await page.click("#load-models");
  await page.waitForSelector("#model-select");
  assert.equal(await page.inputValue("#model-id"), "local");
  for (const id of ["openai", "anthropic"]) {
    await page.selectOption("#provider", id);
    assert.equal(await page.inputValue("#api-key"), "");
    await page.fill("#api-key", "dummy-field");
  }
  await page.selectOption("#provider", "custom");
  await page.fill("#base-url", root + "/v1");
  await page.click("#load-models");
  await page.getByText(/HTTP 401/).waitFor();
  await page.fill("#api-key", "browser-fixture");
  await page.click("#load-models");
  await page.selectOption("#model-select", "b");
  assert.equal(await page.inputValue("#model-id"), "b");
  await page.click("#configure-model");
  await page.getByText(/b selected/).waitFor();
  assert.equal(await page.inputValue("#api-key"), "");
  assert.ok(
    await page
      .locator("#settings-dialog")
      .evaluate((el) => el.scrollWidth <= el.clientWidth),
  );
  await page.click("#settings-dialog .close");
  await page.click("#step");
  await page.getByText("1 recorded turns", { exact: true }).waitFor();
  await page.reload();
  await page.getByText("1 recorded turns", { exact: true }).waitFor();
  assert.ok(
    !JSON.stringify(await page.context().storageState()).includes(
      "browser-fixture",
    ),
  );
  await page.click("#settings");
  await page.click("#load-models");
  await page.waitForSelector("#model-select");
  await page.click("#disconnect");
  await page.getByText(/Session key cleared/).waitFor();
  assert.ok(await page.isDisabled("#step"));
  console.log(
    "Provider Settings passed: discovery, error, selection, turn, reload, disconnect.",
  );
} finally {
  await browser?.close();
  child.kill();
  fixture.closeAllConnections();
  fixture.close();
  await rm(temp, { recursive: true, force: true });
}
