// Optional reproducible browser acceptance test.
// npm install --no-save --package-lock=false playwright && npx playwright install chromium
// CHROMIUM_PATH may point to a compatible local Chromium executable.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
const { chromium } = createRequire(import.meta.url)("playwright");
const probe = createServer();
await new Promise((r) => probe.listen(0, "127.0.0.1", r));
const port = probe.address().port;
await new Promise((r) => probe.close(r));
const child = spawn(process.execPath, ["demo.mjs"], {
  cwd: new URL("..", import.meta.url),
  env: { ...process.env, PORT: String(port) },
  stdio: "ignore",
});
const origin = "http://127.0.0.1:" + port;
const temp = await mkdtemp(join(tmpdir(), "backrooms-browser-"));
let browser;
try {
  for (let i = 0; i < 80; i++) {
    try {
      if ((await fetch(origin)).ok) break;
    } catch {}
    await new Promise((r) => setTimeout(r, 30));
  }
  browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH
      ? { executablePath: process.env.CHROMIUM_PATH }
      : {}),
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });
  let page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(origin);
  await page.waitForSelector(".resident");
  assert.equal(await page.locator(".resident").count(), 6);
  assert.equal(await page.locator(".room").count(), 5);
  assert.match(await page.locator("#turn-count").innerText(), /32 recorded/);
  await page.getByRole("button", { name: "One turn" }).click();
  assert.match(await page.locator("#turn-count").innerText(), /33 recorded/);
  const power = Number(
    (await page.locator("#power").innerText()).replace("%", ""),
  );
  await page.getByRole("button", { name: "Intervene" }).click();
  await page.getByRole("button", { name: "Lights out" }).click();
  await page.getByRole("button", { name: "Introduce event" }).click();
  assert.equal(
    await page.locator("#power").innerText(),
    Math.max(0, power - 25) + "%",
  );
  assert.match(await page.locator("#journal-list").innerText(), /Lights out/);
  await page.locator("#journal-list .record-link").first().click();
  assert.match(
    await page.locator("#record-body").innerText(),
    /World state changes/i,
  );
  assert.match(
    await page.locator("#record-body").innerText(),
    /Atlas, Vesper, Moss, Bolt, Echo, Reed/,
  );
  await page.locator("#record-dialog .close").click();
  await page.getByRole("tab", { name: "Relationships" }).click();
  assert.equal(await page.locator(".relation").count(), 15);
  await page.getByRole("tab", { name: "Lore", exact: true }).click();
  assert.match(await page.locator("#analysis-body").innerText(), /Lights out/);
  await page.getByRole("button", { name: "Settings" }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export world" }).click();
  await (await download).saveAs(join(temp, "world.json"));
  await page.locator("#settings-dialog .close").click();
  await page.getByRole("button", { name: "One turn" }).click();
  assert.match(await page.locator("#turn-count").innerText(), /34 recorded/);
  await page.getByRole("button", { name: "Settings" }).click();
  await page.locator("#import-file").setInputFiles(join(temp, "world.json"));
  await page.locator("#settings-dialog .close").click();
  assert.match(await page.locator("#turn-count").innerText(), /33 recorded/);
  await page.reload();
  await page.waitForSelector(".resident");
  assert.match(await page.locator("#turn-count").innerText(), /33 recorded/);
  const storedContext = await page.context().storageState();
  const item = storedContext.origins
    .find((o) => o.origin === origin)
    .localStorage.find((x) => x.name === "infinite-backrooms.v2.demo");
  const saved = JSON.parse(item.value);
  saved.playing = true;
  saved.savedAt = Date.now() - 310000;
  item.value = JSON.stringify(saved);
  await page.context().close();
  const restoredContext = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    storageState: storedContext,
  });
  page = await restoredContext.newPage();
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(origin);
  await page.waitForSelector(".resident");
  assert.match(await page.locator("#turn-count").innerText(), /153 recorded/);
  await page.getByRole("tab", { name: "Since you left" }).click();
  assert.match(
    await page.locator("#analysis-body").innerText(),
    /simulated 120 turns/,
  );
  await page.getByRole("button", { name: "Mark observed" }).click();
  assert.match(
    await page.locator("#analysis-body").innerText(),
    /0 new records/,
  );
  await page.getByRole("button", { name: "Run world" }).click();
  await page.getByRole("button", { name: "Pause world" }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(
    await page.evaluate(() => document.documentElement.scrollWidth),
    390,
  );
  await page.getByRole("button", { name: "Intervene" }).click();
  await page.locator("#custom-event").fill("<b>Observed signal</b>");
  await page.getByRole("button", { name: "Introduce event" }).click();
  assert.match(
    await page.locator("#journal-list").innerText(),
    /<b>Observed signal<\/b>/,
  );
  assert.equal(await page.locator("#journal-list p b").count(), 0);
  assert.deepEqual(errors, []);
  console.log(
    "Browser acceptance passed: desktop and 390px mobile, turns, incident effects, evidence, lore, trust, export/import, reload, bounded absence, run/pause and text escaping.",
  );
  if (process.env.SCREENSHOT_PATH)
    await page.screenshot({
      path: process.env.SCREENSHOT_PATH,
      fullPage: true,
    });
} finally {
  await browser?.close();
  child.kill();
  await rm(temp, { recursive: true, force: true });
}
