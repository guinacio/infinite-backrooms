import http from "node:http";
import { readFile } from "node:fs/promises";
import { extname } from "node:path";
const mime = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
};
const allowed = [
  "index.html",
  "style.css",
  "app.js",
  "world.js",
  "favicon.svg",
];
http
  .createServer(async (req, res) => {
    let p =
      new URL(req.url, "http://localhost").pathname.slice(1) || "index.html";
    if (!allowed.includes(p)) {
      res.writeHead(404);
      return res.end("Not found");
    }
    try {
      const b = await readFile(new URL("./public/" + p, import.meta.url));
      res.writeHead(200, { "Content-Type": mime[extname(p)] });
      res.end(b);
    } catch {
      res.writeHead(404);
      res.end();
    }
  })
  .listen(Number(process.env.PORT || 5188), "127.0.0.1", () =>
    console.log("Demo at http://127.0.0.1:" + (process.env.PORT || 5188)),
  );
