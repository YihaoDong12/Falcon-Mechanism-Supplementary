import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);

test("every media and data file used by the page exists", async () => {
  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  const files = [...page.matchAll(/"((?:media|data)\/[^"]+)"/g)].map((m) => m[1]);
  assert.ok(files.length > 25);
  await Promise.all(files.map((f) => access(new URL(`public/${f}`, root))));
});

test("the page reports the values of the results table", async () => {
  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  const [head, ...rows] = (await readFile(new URL("public/data/summary.csv", root), "utf8")).trim().split(/\r?\n/);
  const keys = head.split(",");
  for (const row of rows) {
    const v = Object.fromEntries(row.split(",").map((x, i) => [keys[i], x]));
    assert.ok(page.includes(`${v.wingtip_rmse_mm} / ${v.wrist_rmse_mm} mm`), v.design);
  }
});
