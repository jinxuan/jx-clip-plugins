#!/usr/bin/env node
// Package the official processor plugins for the open-source plugin
// repository (issue #5): one zip per plugin (the plugin folder plus the shared
// `_shared/` package it depends on by path) and a registry.json that the app's
// Settings → 处理插件 reads from the latest GitHub Release.
//
//   node plugins/scripts/package.mjs <out-dir> <release-tag> [repo=jinxuan/jx-clip-plugins]
//
// Then: gh release create <tag> <out-dir>/* -R <repo>
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const PLUGINS = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const [outArg, tag, repo = "jinxuan/jx-clip-plugins"] = process.argv.slice(2);
if (!outArg || !tag) {
  console.error("usage: package.mjs <out-dir> <release-tag> [repo]");
  process.exit(2);
}
const out = resolve(outArg);
mkdirSync(out, { recursive: true });

const SKIP = new Set([".venv", "__pycache__", ".pytest_cache", "tests", ".ruff_cache", ".mypy_cache"]);
const copy = (src, dest) =>
  cpSync(src, dest, { recursive: true, filter: (p) => !p.split("/").some((part) => SKIP.has(part)) });

/** What the user needs before the plugin can run, shown in Settings. */
function requires(manifest) {
  const r = ["uv"];
  if (manifest.needs?.includes("claude")) r.push("Claude Code");
  if (manifest.needs?.includes("ml")) r.push("Apple 芯片的 Mac");
  if (manifest.run?.includes("node") || manifest.id === "youtube") r.push("node");
  return r;
}

const DESCRIPTIONS = {
  youtube: "YouTube 视频：字幕、章节、热门评论和关键帧，整理成可搜索的文字稿。",
  podcast: "播客：找到节目方文字稿，或在本机语音识别、区分说话人，再用 Claude Code 精修成文章。",
};

const registry = { schema_version: 1, generated_at: new Date().toISOString(), plugins: [] };
for (const id of readdirSync(PLUGINS).sort()) {
  const dir = join(PLUGINS, id);
  if (id.startsWith("_") || !statSync(dir).isDirectory()) continue;
  let manifest;
  try {
    manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  } catch {
    continue;
  }
  const stage = mkdtempSync(join(tmpdir(), "jxclip-pkg-"));
  copy(dir, join(stage, id));
  copy(join(PLUGINS, "_shared"), join(stage, "_shared"));
  const zip = join(out, `${id}.zip`);
  rmSync(zip, { force: true });
  execFileSync("zip", ["-qrX", zip, id, "_shared"], { cwd: stage });
  rmSync(stage, { recursive: true, force: true });
  const data = readFileSync(zip);
  registry.plugins.push({
    id,
    name: manifest.name,
    version: manifest.version,
    description: DESCRIPTIONS[id],
    platforms: manifest.platforms,
    needs: manifest.needs ?? [],
    requires: requires(manifest),
    url: `https://github.com/${repo}/releases/download/${tag}/${id}.zip`,
    sha256: createHash("sha256").update(data).digest("hex"),
    size: data.length,
  });
}
writeFileSync(join(out, "registry.json"), `${JSON.stringify(registry, null, 2)}\n`);
console.log(JSON.stringify({ out, plugins: registry.plugins.map((p) => `${p.id}@${p.version} ${p.size}B`) }));
