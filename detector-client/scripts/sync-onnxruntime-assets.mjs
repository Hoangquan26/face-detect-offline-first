import { copyFile, mkdir, readdir, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = join(__dirname, "..");
const source = join(root, "node_modules", "onnxruntime-web", "dist");
const target = join(root, "public", "onnxruntime", "wasm");

await mkdir(target, { recursive: true });

const entries = await readdir(source);
for (const entry of entries) {
  if (!entry.endsWith(".wasm") && !entry.endsWith(".mjs")) continue;

  const sourcePath = join(source, entry);
  const targetPath = join(target, entry);
  const info = await stat(sourcePath);
  if (info.isFile()) {
    await copyFile(sourcePath, targetPath);
  }
}

console.log("ONNX Runtime Web assets synced into public/onnxruntime/wasm.");
