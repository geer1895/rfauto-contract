import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEMO_DIR = path.resolve(__dirname, "../../docs/web-demo");
const WASM_PATH = path.join(DEMO_DIR, "rfcontract_core.wasm");
const HTML_PATH = path.join(DEMO_DIR, "index.html");

function refSigmaMax2x2(s11r, s11i, s12r, s12i, s21r, s21i, s22r, s22i) {
  const frob2 =
    s11r * s11r + s11i * s11i +
    s12r * s12r + s12i * s12i +
    s21r * s21r + s21i * s21i +
    s22r * s22r + s22i * s22i;
  const dr = (s11r * s22r - s11i * s22i) - (s12r * s21r - s12i * s21i);
  const di = (s11r * s22i + s11i * s22r) - (s12r * s21i + s12i * s21r);
  const disc = Math.max(frob2 * frob2 - 4 * (dr * dr + di * di), 0);
  return Math.sqrt(0.5 * (frob2 + Math.sqrt(disc)));
}

test("offline WASM 1.0 kernel parity <= 1e-12 and bundle hygiene", async () => {
  const wasmBytes = fs.readFileSync(WASM_PATH);
  assert.deepEqual(
    [...wasmBytes.subarray(0, 8)],
    [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
  );

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;

  const cases = [
    [0.1, 0.05, 0.8, -0.1, 0.8, -0.1, 0.1, 0.05],
    [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [0.2, -0.3, 0.5, 0.4, 1.1, -0.2, -0.1, 0.25],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
  ];
  for (const c of cases) {
    const got = ex.sigma_max_2x2(...c);
    const ref = refSigmaMax2x2(...c);
    assert.ok(Math.abs(got - ref) <= 1e-12, `sigma_max mismatch: ${got} vs ${ref}`);
  }

  const recipGot = ex.reciprocity_err_2x2(0.8, -0.1, 0.2, 0.3);
  const recipRef = Math.sqrt(2 * (0.6 * 0.6 + 0.4 * 0.4));
  assert.ok(Math.abs(recipGot - recipRef) <= 1e-12);

  const chuGot = ex.chu_q_limit(0.5);
  assert.ok(Math.abs(chuGot - 10.0) <= 1e-12);

  const bfGot = ex.bode_fano_rl_limit(1e-10, 2 * Math.PI * 1e9);
  const bfRef = Math.exp(-Math.PI / (1e-10 * 2 * Math.PI * 1e9));
  assert.ok(Math.abs(bfGot - bfRef) <= 1e-12);

  assert.ok(Math.abs(ex.passivity_margin(1.05, 1e-3) - (-0.049)) <= 1e-12);

  // Verify self-contained HTML zero-CDN, CSP, base64 embed, and < 3 MB total size.
  const html = fs.readFileSync(HTML_PATH, "utf-8");
  assert.ok(!html.includes("http://") && !html.includes("https://"));
  assert.ok(!html.toLowerCase().includes("oscilloscope"));
  assert.ok(html.includes(wasmBytes.toString("base64")));
  assert.ok(html.includes("default-src 'none'"));

  const totalBytes = fs
    .readdirSync(DEMO_DIR)
    .reduce((acc, f) => acc + fs.statSync(path.join(DEMO_DIR, f)).size, 0);
  assert.ok(totalBytes < 3 * 1024 * 1024, `Bundle too large: ${totalBytes}`);
});
