#!/usr/bin/env node
/**
 * Runtime smoke test for the compiled wasm32-unknown-unknown C-ABI binary.
 *
 * Usage:
 *   node scripts/wasm-smoke.mjs [path/to/reserving_kernels.wasm]
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import zlib from "node:zlib";

const wasmPath =
  process.argv[2] ?? "target/wasm32-unknown-unknown/release/reserving_kernels.wasm";

const bytes = fs.readFileSync(wasmPath);
const gzipBytes = zlib.gzipSync(bytes, { level: 9 }).length;

const { instance } = await WebAssembly.instantiate(bytes);
const e = instance.exports;

const requiredExports = [
  "memory",
  "rk_n_max",
  "rk_tri_ptr",
  "rk_tri_stride",
  "rk_prem_ptr",
  "rk_ldf_ptr",
  "rk_cdf_ptr",
  "rk_ult_ptr",
  "rk_res_ptr",
  "rk_exp_ptr",
  "rk_se_ptr",
  "rk_sig_ptr",
  "rk_int_ptr",
  "rk_slp_ptr",
  "rk_ldf_volume_weighted",
  "rk_ldf_simple_average",
  "rk_ldf_ex_hi_lo",
  "rk_ldf_volume_weighted_last_n",
  "rk_ldf_simple_average_last_n",
  "rk_cdf_compute",
  "rk_chain_ladder",
  "rk_bf",
  "rk_bf_expected_from_premium",
  "rk_cape_cod_elr",
  "rk_cape_cod",
  "rk_brosius",
  "rk_mack",
  "rk_mack_total_reserve",
];

for (const name of requiredExports) {
  assert.ok(name in e, `Missing WASM export: ${name}`);
}

const f64View = (ptr, len) => new Float64Array(e.memory.buffer, ptr, len);
const assertClose = (actual, expected, tol, label) => {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol,
    `${label}: expected ${expected} ± ${tol}, got ${actual}`,
  );
};

const nMax = e.rk_n_max();
const stride = e.rk_tri_stride();
assert.ok(nMax >= 4 && stride === nMax, `Unexpected n_max=${nMax}, stride=${stride}`);

// Write Quick Start 4x4 upper triangle into static TRI buffer.
const n = 4;
const rows = [
  [100.0, 160.0, 195.0, 205.0],
  [120.0, 190.0, 232.0, Number.NaN],
  [135.0, 218.0, Number.NaN, Number.NaN],
  [150.0, Number.NaN, Number.NaN, Number.NaN],
];
const tri = f64View(e.rk_tri_ptr(), nMax * stride);
tri.fill(Number.NaN);
for (let i = 0; i < n; i++) {
  for (let j = 0; j < n; j++) {
    tri[i * stride + j] = rows[i][j];
  }
}

const prem = f64View(e.rk_prem_ptr(), nMax);
prem.set([300.0, 340.0, 380.0, 420.0]);

// 1. Volume-weighted LDFs & CDFs
assert.equal(e.rk_ldf_volume_weighted(n), n - 1);
const ldfs = f64View(e.rk_ldf_ptr(), n - 1);
assertClose(ldfs[0], 568.0 / 355.0, 1e-12, "LDF[0]");
assertClose(ldfs[1], 427.0 / 350.0, 1e-12, "LDF[1]");
assertClose(ldfs[2], 205.0 / 195.0, 1e-12, "LDF[2]");

assert.equal(e.rk_cdf_compute(n, 1.0), n);
const cdfs = f64View(e.rk_cdf_ptr(), n);
assertClose(cdfs[3], 1.0, 1e-12, "CDF[3]");
assertClose(cdfs[0], ldfs[0] * ldfs[1] * ldfs[2], 1e-12, "CDF[0]");

// 2. Chain Ladder
assert.equal(e.rk_chain_ladder(n, 1.0), n);
const clUlt = Array.from(f64View(e.rk_ult_ptr(), n));
const clRes = Array.from(f64View(e.rk_res_ptr(), n));
assertClose(clUlt[0], 205.0, 1e-12, "CL ult[0]");
assertClose(clRes[0], 0.0, 1e-12, "CL res[0]");
const clTotalReserve = clRes.reduce((a, b) => a + b, 0);
assertClose(clTotalReserve, 231.311795, 1e-5, "CL total reserve");

// 3. Bornhuetter-Ferguson
assert.equal(e.rk_bf_expected_from_premium(n, 0.7), n);
assert.equal(e.rk_bf(n, 1.0), n);
const bfRes = Array.from(f64View(e.rk_res_ptr(), n));
assertClose(bfRes[0], 0.0, 1e-12, "BF res[0]");
assert.ok(bfRes.slice(1).every((v) => Number.isFinite(v) && v > 0), "BF reserves positive");

// 4. Cape Cod
const ccElrStandalone = e.rk_cape_cod_elr(n, 1.0);
const ccElr = e.rk_cape_cod(n, 1.0);
assertClose(ccElr, ccElrStandalone, 1e-12, "Cape Cod ELR parity");
assert.ok(ccElr > 0 && ccElr < 2.0, `Cape Cod ELR out of range: ${ccElr}`);

// 5. Brosius
assert.equal(e.rk_brosius(n, 1.0), n);
const broRes = Array.from(f64View(e.rk_res_ptr(), n));
const broInt = Array.from(f64View(e.rk_int_ptr(), n - 1));
const broSlp = Array.from(f64View(e.rk_slp_ptr(), n - 1));
assert.ok(broRes.every((v) => Number.isFinite(v)), "Brosius reserves finite");
assert.ok(broInt.every((v) => Number.isFinite(v)), "Brosius intercepts finite");
assert.ok(broSlp.every((v) => Number.isFinite(v)), "Brosius slopes finite");

// 6. Mack (cross-checked against Chain Ladder total reserve and independent reference SE)
const mackSe = e.rk_mack(n, 1.0);
const mackTotalReserve = e.rk_mack_total_reserve(n);
const mackSeByOrigin = Array.from(f64View(e.rk_se_ptr(), n));
const mackSigmaSq = Array.from(f64View(e.rk_sig_ptr(), n - 1));
assertClose(mackTotalReserve, clTotalReserve, 1e-9, "Mack vs CL total reserve");
assertClose(mackSe, 3.408110, 1e-5, "Mack total SE");
assertClose(mackSeByOrigin[0], 0.0, 1e-12, "Mack SE[0]");
assert.ok(mackSeByOrigin.slice(1).every((v) => Number.isFinite(v) && v > 0), "Mack origin SEs positive");
assert.ok(mackSigmaSq.every((v) => Number.isFinite(v) && v >= 0), "Mack sigma_sq non-negative");

// 7. Invalid tail rejection
assert.equal(e.rk_chain_ladder(n, 0.5), 0, "Invalid tail (< 1.0) should return 0");
assert.ok(Number.isNaN(e.rk_mack(n, Number.NaN)), "NaN tail should return NaN");

// 8. Status convention: rk_ldf_* return the LDF count (0 is valid for n = 1)
//    or -1 on invalid n; n > rk_n_max() is rejected, never truncated.
const RK_STATUS_ERR = -1;
const ldfExports = [
  (m) => e.rk_ldf_volume_weighted(m),
  (m) => e.rk_ldf_simple_average(m),
  (m) => e.rk_ldf_ex_hi_lo(m),
  (m) => e.rk_ldf_volume_weighted_last_n(m, 3),
  (m) => e.rk_ldf_simple_average_last_n(m, 3),
];
for (const call of ldfExports) {
  assert.equal(call(n), n - 1, "LDF count for valid n");
  assert.equal(call(1), 0, "n = 1 yields zero LDFs (success, not error)");
  assert.equal(call(0), RK_STATUS_ERR, "n = 0 must return the error status");
  assert.equal(call(nMax + 1), RK_STATUS_ERR, "n > n_max must return the error status");
  assert.ok(Number.isNaN(f64View(e.rk_ldf_ptr(), 1)[0]), "LDF buffer cleared on error");
}
assert.equal(e.rk_cdf_compute(nMax + 1, 1.0), 0, "rk_cdf_compute rejects n > n_max");
assert.equal(e.rk_chain_ladder(nMax + 1, 1.0), 0, "rk_chain_ladder rejects n > n_max");
assert.ok(Number.isNaN(f64View(e.rk_ult_ptr(), 1)[0]), "ULT buffer cleared on n > n_max");
assert.equal(e.rk_bf(nMax + 1, 1.0), 0, "rk_bf rejects n > n_max");
assert.equal(e.rk_bf_expected_from_premium(nMax + 1, 0.7), 0, "BF expected rejects n > n_max");
assert.equal(e.rk_brosius(nMax + 1, 1.0), 0, "rk_brosius rejects n > n_max");
assert.ok(Number.isNaN(e.rk_cape_cod_elr(nMax + 1, 1.0)), "Cape Cod ELR rejects n > n_max");
assert.ok(Number.isNaN(e.rk_cape_cod(nMax + 1, 1.0)), "Cape Cod rejects n > n_max");
assert.ok(Number.isNaN(e.rk_mack(nMax + 1, 1.0)), "Mack rejects n > n_max");

console.log(
  `WASM smoke test passed (${wasmPath}: ${bytes.length.toLocaleString()} bytes raw, ${gzipBytes.toLocaleString()} bytes gzip)`,
);
console.log(
  `  Mack total reserve = ${mackTotalReserve.toFixed(2)}, SE = ${mackSe.toFixed(2)}, Cape Cod ELR = ${(ccElr * 100).toFixed(2)}%`,
);
