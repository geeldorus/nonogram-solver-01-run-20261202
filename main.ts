// Nonogram solver: belief propagation over row/column run-length factors,
// finished by exact line-solving search guided by the BP beliefs.
// Deterministic: seeded randomness only, work budgets instead of the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
function clueOf(bits) {
  const o = []; let r = 0;
  for (const b of bits) { if (b) r++; else if (r) { o.push(r); r = 0; } }
  if (r) o.push(r);
  return o;
}
function isSolution(p, g) {
  for (let y = 0; y < p.height; y++)
    if (clueOf(g.subarray(y * p.width, (y + 1) * p.width)).join() !== p.rows[y].join()) return false;
  for (let x = 0; x < p.width; x++) {
    const c = []; for (let y = 0; y < p.height; y++) c.push(g[y * p.width + x]);
    if (clueOf(c).join() !== p.cols[x].join()) return false;
  }
  return true;
}
// Automaton for one clue: states are "j blocks done, previous empty" (S0),
// "j blocks done, previous filled" (S2) and "inside block j, t cells placed".
function automaton(clue) {
  const k = clue.length, S0 = j => j, S2 = j => k + 1 + j;
  const empty = [], fill = [];
  for (let j = 0; j <= k; j++) { empty.push(S0(j)); fill.push(-1); }
  for (let j = 0; j <= k; j++) { empty.push(S0(j)); fill.push(-1); }
  const inside = {};
  for (let j = 0; j < k; j++) for (let t = 1; t < clue[j]; t++) {
    inside[j + ',' + t] = empty.length; empty.push(-1); fill.push(-1);
  }
  for (let j = 0; j < k; j++) {
    fill[S0(j)] = clue[j] === 1 ? S2(j + 1) : inside[j + ',1'];
    for (let t = 1; t < clue[j]; t++)
      fill[inside[j + ',' + t]] = t + 1 === clue[j] ? S2(j + 1) : inside[j + ',' + (t + 1)];
  }
  return { empty: Int16Array.from(empty), fill: Int16Array.from(fill), S: empty.length,
           accept: [S0(k), S2(k)], start: S0(0) };
}
// Exact marginals P(cell filled) for one line under independent cell log-odds u,
// by forward-backward over the clue automaton.
function lineMarginals(auto, u, alpha, beta, out) {
  const L = u.length, S = auto.S, empty = auto.empty, fill = auto.fill;
  alpha.fill(0, 0, (L + 1) * S); beta.fill(0, 0, (L + 1) * S);
  alpha[auto.start] = 1;
  for (let pos = 0; pos < L; pos++) {
    const w = Math.exp(u[pos] < -30 ? -30 : u[pos] > 30 ? 30 : u[pos]);
    let sum = 0; const base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (!a) continue;
      if (empty[s] >= 0) alpha[nb + empty[s]] += a;
      if (fill[s] >= 0) alpha[nb + fill[s]] += a * w;
    }
    for (let s = 0; s < S; s++) sum += alpha[nb + s];
    if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) alpha[nb + s] *= inv; }
  }
  for (const s of auto.accept) beta[L * S + s] = 1;
  for (let pos = L - 1; pos >= 0; pos--) {
    const w = Math.exp(u[pos] < -30 ? -30 : u[pos] > 30 ? 30 : u[pos]);
    let sum = 0; const base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (empty[s] >= 0) v += beta[nb + empty[s]];
      if (fill[s] >= 0) v += w * beta[nb + fill[s]];
      beta[base + s] = v; sum += v;
    }
    if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) beta[base + s] *= inv; }
  }
  for (let pos = 0; pos < L; pos++) {
    const w = Math.exp(u[pos] < -30 ? -30 : u[pos] > 30 ? 30 : u[pos]);
    let pf = 0, pe = 0; const base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (!a) continue;
      if (empty[s] >= 0) pe += a * beta[nb + empty[s]];
      if (fill[s] >= 0) pf += a * w * beta[nb + fill[s]];
    }
    out[pos] = pf / (pf + pe || 1);
  }
}
// Belief propagation: a = row-factor message to cell, b = column-factor message.
class BP {
  constructor(p) {
    this.p = p; this.W = p.width; this.H = p.height; this.N = this.W * this.H;
    this.rowAuto = p.rows.map(automaton); this.colAuto = p.cols.map(automaton);
    const maxS = Math.max(...this.rowAuto.map(a => a.S), ...this.colAuto.map(a => a.S));
    const maxL = Math.max(this.W, this.H);
    this.alpha = new Float64Array((maxL + 1) * maxS);
    this.beta = new Float64Array((maxL + 1) * maxS);
    this.u = new Float64Array(maxL); this.m = new Float64Array(maxL);
    let filled = 0; for (const row of p.rows) for (const v of row) filled += v;
    const dens = Math.min(0.99, Math.max(0.01, filled / this.N));
    this.prior = Math.log(dens / (1 - dens));
    this.priorArr = new Float64Array(this.N).fill(this.prior);
    this.a = new Float64Array(this.N); this.b = new Float64Array(this.N);
  }
  beliefs() {
    const o = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) o[i] = this.priorArr[i] + this.a[i] + this.b[i];
    return o;
  }
  grid() {
    const g = new Uint8Array(this.N), bel = this.beliefs();
    for (let i = 0; i < this.N; i++) g[i] = bel[i] > 0 ? 1 : 0;
    return g;
  }
  run(iters, opts = {}) {
    const damp = opts.damp ?? 0.5, reinforce = opts.reinforce ?? 0;
    const clampMsg = opts.clampMsg ?? 20, temp = opts.temp ?? 1;
    const clamp = v => v < -clampMsg ? -clampMsg : v > clampMsg ? clampMsg : v;
    const { W, H } = this;
    cost.units += iters * this.N / 4000;
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          this.u[x] = temp * (this.priorArr[i] + this.b[i] +
            (reinforce ? reinforce * (this.a[i] + this.b[i]) : 0));
        }
        lineMarginals(this.rowAuto[y], this.u.subarray(0, W), this.alpha, this.beta, this.m);
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const mm = Math.min(1 - 1e-12, Math.max(1e-12, this.m[x]));
          const msg = clamp(Math.log(mm / (1 - mm)) / temp - this.u[x] / temp);
          this.a[i] = damp * this.a[i] + (1 - damp) * msg;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          this.u[y] = temp * (this.priorArr[i] + this.a[i] +
            (reinforce ? reinforce * (this.a[i] + this.b[i]) : 0));
        }
        lineMarginals(this.colAuto[x], this.u.subarray(0, H), this.alpha, this.beta, this.m);
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          const mm = Math.min(1 - 1e-12, Math.max(1e-12, this.m[y]));
          const msg = clamp(Math.log(mm / (1 - mm)) / temp - this.u[y] / temp);
          this.b[i] = damp * this.b[i] + (1 - damp) * msg;
        }
      }
    }
  }
}
// Global deterministic work account (roughly: one unit = one BP sweep of a
// 4000-cell puzzle). Caps the portfolio so the whole set stays in the wall.
const cost = { units: 0 };

// Exact line solving by placement DP: G[j][s] = first j blocks fit in [0,s)
// ready to place the next at s; H[j][s] = blocks j.. fit in [s,L) ready at s.
// A cell is forced when every placement covering / avoiding it agrees.
// line cells: 0 unknown, 1 filled, 2 empty. Returns false on contradiction.
function solveLineFast(clue, line, out, sc) {
  const L = line.length, k = clue.length, Wd = L + 2;
  const G = sc.G, H = sc.H, prefF = sc.prefF, prefE = sc.prefE, diff = sc.diff;
  G.fill(0, 0, (k + 1) * Wd); H.fill(0, 0, (k + 1) * Wd);
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === 1 ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === 2 ? 1 : 0);
  }
  G[0] = 1;
  for (let j = 0; j <= k; j++) {
    for (let s = 0; s <= L + 1; s++) {
      if (j === 0 && s === 0) continue;
      let v = 0;
      if (s >= 1 && s - 1 < L && line[s - 1] !== 1 && G[j * Wd + s - 1]) v = 1;
      if (!v && j >= 1) {
        const t = s - 1 - clue[j - 1];
        if (t >= 0 && (s - 1 >= L || line[s - 1] !== 1) &&
            prefE[s - 1] - prefE[t] === 0 && G[(j - 1) * Wd + t]) v = 1;
      }
      if (j === 0 && s === L + 1) v = prefF[L] === 0 ? 1 : 0;
      G[j * Wd + s] = v;
    }
  }
  for (let j = k; j >= 0; j--) {
    for (let s = L + 1; s >= 0; s--) {
      let v = 0;
      if (j === k) v = (s > L || prefF[L] - prefF[s] === 0) ? 1 : 0;
      else if (s <= L) {
        if (line[s] !== 1 && H[j * Wd + s + 1]) v = 1;
        else {
          const e = s + clue[j];
          if (e <= L && prefE[e] - prefE[s] === 0 &&
              (e === L || line[e] !== 1) && H[(j + 1) * Wd + e + 1]) v = 1;
        }
      }
      H[j * Wd + s] = v;
    }
  }
  if (!H[0]) return false;
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let t = 0; t + b <= L; t++) {
      const e = t + b;
      if (G[j * Wd + t] && prefE[e] - prefE[t] === 0 &&
          (e === L || line[e] !== 1) && H[(j + 1) * Wd + e + 1]) { diff[t]++; diff[e]--; }
    }
  }
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += diff[i];
    const canF = run > 0 && line[i] !== 2;
    let canE = 0;
    if (line[i] !== 1)
      for (let j = 0; j <= k; j++) if (G[j * Wd + i + 1] && H[j * Wd + i + 1]) { canE = 1; break; }
    if (!canF && !canE) return false;
    out[i] = canF && canE ? 0 : canF ? 1 : 2;
  }
  return true;
}
// Depth-first search over line-solving propagation. Branching picks the most
// uncertain cell of the line with fewest unknowns; values follow the beliefs.
class Exact {
  constructor(p) {
    this.p = p; this.W = p.width; this.H = p.height; this.work = 0;
    const maxL = Math.max(this.W, this.H);
    const maxK = Math.max(1, ...p.rows.map(c => c.length), ...p.cols.map(c => c.length));
    this.sc = { G: new Uint8Array((maxK + 1) * (maxL + 2)),
                H: new Uint8Array((maxK + 1) * (maxL + 2)),
                prefF: new Int32Array(maxL + 1), prefE: new Int32Array(maxL + 1),
                diff: new Int32Array(maxL + 1) };
  }
  propagate(grid, dirtyR, dirtyC) {
    const { W, H } = this;
    const line = new Int8Array(Math.max(W, H)), out = new Int8Array(Math.max(W, H));
    const queueR = dirtyR ? [...dirtyR] : Array.from({ length: H }, (_, i) => i);
    const queueC = dirtyC ? [...dirtyC] : Array.from({ length: W }, (_, i) => i);
    const inR = new Uint8Array(H), inC = new Uint8Array(W);
    queueR.forEach(y => inR[y] = 1); queueC.forEach(x => inC[x] = 1);
    while (queueR.length || queueC.length) {
      while (queueR.length) {
        const y = queueR.pop(); inR[y] = 0; this.work++;
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        if (!solveLineFast(this.p.rows[y], line.subarray(0, W), out, this.sc)) return false;
        for (let x = 0; x < W; x++)
          if (out[x] !== line[x]) { grid[y * W + x] = out[x]; if (!inC[x]) { queueC.push(x); inC[x] = 1; } }
      }
      while (queueC.length) {
        const x = queueC.pop(); inC[x] = 0; this.work++;
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        if (!solveLineFast(this.p.cols[x], line.subarray(0, H), out, this.sc)) return false;
        for (let y = 0; y < H; y++)
          if (out[y] !== line[y]) { grid[y * W + x] = out[y]; if (!inR[y]) { queueR.push(y); inR[y] = 1; } }
      }
    }
    return true;
  }
  search(start, beliefs, budget) {
    this.work = 0; this.exhausted = false;
    const { W, H } = this;
    const dfs = (grid, dr, dc) => {
      if (this.work > budget) { this.exhausted = true; return null; }
      if (!this.propagate(grid, dr, dc)) return null;
      const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
        if (!grid[y * W + x]) { rowUnk[y]++; colUnk[x]++; }
      let bestLine = -1, bestIsRow = true, bestCount = Infinity;
      for (let y = 0; y < H; y++)
        if (rowUnk[y] > 0 && rowUnk[y] < bestCount) { bestCount = rowUnk[y]; bestLine = y; bestIsRow = true; }
      for (let x = 0; x < W; x++)
        if (colUnk[x] > 0 && colUnk[x] < bestCount) { bestCount = colUnk[x]; bestLine = x; bestIsRow = false; }
      if (bestLine < 0) {
        const g = new Uint8Array(W * H);
        for (let i = 0; i < g.length; i++) g[i] = grid[i] === 1 ? 1 : 0;
        return isSolution(this.p, g) ? g : null;
      }
      const cells = [];
      if (bestIsRow) for (let x = 0; x < W; x++) { const i = bestLine * W + x; if (!grid[i]) cells.push(i); }
      else for (let y = 0; y < H; y++) { const i = y * W + bestLine; if (!grid[i]) cells.push(i); }
      let best = cells[0], bv = Infinity;
      for (const c of cells) { const v = Math.abs(beliefs[c]); if (v < bv) { bv = v; best = c; } }
      const order = beliefs[best] < 0 ? [2, 1] : [1, 2];
      for (const v of order) {
        const g2 = grid.slice(); g2[best] = v;
        const r = dfs(g2, [(best / W) | 0], [best % W]);
        if (r) return r;
        if (this.exhausted) return null;
      }
      return null;
    };
    const result = dfs(start.slice(), null, null);
    cost.units += this.work / 270;
    return result;
  }
}
// Fix cells whose |belief| exceeds a threshold, then exact-search the rest.
function exactTry(p, beliefs, thresholds, budget) {
  const ex = new Exact(p);
  for (const T of thresholds) {
    const start = new Int8Array(p.width * p.height);
    for (let i = 0; i < start.length; i++)
      start[i] = beliefs[i] > T ? 1 : beliefs[i] < -T ? 2 : 0;
    const s = ex.search(start, beliefs, budget);
    if (s) return s;
  }
  return null;
}
function phase1(p) {
  const bp = new BP(p);
  for (let chunk = 0; chunk < 4; chunk++) {
    bp.run(25, { damp: 0.5 });
    const s = exactTry(p, bp.beliefs(), [2, 1], 6000);
    if (s) return { solved: s, fallback: bp.grid() };
  }
  return { solved: null, fallback: bp.grid() };
}
// Portfolio for puzzles phase 1 leaves unsolved: varied BP regimes, each
// followed by the same exact finish. Round-robin across unsolved puzzles.
const ATTEMPTS = [
  p => { const bp = new BP(p); bp.run(100, { damp: 0.5, clampMsg: 2 }); return bp; },
  p => { const bp = new BP(p); bp.run(100, { damp: 0.5, clampMsg: 3 }); return bp; },
  p => { const bp = new BP(p); bp.run(100, { damp: 0.5, clampMsg: 5 }); return bp; },
  p => { const bp = new BP(p); bp.run(100, { damp: 0.5, temp: 0.5 }); return bp; },
  p => noiseBP(p, 11, 2, 75, {}),
  p => noiseBP(p, 22, 3, 75, {}),
  p => noiseBP(p, 33, 2, 75, {}),
  p => { const bp = new BP(p); bp.run(50, { damp: 0.5 });
         for (const r of [0.02, 0.05, 0.1, 0.2]) bp.run(25, { damp: 0.5, reinforce: r });
         return bp; },
  p => noiseBP(p, 44, 2, 100, { clampMsg: 2 }),
  p => { const bp = new BP(p); bp.run(100, { damp: 0 }); return bp; },
];
function noiseBP(p, seed, amount, iters, opts) {
  const bp = new BP(p), rand = rng(seed);
  for (let i = 0; i < bp.N; i++) bp.priorArr[i] = bp.prior + (rand() - 0.5) * amount;
  bp.run(iters, { damp: 0.5, ...opts });
  return bp;
}
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = l => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height,
           rows: lines.slice(1, 1 + height).map(clue),
           cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map(id => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
const answers = puzzles.map(p => phase1(p));
for (let a = 0; a < ATTEMPTS.length; a++) {
  for (let i = 0; i < puzzles.length; i++) {
    if (answers[i].solved) continue;
    const est = 100 * puzzles[i].width * puzzles[i].height / 4000 + 55;
    if (cost.units + est > 2000) continue;
    const bp = ATTEMPTS[a](puzzles[i]);
    const s = exactTry(puzzles[i], bp.beliefs(), [2, 3, 1], 5000);
    if (s) answers[i].solved = s;
  }
}
ids.forEach((id, i) => {
  const p = puzzles[i], g = answers[i].solved ?? answers[i].fallback;
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += g[y * p.width + x] ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
});
