// The code from the world models 105 post: the 103 and 104 models fitted to a real
// office, hourly, from static/data/office-hourly.csv (made by tools/office_export.sh).
// Run from the repo root with Node 23 or newer:
//
//     node --no-warnings tools/office_fit.ts
//
// Writes static/data/office-months.csv, office-morning.csv and office-days.csv.
// Then run tools/office_charts.py to draw them.
import { readFileSync, writeFileSync } from "node:fs";

// seeded PRNG so the numbers in the post are reproducible
let seed = 20261130;
function rand(): number {
  seed = (seed + 0x6D2B79F5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

// ---- the log ---------------------------------------------------------------------
type Hour = { time: Date; day: string; hour: number; roomTemp: number; outsideTemp: number; door: number | null };
type Transition = { state: Hour; nextState: Hour };

const london = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/London", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hourCycle: "h23" });
function local(time: Date) {
  const p = Object.fromEntries(london.formatToParts(time).map(x => [x.type, x.value]));
  return { day: `${p.year}-${p.month}-${p.day}`, hour: +p.hour };
}

const hours: Hour[] = [];
for (const line of readFileSync("static/data/office-hourly.csv", "utf8").trim().split("\n").slice(1)) {
  const [t, room, , outside, , door] = line.split(",");
  if (!room || !outside) continue;
  const time = new Date(t.replace("Z", ":00Z"));
  hours.push({ time, ...local(time), roomTemp: +room, outsideTemp: +outside, door: door === "" ? null : +door });
}

// one episode per local day, broken wherever an hour is missing
const days: { day: string; steps: Transition[] }[] = [];
for (let i = 0; i + 1 < hours.length; i++) {
  const a = hours[i], b = hours[i + 1];
  if (b.time.getTime() - a.time.getTime() !== 3600e3 || a.day !== b.day) continue;
  const last = days[days.length - 1];
  if (last && last.day === a.day && last.steps[last.steps.length - 1].nextState === a) last.steps.push({ state: a, nextState: b });
  else days.push({ day: a.day, steps: [{ state: a, nextState: b }] });
}
const episodes = days.filter(d => d.steps.length >= 20);
const between = (lo: string, hi: string) => episodes.filter(d => d.day >= lo && d.day < hi);
const PERIODS: [string, string, string][] = [
  ["Apr to Aug (fitted)", "2026-04-17", "2026-09-04"],
  ["flood", "2026-09-04", "2026-09-21"],
  ["drying", "2026-09-24", "2026-10-07"],
  ["October", "2026-10-07", "2026-11-04"],
];
const summer = between(PERIODS[0][1], PERIODS[0][2]);
console.log("hours:", hours.length, " day episodes:", episodes.length, " summer:", summer.length, "days,", summer.flat().reduce((a, d) => a + d.steps.length, 0), "transitions");
const doorRuns: string[] = [];
for (let i = 1; i < hours.length; i++) if (hours[i].door !== null && hours[i - 1].door !== null && hours[i].door !== hours[i - 1].door) doorRuns.push(`${hours[i].time.toISOString().slice(0, 13)} ${hours[i].door ? "open" : "shut"}`);
console.log("door changes (hourly):", doorRuns.length, doorRuns.slice(-6).join(", "));

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const rms = (v: number[]) => Math.sqrt(mean(v.map(x => x * x)));

// ---- the morning -------------------------------------------------------------------
const changeByHour = (ds: typeof episodes) => {
  const b: number[][] = Array.from({ length: 24 }, () => []);
  for (const d of ds) for (const t of d.steps) b[t.state.hour].push(t.nextState.roomTemp - t.state.roomTemp);
  return b.map(mean);
};
const summerChange = changeByHour(summer), octoberChange = changeByHour(between(...PERIODS[3].slice(1) as [string, string]));
console.log("mean change by local hour, summer: ", summerChange.map(v => v.toFixed(2)).join(" "));
console.log("mean change by local hour, October:", octoberChange.map(v => v.toFixed(2)).join(" "));

// ---- 103's model, with no heater column ----------------------------------------------
// Inputs centred and scaled as in 104: room minus 21, outside minus 14, both over five.
function inputs(state: Hour) {
  return { room: (state.roomTemp - 21) / 5, outside: (state.outsideTemp - 14) / 5 };
}

type Weights3 = { room: number; outside: number; bias: number };
function train3(log: Transition[], epochs: number, lr: number) {
  const w: Weights3 = { room: 0, outside: 0, bias: 0 };
  for (let epoch = 0; epoch < epochs; epoch++) {
    const g: Weights3 = { room: 0, outside: 0, bias: 0 };
    for (const t of log) {
      const f = inputs(t.state);
      const err = w.room * f.room + w.outside * f.outside + w.bias - (t.nextState.roomTemp - t.state.roomTemp);
      g.room += err * f.room; g.outside += err * f.outside; g.bias += err;
    }
    w.room -= lr * g.room / log.length; w.outside -= lr * g.outside / log.length; w.bias -= lr * g.bias / log.length;
  }
  return w;
}
const three = train3(summer.flatMap(d => d.steps), 3000, 0.3);
const predict3 = (s: Hour) => { const f = inputs(s); return s.roomTemp + three.room * f.room + three.outside * f.outside + three.bias; };
console.log("three weights:", JSON.stringify(Object.fromEntries(Object.entries(three).map(([k, v]) => [k, +v.toFixed(3)]))),
  " leak per hour", (three.outside / 5).toFixed(4));

// ---- a timetable model -----------------------------------------------------------------
// Room and outside plus one bias for every local hour, by least squares. It is the
// fair comparison: the heat arrives on a timetable, and this model is handed it.
// Episodes end at local midnight, so no transition starts at 23:00 and it gets no bias.
function solve(A: number[][], b: number[]) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
const clockFeatures = (s: Hour) => { const f = inputs(s); return [f.room, f.outside, ...Array.from({ length: 23 }, (_, h) => h === s.hour ? 1 : 0)]; };
const clock = (() => {
  const A = Array.from({ length: 25 }, () => Array(25).fill(0)), b = Array(25).fill(0);
  for (const d of summer) for (const t of d.steps) {
    const x = clockFeatures(t.state), y = t.nextState.roomTemp - t.state.roomTemp;
    for (let i = 0; i < 25; i++) { b[i] += x[i] * y; for (let j = 0; j < 25; j++) A[i][j] += x[i] * x[j]; }
  }
  return solve(A, b);
})();
const predictClock = (s: Hour) => s.roomTemp + clockFeatures(s).reduce((a, v, i) => a + v * clock[i], 0);

// ---- 104's model, with no heater column --------------------------------------------------
type Weights = {
  // act: change in room temperature = base + field * extra
  room: number; outside: number; bias: number;
  fieldRoom: number; fieldOutside: number; fieldBias: number;
  // observe: next field = tanh(a weighted sum of the field and what just happened)
  uField: number; uRoom: number; uOutside: number; uChange: number; uBias: number;
};
const keys = Object.keys({
  room: 0, outside: 0, bias: 0, fieldRoom: 0, fieldOutside: 0, fieldBias: 0,
  uField: 0, uRoom: 0, uOutside: 0, uChange: 0, uBias: 0,
} satisfies Weights) as (keyof Weights)[];

class WorldModel {
  #field = 0;              // s_t lives here, and nowhere in the logs
  w: Weights;
  constructor(w: Weights) { this.w = w; }

  reset() { this.#field = 0; }
  get field() { return this.#field; }

  act(state: Hour): number {
    const f = inputs(state), w = this.w;
    const base = w.room * f.room + w.outside * f.outside + w.bias;
    const extra = w.fieldRoom * f.room + w.fieldOutside * f.outside + w.fieldBias;
    return state.roomTemp + base + this.#field * extra;
  }

  observe(state: Hour, nextState: Hour) {
    const f = inputs(state), w = this.w;
    const change = nextState.roomTemp - state.roomTemp;
    this.#field = Math.tanh(w.uField * this.#field + w.uRoom * f.room + w.uOutside * f.outside + w.uChange * change + w.uBias);
  }
}

function train(log: Transition[][], epochs: number, lr: number) {
  const w = {} as Weights;
  for (const k of keys) w[k] = k.startsWith("u") ? (rand() - 0.5) * 0.2 : 0;
  const losses: number[] = [];
  const n = log.flat().length;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const g = {} as Weights;
    for (const k of keys) g[k] = 0;
    let loss = 0;
    for (const episode of log) {
      // forwards through the day, remembering what the field was at every hour
      const steps: { f: ReturnType<typeof inputs>; change: number; field: number; extra: number; err: number; next: number }[] = [];
      let field = 0;
      for (const t of episode) {
        const f = inputs(t.state);
        const change = t.nextState.roomTemp - t.state.roomTemp;
        const base = w.room * f.room + w.outside * f.outside + w.bias;
        const extra = w.fieldRoom * f.room + w.fieldOutside * f.outside + w.fieldBias;
        const err = base + field * extra - change;
        loss += err * err;
        const next = Math.tanh(w.uField * field + w.uRoom * f.room + w.uOutside * f.outside + w.uChange * change + w.uBias);
        steps.push({ f, change, field, extra, err, next });
        field = next;
      }
      // backwards through the day: how much did each hour's field matter to everything after it?
      let dField = 0;
      for (let i = steps.length - 1; i >= 0; i--) {
        const s = steps[i];
        const dPre = dField * (1 - s.next * s.next);
        g.uField += dPre * s.field; g.uRoom += dPre * s.f.room; g.uOutside += dPre * s.f.outside;
        g.uChange += dPre * s.change; g.uBias += dPre;
        g.room += s.err * s.f.room; g.outside += s.err * s.f.outside; g.bias += s.err;
        g.fieldRoom += s.err * s.field * s.f.room; g.fieldOutside += s.err * s.field * s.f.outside; g.fieldBias += s.err * s.field;
        dField = s.err * s.extra + dPre * w.uField;
      }
    }
    for (const k of keys) w[k] -= lr * g[k] / n;
    losses.push(loss / n);
  }
  return { w, losses };
}

let t0 = Date.now();
const latent = train(summer.map(d => d.steps), 3000, 0.3);
console.log("latent model:", JSON.stringify(Object.fromEntries(keys.map(k => [k, +latent.w[k].toFixed(3)]))),
  "loss", latent.losses[latent.losses.length - 1].toFixed(4), "in", Date.now() - t0, "ms");

// run a model through a day one hour at a time, the way a thermostat would
function runDay(steps: Transition[]) {
  const m = new WorldModel(latent.w); m.reset();
  return steps.map(t => {
    const field = m.field, latentNext = m.act(t.state);
    m.observe(t.state, t.nextState);
    return { t, field, latentNext, threeNext: predict3(t.state), clockNext: predictClock(t.state) };
  });
}

// ---- one hour ahead, by period -------------------------------------------------------------
console.log("one hour ahead, rms error in degrees:");
console.log("  period            hours  same-as-now  three-weight       timetable  latent");
for (const [name, lo, hi] of PERIODS) {
  const r = between(lo, hi).flatMap(d => runDay(d.steps));
  const e = (k: "latentNext" | "threeNext" | "clockNext") => rms(r.map(x => x[k] - x.t.nextState.roomTemp)).toFixed(3);
  console.log(`  ${name.padEnd(17)} ${String(r.length).padStart(5)}  ${rms(r.map(x => x.t.state.roomTemp - x.t.nextState.roomTemp)).toFixed(3).padStart(11)}  ${e("threeNext").padStart(12)}  ${e("clockNext").padStart(14)}  ${e("latentNext").padStart(6)}`);
}

// ---- what the field turned into --------------------------------------------------------------
const morning: string[] = [];
const fieldHour = (ds: typeof episodes) => {
  const f: number[][] = Array.from({ length: 24 }, () => []), el: number[][] = Array.from({ length: 24 }, () => []), ep: number[][] = Array.from({ length: 24 }, () => []);
  for (const d of ds) for (const x of runDay(d.steps)) {
    f[x.t.state.hour].push(x.field);
    el[x.t.state.hour].push(x.latentNext - x.t.nextState.roomTemp);
    ep[x.t.state.hour].push(x.t.state.roomTemp - x.t.nextState.roomTemp);
  }
  return { field: f.map(mean), latent: el.map(rms), same: ep.map(rms) };
};
const fs = fieldHour(summer), fo = fieldHour(between(...PERIODS[3].slice(1) as [string, string]));
console.log("field by local hour, summer: ", fs.field.map(v => v.toFixed(2)).join(" "));
console.log("field by local hour, October:", fo.field.map(v => v.toFixed(2)).join(" "));
console.log("06-12 error, summer  latent", fs.latent.slice(6, 13).map(v => v.toFixed(2)).join(" "), "| same-as-now", fs.same.slice(6, 13).map(v => v.toFixed(2)).join(" "));
console.log("06-12 error, October latent", fo.latent.slice(6, 13).map(v => v.toFixed(2)).join(" "), "| same-as-now", fo.same.slice(6, 13).map(v => v.toFixed(2)).join(" "));
for (let h = 0; h < 24; h++) morning.push([h, summerChange[h], octoberChange[h], fs.field[h], fo.field[h], fs.latent[h], fs.same[h], fo.latent[h], fo.same[h]].map((v, i) => i ? v.toFixed(3) : String(v)).join(","));

// and the door, which the model was never told about
{
  const open: number[] = [], shut: number[] = [];
  for (const d of episodes) for (const x of runDay(d.steps)) if (x.t.state.door !== null) (x.t.state.door ? open : shut).push(x.field);
  console.log("field with the door open", mean(open).toFixed(3), `(${open.length} hours)`, " shut", mean(shut).toFixed(3), `(${shut.length} hours)`);
  // and what a model handed the door makes of it: the timetable model plus an open-door leak and bias,
  // fitted on every hour the door was logged
  const doorFeatures = (s: Hour) => { const f = inputs(s), d = s.door!; return [...clockFeatures(s), d * (f.outside - f.room), d]; };
  const A = Array.from({ length: 27 }, () => Array(27).fill(0)), b = Array(27).fill(0);
  for (const d of episodes) for (const t of d.steps) if (t.state.door !== null) {
    const x = doorFeatures(t.state), y = t.nextState.roomTemp - t.state.roomTemp;
    for (let i = 0; i < 27; i++) { b[i] += x[i] * y; for (let j = 0; j < 27; j++) A[i][j] += x[i] * x[j]; }
  }
  const wd = solve(A, b);
  console.log("told the door: leak per hour", (wd[1] / 5).toFixed(4), "door shut,", ((wd[1] + wd[25]) / 5).toFixed(4), "door open");
}

// ---- two days to draw ----------------------------------------------------------------------------
if (process.env.LIST) for (const [name, lo, hi] of [PERIODS[0], PERIODS[3]]) {
  // every day's error, to pick ones that sit near the period's median rather than the best
  const r = between(lo, hi).map(d => { const x = runDay(d.steps); return { day: d.day, l: rms(x.map(y => y.latentNext - y.t.nextState.roomTemp)), p: rms(x.map(y => y.t.state.roomTemp - y.t.nextState.roomTemp)) }; })
    .map(x => ({ ...x, gain: 1 - x.l / x.p })).sort((a, b) => a.gain - b.gain);
  console.log(name, "median day:", r.slice(Math.floor(r.length / 2) - 3, Math.floor(r.length / 2) + 4).map(x => `${x.day} ${x.l.toFixed(2)}/${x.p.toFixed(2)}`).join("  "));
}
const DAYS = (process.env.DAYS ?? "2026-06-18,2026-10-22").split(",");
const dayRows: string[] = [];
for (const day of DAYS) {
  const d = episodes.find(e => e.day === day);
  if (!d) { console.log("no episode for", day); continue; }
  const r = runDay(d.steps);
  console.log(day, "rms latent", rms(r.map(x => x.latentNext - x.t.nextState.roomTemp)).toFixed(2), "same-as-now", rms(r.map(x => x.t.state.roomTemp - x.t.nextState.roomTemp)).toFixed(2));
  for (const x of r) dayRows.push(`${day},${x.t.nextState.hour},${x.t.state.roomTemp.toFixed(2)},${x.t.nextState.roomTemp.toFixed(2)},${x.threeNext.toFixed(2)},${x.latentNext.toFixed(2)},${x.field.toFixed(3)}`);
}

// ---- one field for both seasons? -----------------------------------------------------------------
if (!process.env.QUICK) {
  t0 = Date.now();
  const all = train(episodes.map(d => d.steps), 3000, 0.3);
  const err = (ds: typeof episodes) => {
    const r: number[] = [];
    for (const d of ds) { const m = new WorldModel(all.w); m.reset(); for (const t of d.steps) { r.push(m.act(t.state) - t.nextState.roomTemp); m.observe(t.state, t.nextState); } }
    return rms(r).toFixed(3);
  };
  console.log("refitted on all", episodes.length, "days in", Date.now() - t0, "ms: Apr to Aug", err(summer), " October", err(between(...PERIODS[3].slice(1) as [string, string])));
}

// ---- the night of 3 September, in the humidity column the models never read ------------------------
{
  const water = (c: number, rh: number) => 6.112 * Math.exp(17.67 * c / (c + 243.5)) * rh * 2.1674 / (273.15 + c);   // grams per cubic metre
  const raw = readFileSync("static/data/office-hourly.csv", "utf8").trim().split("\n").slice(1).map(l => l.split(","));
  console.log("room humidity, 3 Sep 22:00 to 4 Sep 06:00 UTC:", raw.filter(r => r[0] >= "2026-09-03T22" && r[0] <= "2026-09-04T06").map(r => `${r[0].slice(11, 13)}h ${r[2] || "-"}%`).join(" "));
  const daily = new Map<string, number[]>();
  for (const r of raw) if (r[1] && r[2] && r[3] && r[4]) { const k = r[0].slice(0, 10); (daily.get(k) ?? daily.set(k, []).get(k)!).push(water(+r[1], +r[2]) - water(+r[3], +r[4])); }
  const pre = [...daily].filter(([k]) => k < "2026-09-04").map(([, v]) => mean(v));
  console.log("room minus outside water content, daily mean before 4 Sep: from", Math.min(...pre).toFixed(2), "to", Math.max(...pre).toFixed(2), "g/m3");
  console.log("  1 to 9 Sep:", [...daily].filter(([k]) => k >= "2026-09-01" && k <= "2026-09-09").map(([k, v]) => `${k.slice(8)} ${mean(v).toFixed(1)}`).join("  "));
}

// ---- CSVs for the charts -------------------------------------------------------------------------
const byDay = new Map<string, Hour[]>();
for (const h of hours) (byDay.get(h.day) ?? byDay.set(h.day, []).get(h.day)!).push(h);
writeFileSync("static/data/office-months.csv", "day,room_min_c,room_mean_c,room_max_c,outside_mean_c,door_open_hours\n" +
  [...byDay].map(([day, hs]) => {
    const r = hs.map(h => h.roomTemp), doors = hs.filter(h => h.door !== null);
    return `${day},${Math.min(...r).toFixed(2)},${mean(r).toFixed(2)},${Math.max(...r).toFixed(2)},${mean(hs.map(h => h.outsideTemp)).toFixed(2)},${doors.length ? doors.filter(h => h.door).length : ""}`;
  }).join("\n") + "\n");
writeFileSync("static/data/office-morning.csv",
  "local_hour,summer_mean_change_c,october_mean_change_c,summer_mean_field,october_mean_field,summer_latent_error_c,summer_same_as_now_error_c,october_latent_error_c,october_same_as_now_error_c\n" + morning.join("\n") + "\n");
writeFileSync("static/data/office-days.csv", "day,local_hour,room_hour_before_c,real_room_c,three_weight_one_hour_c,latent_one_hour_c,private_field_before\n" + dayRows.join("\n") + "\n");
console.log("wrote static/data/office-*.csv");
