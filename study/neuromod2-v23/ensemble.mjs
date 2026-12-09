// Two synthetic players and a listening seat share the original private music-room handler.
import { execFileSync } from "node:child_process";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";
import { createInterface } from "node:readline";

const root = resolve(process.argv[2]);
const git = (...args) =>
  execFileSync("git", ["-C", root, ...args], { encoding: "utf8" }).trim();
const pin = git("rev-parse", "HEAD");
if (
  pin !== "b52df02f87ffb42d9ca84b15e22090d98b1ad819" ||
  git("diff", "HEAD", "--", "music", "homes")
)
  throw Error("Wrong or dirty music-room checkout");
const { musicAPI } = await import(
  pathToFileURL(join(root, "music/service.mjs"))
);
const { noteEvents, sounding } = await import(
  pathToFileURL(join(root, "music/score.mjs"))
);
const origin = "https://rehearsal.invalid";
const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const note = (p) => names[p % 12] + (Math.floor(p / 12) - 1);
const voices = ["flute", "piano"];
let scene = null;
function bucket() {
  const data = new Map();
  return {
    get: async (k) =>
      data.has(k)
        ? {
            json: async () => JSON.parse(data.get(k).v),
            etag: String(data.get(k).n),
          }
        : null,
    put: async (k, v, { onlyIf }) => {
      const n = data.get(k)?.n ?? 0;
      if (
        n ? onlyIf.etagMatches !== String(n) : onlyIf.etagDoesNotMatch !== "*"
      )
        return null;
      data.set(k, { v, n: n + 1 });
      return true;
    },
  };
}
async function post(instrument, pitches, delay) {
  const h = createHash("sha256")
    .update(scene.key + "/" + instrument)
    .digest("hex")
    .slice(0, 32);
  const id = [
    h.slice(0, 8),
    h.slice(8, 12),
    h.slice(12, 16),
    h.slice(16, 20),
    h.slice(20),
  ].join("-");
  const score = (delay ? "R:0.5 " : "") + pitches.map(note).join(" ");
  const response = await musicAPI(
    new Request(scene.url, {
      method: "POST",
      headers: {
        origin: origin,
        "content-type": "application/json",
        "oai-authenticated-user-id": "test-" + instrument,
      },
      body: JSON.stringify({
        op: "play",
        id,
        instrument,
        touch: "even",
        score,
      }),
    }),
    scene.env,
  );
  const receipt = await response.json();
  if (response.status !== 201 || !Number.isFinite(receipt.changeAt))
    throw Error("Unacknowledged phrase");
  return receipt.changeAt;
}
async function read() {
  const query = await musicAPI(new Request(scene.url), scene.env);
  if (query.status !== 200) throw Error("Readback failed");
  return await query.json();
}
async function handle(q) {
  if (q.op === "listen") {
    if (scene) throw Error("Previous scene still open");
    scene = {
      key: q.key,
      url: origin + "/music/rooms/" + q.room,
      env: { BUCKET: bucket() },
    };
    Date.now = () => q.now;
    const start = await post(voices[0], q.lanes[0], false);
    if ((await post(voices[1], q.lanes[1], true)) !== start)
      throw Error("Mismatched downbeats");
    const state = await read();
    scene.start = start;
    const heard = sounding(state, start);
    if (heard.length !== 2) throw Error("Missing score");
    const events = heard.flatMap((p) =>
      noteEvents(p, state.bpm).map((n) => ({
        v: p.instrument,
        t: n.start,
        m: n.midi,
      })),
    );
    events.sort((a, b) => a.t - b.t || a.v.localeCompare(b.v));
    return {
      frames: events.map((n) => [n.v, n.m]),
      onsets: events.map((n) => n.t),
      bpm: state.bpm,
      downbeat: start,
    };
  }
  if (!scene || scene.key !== q.key || q.op !== "answer")
    throw Error("No matching rehearsal");
  let at = scene.start;
  if (q.pitches.length) {
    Date.now = () => scene.start + 5000;
    at = await post("pluck", q.pitches, false);
  }
  const s = await read(),
    heard = sounding(s, at),
    part = heard.find((v) => v.instrument === "pluck");
  if (heard.length !== (q.pitches.length ? 3 : 2))
    throw Error("Voice count mismatch");
  scene = null;
  return {
    voices: heard.length,
    pitches: part ? noteEvents(part, s.bpm).map((n) => n.midi) : [],
    readback: 200,
  };
}
console.log(JSON.stringify({ pin }));
for await (const line of createInterface({ input: process.stdin }))
  console.log(JSON.stringify(await handle(JSON.parse(line))));
if (scene) throw Error("Unfinished rehearsal");
