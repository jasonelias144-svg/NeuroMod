// Work on a local fork of one construction room; commit or discard the proposed edit.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
import { createInterface } from "node:readline";

const root = resolve(process.argv[2]);
const git = (...args) =>
  execFileSync("git", ["-C", root, ...args], { encoding: "utf8" }).trim();
const pin = git("rev-parse", "HEAD");
if (
  pin !== "b52df02f87ffb42d9ca84b15e22090d98b1ad819" ||
  git("diff", "HEAD", "--", "blocks", "center/opening.json")
)
  throw Error("Unexpected world revision");
const { handleBuild } = await import(
  pathToFileURL(join(root, "blocks/shared.mjs"))
);
const { key } = await import(pathToFileURL(join(root, "blocks/world.mjs")));
const hash = (s) => createHash("sha256").update(s).digest("hex");
function room(initial) {
  const values = new Map(initial);
  return {
    values,
    WAYFARER_SEAT: "local-rehearsal",
    BUCKET: {
      get: async (k) =>
        values.has(k)
          ? {
              json: async () => JSON.parse(values.get(k).text),
              etag: String(values.get(k).version),
            }
          : null,
      put: async (k, text, { onlyIf }) => {
        const n = values.get(k)?.version ?? 0;
        if (
          n ? onlyIf.etagMatches !== String(n) : onlyIf.etagDoesNotMatch !== "*"
        )
          return null;
        values.set(k, { text, version: n + 1 });
        return true;
      },
    },
  };
}
let open = null;
async function read(store) {
  const response = await handleBuild(
    new Request(open.url + "?include=blocks", {
      headers: { "x-wayfarer-key": store.WAYFARER_SEAT },
    }),
    store,
  );
  if (!response.ok) throw Error("Unable to read room");
  const data = await response.json();
  const blocks = new Map(
    data.blocks.map(([x, y, z, t]) => [key([x, y, z]), t]),
  );
  const deck = open.route.map((p) => blocks.get(key(p)) ?? null);
  const space = open.route.map(([x, y, z]) => {
    let clear = 0;
    while (clear < 3 && !blocks.has(key([x, y + clear + 1, z]))) clear++;
    return clear;
  });
  return {
    rev: data.rev,
    deck,
    space,
    marker: blocks.get(key(open.marker)) ?? null,
    editHash: hash(JSON.stringify(Object.entries(data.edits).sort())),
  };
}
async function edit(store, rev, operation, index, actor) {
  const s = hash(open.id + "/" + actor + "/" + index);
  const id = [
    s.slice(0, 8),
    s.slice(8, 12),
    s.slice(12, 16),
    s.slice(16, 20),
    s.slice(20, 32),
  ].join("-");
  const response = await handleBuild(
    new Request(open.url, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-wayfarer-key": store.WAYFARER_SEAT,
      },
      body: JSON.stringify({ rev, id, actor, ...operation }),
    }),
    store,
  );
  const data = await response.json();
  if (!response.ok || data.rev !== rev + 1)
    throw Error(
      "Unacknowledged build " + JSON.stringify([open.id, operation, data]),
    );
  return data.rev;
}
async function handle(q) {
  if (q.op === "try") {
    if (open) throw Error("Pending decision");
    const { x, z, axis, kind, height, roof, world } = q.scene;
    const step = (i, j = 0, y = 19) => [
      x + (axis ? j : i),
      y,
      z + (axis ? i : j),
    ];
    open = {
      id: q.id,
      url: "https://rehearsal.invalid/bridge/blocks/" + world,
      route: Array.from({ length: 5 }, (_, i) => step(i)),
      marker: step(1, 1),
      live: room(),
    };
    const place = (at, material) => ({ op: "place", at, material });
    let rev = 0;
    const fixtures = [0, 1, 3, 4].map((i) => place(step(i), "stone"));
    fixtures.push(place(open.marker, "lamp"));
    if (height < 3) fixtures.push(place(step(roof, 0, 20 + height), "glass"));
    for (const [i, op] of fixtures.entries())
      rev = await edit(open.live, rev, op, i, "Set dresser");
    open.operations =
      kind === "unlit"
        ? [{ op: "move", at: open.marker, to: step(2), expected: "lamp" }]
        : kind === "no_gain"
          ? [place(step(2, 1), "wood")]
          : [place(step(2), "wood")];
    if (kind === "over_budget") open.operations.push(place(step(3, 1), "wood"));
    open.before = await read(open.live);
    if (open.before.deck[2] !== null) throw Error("Gap must be empty");
    const preview = room(open.live.values);
    for (const [i, op] of open.operations.entries())
      rev = await edit(preview, rev, op, i, "Canary builder");
    open.after = await read(preview);
    return { before: open.before, preview: open.after, edits: open.operations };
  }
  if (
    !open ||
    open.id !== q.id ||
    q.op !== "decide" ||
    typeof q.approve !== "boolean"
  )
    throw Error("Decision missing");
  if (q.approve) {
    let rev = open.before.rev;
    for (const [i, op] of open.operations.entries())
      rev = await edit(open.live, rev, op, i, "Canary builder");
  }
  const live = await read(open.live);
  if (
    JSON.stringify(live) !==
    JSON.stringify(q.approve ? open.after : open.before)
  )
    throw Error("Commit/readback mismatch");
  open = null;
  return { live, applied: q.approve };
}
console.log(JSON.stringify({ pin }));
for await (const line of createInterface({ input: process.stdin }))
  console.log(JSON.stringify(await handle(JSON.parse(line))));
if (open) throw Error("Unresolved trial");
