// The archived Wayfarer avatar movement engine supplies all paths and performs every walk.
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";
import { createInterface } from "node:readline";

const root = resolve(process.argv[2]);
const git = (...args) => execFileSync("git", ["-C", root, ...args], {encoding:"utf8"}).trim();
const pin = "b52df02f87ffb42d9ca84b15e22090d98b1ad819";
if (git("rev-parse", "HEAD") !== pin || git("diff","HEAD","--","paths","atlas","homes")) {
    throw Error("Use the clean pinned Wayfarer movement source");
}
const {first, apply, choices, position, paths} = await import(pathToFileURL(join(root,"paths/model.mjs")));
console.log(JSON.stringify({pin,edges:paths.map(([a,b])=>[a,b])}));
for await (const line of createInterface({ input:process.stdin })) {
    const {route} = JSON.parse(line);
    const row = first();
    let now = 0;
    apply(row,{op:"join",at:route[0]},now);
    if (position(row,now).place !== route[0]) throw Error("Wrong starting position");
    const arrivals = [route[0]];
    const revisions = [row.rev];
    for (const to of route.slice(1)) {
        if (!choices(arrivals.at(-1)).includes(to)) throw Error("Unavailable path");
        apply(row,{op:"go",to},now);
        now += Math.ceil(row.leg.duration);
        const pos = position(row,now);
        if (pos.moving || pos.place !== to) throw Error("Incomplete traversal");
        arrivals.push(pos.place);
        revisions.push(row.rev);
    }
    console.log(JSON.stringify({arrivals,revisions,elapsed_ms:now}));
}
