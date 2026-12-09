// Each commission has its own local Makers' Exchange and newly occupied home shelves.
import {execFileSync} from "node:child_process";
import {resolve, join} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
const root = resolve(process.argv[2]);
const git = (...args) => execFileSync("git", ["-C", root, ...args], {encoding:"utf8"}).trim();
const pin = git("rev-parse","HEAD");
if (pin !== "b52df02f87ffb42d9ca84b15e22090d98b1ad819" ||
    git("status","--porcelain","--","exchange","homes/living"))
  throw Error("Expected the frozen Wayfarer exchange and its dependencies");
const {act,empty,view} = await import(pathToFileURL(join(root,"exchange/market.mjs")));
const {samples} = await import(pathToFileURL(join(root,"exchange/craft.mjs")));
const show = obj => process.stdout.write(JSON.stringify(obj)+"\n");
show({pin});
let state, commission;
for await (const line of createInterface({input:process.stdin})) {
  const q = JSON.parse(line);
  if (q.op === "open" && !state) {
    state = empty();
    commission = q.id;
    for (const item of q.offers)
      act(state,"maker",{op:"make",id:item.key,title:item.key,maker:"Commons workshop",
          kind:item.kind,mode:item.mode,body:samples[item.kind]});
    show(view(state,"reader").table.filter(i=>i.id !== "wayfarer-cue-lantern")
      .map(({id,kind,mode})=>({key:id,kind,mode})));
  } else if (q.op === "collect" && state && q.id === commission) {
    const shelves=[];
    for(let seat=0;seat<q.seats;seat++) {
      const who="reader-"+seat;
      if(q.key && view(state,who).table.some(i=>i.id===q.key))
        act(state,who,{op:"take",id:commission+"-edition-"+seat,item:q.key});
      shelves.push(view(state,who).shelf.map(i=>({id:i.id,original:i.original})));
    }
    show({shelves});
    state=null;
  } else throw Error("Incomplete or out-of-order commission");
}
if(state) throw Error("Unfinished commission");
