// Isolated avatars on the same Wayfarer path engine as the 36-hour edition.
import {execFileSync} from "node:child_process";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin="b52df02f87ffb42d9ca84b15e22090d98b1ad819";
if(git("rev-parse","HEAD")!==pin || git("diff","HEAD","--","paths","atlas"))throw Error("A clean pinned path engine is required");
const {apply,first,position,baseLook}=await import(pathToFileURL(join(root,"paths/model.mjs")));
console.log(JSON.stringify({pin}));
for await (const line of createInterface({input:process.stdin})){
  const q=JSON.parse(line);
  if (!["cycle","walker","heron","on_site"].includes(q.form) || !["center","library"].includes(q.from) || q.wait<0)throw Error("Bad journey");
  const local=q.form==="on_site";
  const to=q.from==="center"?"library":"center";
  const row=first(), departure=q.now+q.wait;
  apply(row,{op:"wear",look:{...baseLook,form:local?"sphere":q.form},at:local?to:q.from},q.now);
  if(!local)apply(row,{op:"go",to},departure);
  const arrived=t=>position(row,t).place===to;
  // Observe doorway positions on the practice clock. No access to the engine's leg duration.
  let lower=departure, upper=departure;
  if(!local){
    upper+=q.pollOffset+1;
    while(!arrived(upper)){
      lower=upper; upper+=250;
      if(upper-departure>90000)throw Error("Arrival timeout");
    }
  }
  // A separate evaluation clock resolves the first millisecond in the destination.
  let lo=lower,hi=upper;
  while(hi-lo>1){const mid=Math.floor((hi+lo)/2); if(arrived(mid))hi=mid;else lo=mid;}
  apply(row,{op:"signal",signal:"chime"},hi);
  console.log(JSON.stringify({at:row.place,signal:row.signal.kind,arrival:row.signal.at,
    lower:lower-departure,upper:upper-departure,revision:row.rev}));
}
