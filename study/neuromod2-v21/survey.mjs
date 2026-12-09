// Expose map geometry and doorway sightings to an isolated local timing exercise.
import {execFileSync} from "node:child_process";
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin="b52df02f87ffb42d9ca84b15e22090d98b1ad819";
if(git("rev-parse","HEAD")!==pin || git("diff","HEAD","--","paths","atlas"))throw Error("Use the clean pinned world");
const {apply,first,position,baseLook,paths,places}=await import(pathToFileURL(join(root,"paths/model.mjs")));
const edges=paths.map(([a,b,,x,z])=>[a,b,[x-places[a].x,z-places[a].z],[places[b].x-x,places[b].z-z]]);
console.log(JSON.stringify({pin,edges}));
for await(const line of createInterface({input:process.stdin})){
  const q=JSON.parse(line), avatar=first();
  if(!["walker","heron","cycle","kite"].includes(q.form)||!Number.isInteger(q.wait)||q.wait<0)throw Error("Invalid departure");
  apply(avatar,{op:"wear",look:{...baseLook,form:q.form},at:q.from},q.now);
  if(q.survey){
    if(q.from!=="field"||q.to!=="center")throw Error("Invalid survey");
    apply(avatar,{op:"survey",x:q.survey[0],z:q.survey[1]},q.now);
  }
  const depart=q.now+q.wait;
  apply(avatar,{op:"go",to:q.to},depart);
  let low=depart,high=depart+100000;
  if(position(avatar,high).place!==q.to)throw Error("Journey timed out");
  // Only interrogate the public position at integer clock ticks.
  while(high-low>1){const mid=Math.floor((low+high)/2);
    if(position(avatar,mid).place===q.to)high=mid;else low=mid;}
  apply(avatar,{op:"signal",signal:"chime"},high);
  console.log(JSON.stringify({arrival:avatar.signal.at,at:avatar.place,signal:avatar.signal.kind,revision:avatar.rev}));
}
