// Exercise the original avatar, visual mirror and PCM renderer with isolated synthetic seats.
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
import {execFileSync} from "node:child_process";
import {createInterface} from "node:readline";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin="b52df02f87ffb42d9ca84b15e22090d98b1ad819";
if(git("rev-parse","HEAD")!==pin || git("diff","HEAD","--","paths","atlas"))throw Error("Use the pinned clean Wayfarer avatar source");
const load=f=>import(pathToFileURL(join(root,"paths",f)));
const {first,apply,position}=await load("model.mjs");
const {reflect}=await load("mirror.mjs");
const {presenceMs,wav}=await load("output.mjs");
console.log(JSON.stringify({pin,presenceMs}));
function peak(voices,t){
  if(!voices.length)return 0;
  const pcm=wav(voices,t), view=new DataView(pcm.buffer,pcm.byteOffset+44,pcm.byteLength-44);
  let result=0;
  for(let i=0;i<view.byteLength;i+=2)result=Math.max(result,Math.abs(view.getInt16(i,true)));
  return result;
}
function audition(spot,t,action){
  const sender=first();
  apply(sender,{op:"join",at:"center"},t);
  if(action!=="quiet")apply(sender,{op:"signal",signal:action},t);
  const seen=reflect(sender,t,spot);
  return {gesture:seen.visual?.gesture??null,peak:peak(seen.audio,t),revision:sender.rev};
}
for await(const line of createInterface({input:process.stdin})){
  const q=JSON.parse(line);
  if(!["quiet","wave","chime"].includes(q.action))throw Error("Unknown greeting");
  const receiver=first(), born=1000000;
  apply(receiver,{op:"survey",x:q.x,z:q.z},born);
  const t=born+presenceMs-q.slack;
  if(t<born)throw Error("Trial predates the invitation");
  const spot=position(receiver,t),active=reflect(receiver,t).visual!==null;
  const chosen=audition(spot,t,q.action);
  // A separate diagnostic source measures the possible chime after the actor chose.
  const probe=audition(spot,t,"chime");
  console.log(JSON.stringify({x:spot.x,z:spot.z,slack:receiver.seen+presenceMs-t,active,...chosen,probePeak:probe.peak}));
}
