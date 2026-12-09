// Submit synthetic scores to the original music room and measure the last sounding note.
import {execFileSync} from "node:child_process";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
import {randomUUID} from "node:crypto";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin=git("rev-parse","HEAD");
if(pin!=="b52df02f87ffb42d9ca84b15e22090d98b1ad819" || git("diff","HEAD","--","music","homes")) throw Error("Expected the clean pinned music room");
const {musicAPI}=await import(pathToFileURL(join(root,"music/service.mjs")));
const {noteEvents,sounding,nextBarPair,rooms}=await import(pathToFileURL(join(root,"music/score.mjs")));
console.log(JSON.stringify({pin}));
for await(const line of createInterface({input:process.stdin})){
  const {room,beats,now}=JSON.parse(line);
  if(!Object.hasOwn(rooms,room)||!Number.isInteger(now))throw Error("Invalid observation");
  const start=nextBarPair(room,now),wait=(start-now)/1000;
  if(beats===null){console.log(JSON.stringify({wait}));continue;}
  if(!Number.isInteger(beats)||beats<1||beats>8)throw Error("Invalid phrase");
  const score=Array.from({length:beats},(_,i)=>["C4","E4","G4","D4"][i%4]).join(" ");
  const url="https://rehearsal.invalid/music/rooms/"+room;
  const data=new Map();
  const BUCKET={
    get:async key=>data.has(key)?{json:async()=>JSON.parse(data.get(key)),etag:"1"}:null,
    put:async(key,value,opts)=>{if(data.has(key)||opts.onlyIf.etagDoesNotMatch!=="*")throw Error("Unexpected write");data.set(key,value);return true;}
  };
  Date.now=()=>now;
  const reply=await musicAPI(new Request(url,{method:"POST",headers:{"content-type":"application/json","origin":"https://rehearsal.invalid","oai-authenticated-user-id":"synthetic-window-seat"},body:JSON.stringify({id:randomUUID(),op:"play",instrument:"piano",touch:"even",score})}),{BUCKET});
  const receipt=await reply.json();
  const state=await (await musicAPI(new Request(url),{BUCKET})).json();
  const voices=sounding(state,start);
  if(reply.status!==201||receipt.changeAt!==start||voices.length!==1||voices[0].score!==score)throw Error("World read-back mismatch");
  const notes=noteEvents(voices[0],state.bpm);
  console.log(JSON.stringify({wait,score,heard:notes.length,end:wait+Math.max(...notes.map(n=>n.start+n.duration)),status:reply.status}));
}
