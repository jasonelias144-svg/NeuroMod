import {execFileSync} from "node:child_process";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin=git("rev-parse","HEAD");
if(pin!=="b52df02f87ffb42d9ca84b15e22090d98b1ad819" || git("status","--porcelain","--","homes")) throw Error("Unexpected Wayfarer tree");
const {newHome}=await import(pathToFileURL(join(root,"homes/layout.mjs")));
const {belongings,changeLiving,simulate}=await import(pathToFileURL(join(root,"homes/living/model.mjs")));
function build(ops){
  const h=newHome("Portability workshop");
  for(const [gate,left,right] of ops)changeLiving(h,{type:"gate",gate,left,right},1000);
  return belongings(h).gates;
}
function read(gates,setting){
  return Number(simulate(gates,setting>>1,setting&1)[gates.length?"G"+gates.length:"A"]);
}
const send=x=>process.stdout.write(JSON.stringify(x)+"\n");
let scene;
send({pin});
for await(const line of createInterface({input:process.stdin})){
  const q=JSON.parse(line);
  if(q.op==="open" && !scene){
    scene={id:q.id,left:build(q.left),right:build(q.right),seen:new Set()};
    send({ready:true});
  }else if(q.op==="probe" && scene?.id===q.id && Number.isInteger(q.setting) && q.setting>=0 && q.setting<4 && !scene.seen.has(q.setting)){
    scene.seen.add(q.setting);
    send([read(scene.left,q.setting),read(scene.right,q.setting)]);
  }else if(q.op==="close" && scene?.id===q.id){
    send({paired_measurements:scene.seen.size});scene=undefined;
  }else throw Error("Invalid workbench request");
}
if(scene)throw Error("Unclosed workbench");
