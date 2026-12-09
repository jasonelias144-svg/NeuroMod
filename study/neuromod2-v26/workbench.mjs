// Separate simulated homes; the candidate edits a shadow workbench before adoption.
import {execFileSync} from "node:child_process";
import {resolve, join} from "node:path";
import {pathToFileURL} from "node:url";
import {createInterface} from "node:readline";
const root=resolve(process.argv[2]);
const git=(...args)=>execFileSync("git",["-C",root,...args],{encoding:"utf8"}).trim();
const pin=git("rev-parse","HEAD");
if(pin!=="b52df02f87ffb42d9ca84b15e22090d98b1ad819"||git("status","--porcelain","--","homes"))throw Error("Wrong workbench revision");
const {newHome}=await import(pathToFileURL(join(root,"homes/layout.mjs")));
const {changeLiving,simulate,belongings}=await import(pathToFileURL(join(root,"homes/living/model.mjs")));
const show=x=>process.stdout.write(JSON.stringify(x)+"\n");
const measure=home=>{
 const gates=belongings(home).gates;
 return {gates:gates.length,outputs:[[0,0],[0,1],[1,0],[1,1]].map(([a,b])=>
   Number(simulate(gates,a,b)[gates.length?"G"+gates.length:"A"]))};
};
let scene;
show({pin});
for await (const line of createInterface({input:process.stdin})){
 const q=JSON.parse(line);
 if(q.op==="trial"&&!scene){
   const home=newHome("Circuit workshop"),shadow=structuredClone(home);
   for(const [gate,left,right] of q.gates)changeLiving(shadow,{type:"gate",gate,left,right},1000);
   scene={id:q.id,home,shadow};
   show(measure(shadow));
 }else if(q.op==="decide"&&scene&&q.id===scene.id){
   show(measure(q.keep?scene.shadow:scene.home));
   scene=null;
 }else throw Error("Trial/decision mismatch");
}
if(scene)throw Error("Unfinished trial");
