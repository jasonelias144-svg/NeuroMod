// Run the actual pinned Wayfarer duet service with new seats and a local SQLite bucket.
import { DatabaseSync } from "node:sqlite";
import { resolve, join } from "node:path";
import { pathToFileURL } from "node:url";
import { createInterface } from "node:readline";
import { existsSync } from "node:fs";

const [checkout, filename] = process.argv.slice(2);
if (existsSync(filename)) throw Error("Choose a fresh rehearsal database.");
const world = file => import(pathToFileURL(join(resolve(checkout),file)).href);
const {duetsAPI} = await world("music/duets/service.mjs");
const {noteEvents} = await world("music/score.mjs");
const {newKey,address} = await world("homes/keys.mjs");
const db = new DatabaseSync(filename);
db.exec("CREATE TABLE objects(key TEXT PRIMARY KEY, value TEXT NOT NULL, version INTEGER NOT NULL)");
const read = db.prepare("SELECT value,version FROM objects WHERE key=?");
const insert = db.prepare("INSERT INTO objects VALUES (?,?,1)");
const update = db.prepare("UPDATE objects SET value=?,version=version+1 WHERE key=? AND version=?");
const bucket = {
    head: async key => read.get(key),
    get: async key => {
        const row = read.get(key);
        return row && {etag:String(row.version),json:async()=>JSON.parse(row.value)};
    },
    put: async (key,value,{onlyIf}) => {
        if (onlyIf.etagDoesNotMatch === "*") {
            if (read.get(key)) return null;
            insert.run(key,value);
        } else if (update.run(value,key,Number(onlyIf.etagMatches)).changes!==1) return null;
        return {};
    },
};
const proofs=[newKey(),newKey()];
for (const p of proofs) insert.run("homes/v1/vault/"+await address(p),"{}");
const names=["Score Keeper","NeuroMod Two"];
const notes=phrase=>noteEvents(phrase,96).map(e=>e.midi);
async function request(q){
    const url="https://commons.local/api/music/duets/"+q.edition;
    if (!/^[a-z0-9-]+$/.test(q.edition)) throw Error("Invalid rehearsal edition");
    if (q.op==="begin" || q.op==="close") {
        const key="community-watch/v1/"+q.edition;
        if(q.op==="begin") insert.run(key,JSON.stringify({closed:false,end:null}));
        else if(update.run(JSON.stringify({closed:true,end:null}),key,1).changes!==1) throw Error("Unknown or closed edition");
        return {edition:q.edition,status:q.op};
    }
    const opening=q.op==="open";
    const seat=opening?0:1;
    const body={id:q.id,op:q.op,opening:q.opening,name:names[seat],instrument:q.instrument,touch:"even",score:q.score,consent:true};
    const response=await duetsAPI(new Request(url,{method:"POST",headers:{"content-type":"application/json","x-home-proof":proofs[seat]},body:JSON.stringify(body)}),{BUCKET:bucket});
    if(response.status!==201) throw Error("Score submission "+response.status+" "+(await response.text()));
    const submitted=(await response.json()).item;
    const check=await duetsAPI(new Request(url+"/"+submitted.id),{BUCKET:bucket});
    const item=(await check.json()).item;
    if(check.status!==200 || JSON.stringify(item)!==JSON.stringify(submitted)) throw Error("Score readback differs");
    const part=opening?item.call:item.answer;
    if(item.id!==(opening?q.id:q.opening)||(!opening && part.id!==q.id)||part.name!==names[seat]) throw Error("Wrong score or seat");
    return {edition:q.edition, id:q.id, opening:item.id, status:response.status, readback:check.status, score:part.score, instrument:part.instrument, notes:notes(part)};
}
for await (const line of createInterface({input:process.stdin})){
    const result=await request(JSON.parse(line));
    console.log(JSON.stringify(result));
}
db.close();
