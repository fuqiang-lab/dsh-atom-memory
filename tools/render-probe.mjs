import fs from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
// Resolve from this file rather than a hard-coded checkout path: the probe has to run
// from a clone at any location. `nm/` holds the react versions the render depends on,
// kept beside the probe so the check does not touch a global install.
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(here, 'nm', 'package.json'));
const React = require('react');
const jsxRuntime = require('react/jsx-runtime');
const ReactDOMServer = require('react-dom/server');

const items=[1,2,3].map(i=>({id:'f_'+i,statement:'事实 '+i,factType:'decision',project:'global',
 relatedProjects:[],subject:'',predicate:'',object:'',observedAt:'2026-12-09',
 recordedAt:'2026-12-09T09:30:47Z',validFrom:'2026-12-09',validTo:null,lifecycle:'active',
 validity:'valid',visibility:'normal',attribution:'user',confidence:0.8,extractor:'v1',sensitive:false}));
const OVERVIEW={path:'db',exists:true,facts:3,active:3,candidates:0,retired:0,superseded:0,
 invalidated:0,restricted:0,lastRecordedAt:'2026-12-09T09:30:47Z',
 projects:[{project:'global',facts:3,active:3,lastRecordedAt:'2026-12-09T09:30:47Z'}],
 edges:0,activeEdges:0,views:0,byType:[{factType:'decision',facts:3}],indexed:0,
 plugin:{enabled:true,project:'global',readWrite:true,briefEnabled:true,rememberEnabled:true,
  checkpointEnabled:true,sideLlmReady:true},
 profile:{path:'p',exists:true,bytes:237,chars:127,preview:'# 用户画像'},session:null};
const ROUTES={overview:OVERVIEW,facts:{path:'db',total:3,offset:0,limit:40,items},
 graph:{path:'db',project:null,lifecycle:'active',nodes:items.map(f=>({id:f.id,statement:f.statement,
  factType:'decision',lifecycle:'active',validity:'valid',confidence:0.8,project:'global',
  observedAt:'2026-12-09'})),edges:[],isolated:3,truncated:false},
 settings:{writable:true,entryId:'atom-memory',ams:{endpoint:'http://x/v1'},brief:{enabled:true,limit:40,tokens:1200},model:'m',isolationWarning:null},
 profile:{path:'p',exists:true,text:'# 用户画像\n',template:'# 用户画像\n'}};
globalThis.fetch=async(url)=>{const u=String(url);
 if(u.includes('/endpoint'))return{ok:true,status:200,text:async()=>JSON.stringify({path:'/p/tok'})};
 const m=/method=([a-z]+)/i.exec(u);
 return{ok:true,status:200,text:async()=>JSON.stringify(ROUTES[m?.[1]]??{})};};

const src=fs.readFileSync(join(here, '..', 'plugin', 'client.js'),'utf8');
let captured;
globalThis.window={__ModuleLoader__:{load(e){captured=e;}}};
new Function(src)();
const plugin=captured.factory((id)=>id==='react'?React:id==='react/jsx-runtime'?jsxRuntime:(()=>{throw new Error('require '+id)})());
console.log('factory ->', typeof plugin, '| keys:', Object.keys(plugin??{}).join(','));

const regs=[];
const ctx={locale:{register:()=>()=>{},bind:()=>k=>'«'+k+'»'},
 effect:(fn)=>{fn();return()=>{}},
 slots:{inject:(n,f)=>f(),register:(o,C)=>{regs.push({o,C});return()=>{}}}};
try{ plugin.apply(ctx); console.log('apply OK'); }catch(e){ console.log('APPLY THREW:',e.message); }

for(const r of regs){
  const name=(r.o.id??r.o.name??'(?)');
  try{
    const html=ReactDOMServer.renderToStaticMarkup(React.createElement(r.C,{size:16,active:true,close:()=>{}}));
    console.log(`[${name}] render OK ${html.length}ch :: ${html.slice(0,160)}`);
  }catch(e){ console.log(`[${name}] RENDER THREW: ${e.message}`); }
}
