import fs from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
// Resolve from this file rather than a hard-coded checkout path: the probe has to run
// from a clone at any location. `nm/` holds the jsdom/react versions the renders depend
// on, kept beside the probe so the checks do not touch a global install.
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(here, 'nm', 'package.json'));
const { JSDOM } = require('jsdom');

const dom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', { url: 'http://127.0.0.1:1/' });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });
globalThis.HTMLElement = dom.window.HTMLElement;
globalThis.Element = dom.window.Element;
globalThis.Node = dom.window.Node;
globalThis.MutationObserver = dom.window.MutationObserver;

const React = require('react');
const jsxRuntime = require('react/jsx-runtime');
const ReactDOMClient = require('react-dom/client');
const { act } = require('react');

const items=[1,2,3].map(i=>({id:'f_'+i,statement:'事实 '+i,factType:'decision',project:'global',
 relatedProjects:[],subject:'',predicate:'',object:'',observedAt:'2026-12-09',
 recordedAt:'2026-12-09T09:30:47Z',validFrom:'2026-12-09',validTo:null,lifecycle:'active',
 validity:'valid',visibility:'normal',attribution:'user',confidence:0.8,extractor:'v1',sensitive:false,
  // Varying counts prove the badge reflects the row, not a constant.
  edgeCount:[2,0,1][i-1]}));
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
const calls=[];
globalThis.fetch=async(url)=>{const u=String(url); calls.push(u);
 if(u.includes('/endpoint'))return{ok:true,status:200,text:async()=>JSON.stringify({path:'/p/tok'})};
 const m=/method=([a-z]+)/i.exec(u);
 return{ok:true,status:200,text:async()=>JSON.stringify(ROUTES[m?.[1]]??{})};};

// capture errors loudly
const errs=[];
const origErr = console.error;
console.error = (...a)=>{ errs.push(a.map(String).join(' ')); };

const src=fs.readFileSync(join(here, '..', 'plugin', 'client.js'),'utf8');
let captured;
globalThis.window.__ModuleLoader__={load(e){captured=e;}};
new Function(src)();
const plugin=captured.factory((id)=>id==='react'?React:id==='react/jsx-runtime'?jsxRuntime:(()=>{throw new Error('require '+id)})());

const regs=[];
const LOCALE_SNAPSHOT={active:'en',locales:[{id:'en',label:'English'},{id:'zh',label:'中文'}],revision:1};
let localeSubs=0;
const ctx={locale:{
  register:()=>()=>{},
  bind:()=>k=>'«'+k+'»',
  getLocale:()=>LOCALE_SNAPSHOT,
  getSnapshot:()=>LOCALE_SNAPSHOT,
  subscribe:(fn)=>{localeSubs+=1;return ()=>{}},},
 effect:(fn)=>{fn();return()=>{}},
 slots:{inject:(n,f)=>f(),register:(o,C)=>{regs.push({o,C});return()=>{}}}};
plugin.apply(ctx);
const section = regs.find(r=>r.o.id==='atom-memory' && r.o.name==='settings.section');
console.log('found section:', Boolean(section));

// Break the run on any component error: React logs it, but only the thrown
// boundary error used to become the blank panel users saw.
const failures = [];
const errs2 = [];
if (!section) failures.push('settings.section entry was not registered')

async function settle(){
  await act(async () => { await new Promise(r=>setTimeout(r,60)); });
  await act(async () => { await new Promise(r=>setTimeout(r,240)); });
}

const root = ReactDOMClient.createRoot(document.getElementById('root'));
try{
  await act(async () => {
    root.render(React.createElement(section.C, { close: () => {} }));
  });
  await settle();
}catch(e){ errs2.push('RENDER THREW: '+e.message); }

const factsHtml = document.getElementById('root').innerHTML;
console.log('facts tab len =', factsHtml.length, '| title =', (factsHtml.match(/<h2[^>]*>([^<]*)</) || [])[1]);
if (!factsHtml.includes('Memories')) failures.push('English locale did not reach the panel copy')
if (!factsHtml.includes('ams-card')) failures.push('facts tab rendered no fact cards')

// Every tab must survive a click. The side-LLM tab previously threw on a form
// field read before its seeding effect ran, which blanked the whole section.
const seen = [];
for (const tabId of ['graph','llm','profile','facts']){
  const btn = [...document.querySelectorAll('[role="tab"]')].find(b=>b.getAttribute('data-tab-id')===tabId)
           || [...document.querySelectorAll('[role="tab"]')][['facts','graph','llm','profile'].indexOf(tabId)];
  if (btn === undefined){ failures.push(`tab button ${tabId} not found`); continue }
  const before = errs.length;
  try{
    await act(async () => { btn.dispatchEvent(new window.MouseEvent('click', { bubbles: true })) });
    await settle();
  }catch(e){ failures.push(`tab ${tabId} threw: ${e.message}`); continue }
  const len = document.getElementById('root').innerHTML.length;
  const newErrs = errs.slice(before).filter(m=>!/not configured to support act/.test(m));
  seen.push(tabId+':'+len);
  console.log(`tab ${tabId} -> len=${len} newConsoleErrors=${newErrs.length}`);
  for (const m of newErrs.slice(0,3)) console.log('   TABERR>', m.slice(0,300));
  if (len < 800) failures.push(`tab ${tabId} rendered ${len} chars (blank)`)
  if (newErrs.length !== 0) failures.push(`tab ${tabId} logged ${newErrs.length} errors`)
}
console.log('tab render sizes:', seen.join(' | '));

// The card action moved from a full-width button under the card to a compact
// control on the right of the statement, relabelled from "Related" to "Details"
// and carrying the relation count. Assert the structure rather than the styling,
// which CSS decides: button inside `.ams-head`, after the statement, with a badge.
const cards = [...document.querySelectorAll('.ams-card')];
if (cards.length !== 3) failures.push(`expected 3 fact cards, got ${cards.length}`)
for (const [i, card] of cards.entries()) {
  const head = card.querySelector('.ams-head');
  if (!head) { failures.push(`card ${i}: no .ams-head row`); continue }
  const kids = [...head.children];
  const btn = head.querySelector('button.ams-details');
  if (!btn) { failures.push(`card ${i}: details button is not inside .ams-head`); continue }
  if (kids.indexOf(btn) <= kids.indexOf(head.querySelector('.ams-statement')))
    failures.push(`card ${i}: details button does not follow the statement`)
  const label = btn.textContent ?? '';
  if (!label.includes('Details')) failures.push(`card ${i}: button label is ${JSON.stringify(label)}, expected Details`)
  if (label.includes('Related')) failures.push(`card ${i}: button still says Related`)
  const badge = btn.querySelector('.ams-badge');
  if (!badge) { failures.push(`card ${i}: no relation badge`); continue }
  const want = String([2,0,1][i]);
  if ((badge.textContent ?? '') !== want)
    failures.push(`card ${i}: badge shows ${JSON.stringify(badge.textContent)}, expected ${want}`)
  // An empty relation set must be visually distinguishable, not just "0".
  if (badge.getAttribute('data-empty') !== String(want === '0'))
    failures.push(`card ${i}: badge data-empty is not ${want === '0'}`)
}
console.log('card actions:', cards.map(c=>c.querySelector('button.ams-details')?.textContent).join(' | '));

if (errs2.length !== 0) failures.push(`render threw: ${errs2.join('; ')}`)
if (failures.length !== 0) {
  console.error('PROBE FAILED:')
  for (const f of failures) console.error('  -', f)
  process.exitCode = 1
} else {
  console.log('PROBE OK: all four tabs render with content in the active locale')
}



