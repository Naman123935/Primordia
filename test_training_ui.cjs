const {JSDOM}=require('./.cache/uitest/node_modules/jsdom');
const {createCanvas}=require('./.cache/uitest/node_modules/@napi-rs/canvas');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const fs=require('node:fs');
const os=require('node:os');
const dir=fs.mkdtempSync('.cache/testing-');
const server=spawn(process.env.PYTHON||'.venv/Scripts/python.exe',['-u','-c',`
import primordia, sys
from pathlib import Path
primordia.ROOT=Path(sys.argv[1])
import runpy
sys.argv=['training.py']
runpy.run_module("training",run_name="__main__")
`,dir],{stdio:['ignore','pipe','inherit']});
let dom;
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn){
  for(let i=0;i<100;i++){if(fn())return;await delay(100)}
  throw Error('Timed out waiting for dashboard');
}
async function run(){
  let data='';
  server.stdout.on('data',v=>data+=v.toString());
  await until(()=>data.includes('\n'));
  const origin=data.match(/http:\/\/127\.0\.0\.1:\d+/)[0];
  const page=await (await fetch(origin)).text();
  dom=new JSDOM(page,{url:origin,runScripts:'dangerously',beforeParse(w){
    w.fetch=(p,o={})=>fetch(origin+p,{...o,headers:{...o.headers,Origin:origin}});
    w.HTMLCanvasElement.prototype.getContext=function(){
      this.surface??=createCanvas(this.width||320,this.height);
      return this.surface.getContext('2d');
    };
  }});
  const el=id=>dom.window.document.getElementById(id);
  await until(()=>el('pause').textContent.includes('Train'));
  assert.equal(el('tick').textContent,'TICK 0');
  el('step').click();
  await until(()=>el('tick').textContent==='TICK 1');
  el('pause').click();
  await until(()=>el('epochs').textContent.startsWith('1 '));
  el('pause').click();
  await until(()=>el('live').textContent.includes('PAUSED'));
  assert(fs.existsSync(dir+'/training-11/round-0001.npz'));
  assert.match(el('hint').textContent,/Weight change/);
  console.log(el('epochs').textContent,el('hint').textContent);
}
run().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{
  dom?.window.close();
  server.kill();
});
