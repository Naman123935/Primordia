const {JSDOM}=require('./.cache/uitest/node_modules/jsdom');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const file='Primordia.html';
const template=fs.readFileSync('dashboard.html','utf8');
assert.match(template,/location\.protocol==='file:'/);
assert.match(template,/location\.replace\('\.\/Primordia\.html'\)/);
assert(!fs.readFileSync(file,'utf8').includes("location.replace("));
const {createCanvas}=require('./.cache/uitest/node_modules/@napi-rs/canvas');
let timer,redirect;
const launch=new JSDOM(template.replace("location.replace('./Primordia.html')","window.redirect('./Primordia.html')"),{
  url:pathToFileURL(path.resolve('dashboard.html')).href, runScripts:'dangerously',
  beforeParse(w){w.redirect=url=>redirect=url}
});
assert.equal(redirect,'./Primordia.html');
launch.window.close();
const dom=new JSDOM(fs.readFileSync(file,'utf8'),{
 url:pathToFileURL(path.resolve(file)).href,runScripts:'dangerously',
 beforeParse(w){
   w.HTMLCanvasElement.prototype.getContext=function(){
     this.surface ??= createCanvas(this.width||320,this.height);
     return this.surface.getContext('2d');
   };
   w.setTimeout=fn=>{timer=fn;return 1};
   w.clearTimeout=()=>{timer=null};
 }
});
const w=dom.window, el=id=>w.document.getElementById(id);
console.log(el('live').textContent,el('tick').textContent);
assert.equal(el('tick').textContent,'TICK 0');
const grid=()=>el('board').surface.toBuffer('image/png');
const first=grid();
assert(first.length>5000);
assert.equal(el('buttons').children.length,8);
assert.equal(el('probs').children.length,5);
timer();
assert(!first.equals(grid()));
assert.equal(el('tick').textContent,'TICK 1');
el('pause').click();
assert(!timer);
el('step').click();
assert.equal(el('tick').textContent,'TICK 2');
el('buttons').children[2].click();
assert.match(el('coord').textContent,/#2/);
assert.equal(el('policy').value,'adaptive');
assert.equal(el('scores').children.length,5);
assert.match(el('risks').textContent,/REVISIT RISK/);
assert.match(el('hint').textContent,/History .*Last move/);
const snapshot=el('scores').textContent;
for(const name of ['vision','erased','collision','gru','adaptive']){
 el('policy').value=name;
 el('policy').dispatchEvent(new w.Event('change'));
 assert.equal(el('tick').textContent,'TICK 2');
 assert.equal(el('scores').textContent,snapshot);
}
for(const mode of ['memory','random','blind','vision']){
 el('policy').value=mode;
 el('policy').dispatchEvent(new w.Event('change'));
 assert.equal(el('tick').textContent,'TICK 0');
 el('step').click();
 assert.equal(el('tick').textContent,'TICK 1');
}
el('speed').value='17';el('speed').dispatchEvent(new w.Event('change'));
assert.match(el('rate').textContent,/17/);
el('reset').click();
assert.equal(el('tick').textContent,'TICK 0');
el('pause').click();
for(let i=0;i<150;i++)timer();
assert(!first.equals(grid()));
assert.equal(el('ep').textContent,'#2');
console.log('controls passed',el('tick').textContent);
dom.window.close();
