const {JSDOM}=require('./.cache/uitest/node_modules/jsdom');
const fs=require('node:fs'),assert=require('node:assert/strict');
const dom=new JSDOM(fs.readFileSync('runs/cue-v1/MemoryLab.html','utf8'),{runScripts:'dangerously'});
const doc=dom.window.document;
const el=id=>doc.getElementById(id);
let hits=[0,0];
for(const seed of [11,23,37,53,71])for(const delay of [1,2,4,8,16,32])for(const side of [0,1]){
 el('seed').value=seed;el('delay').value=delay;el('side').value=side;el('side').onchange();
 assert.equal(doc.querySelectorAll('.on').length,2);
 el('step').click();
 assert.equal(doc.querySelectorAll('.on').length,0);
 el('slider').value=delay+1;el('slider').dispatchEvent(new dom.window.Event('input'));
 assert.equal(el('phase').textContent,'DECISION');
 doc.querySelectorAll('.result').forEach((x,i)=>hits[i]+=Number(x.textContent.includes('Correct')));
}
assert.deepEqual(hits,[60,30]);console.log(hits);
dom.window.close();
