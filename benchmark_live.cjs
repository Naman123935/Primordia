// Run the exported dashboard engine without rendering or browser timers.
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('Primordia.html','utf8');
const start = html.indexOf('const bundle=');
const end = html.indexOf('function draw()',start);
if(start<0 || end<0) throw Error('Rebuild Primordia.html first');
vm.runInThisContext(html.slice(start,end)+`
for(const mode of paired){
  let total=0, repeats=0, decisions=0;
  for(let episode=1;episode<=bundle.maps.length;episode++){
    const world=initial(episode,mode);
    while(world.tick<128 && world.agents.length)advance(world);
    total+=world.pickups;
    repeats+=world.revisits;
    decisions+=world.decisions;
  }
  console.log(mode,total/bundle.maps.length,repeats/decisions);
}
`);

