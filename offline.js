// Local visual policy inference. Embedded Python maps, deterministic JS tie breaker.
const moves=[[0,0],[1,0],[-1,0],[0,1],[0,-1]];
function brain(pixels) {
  const [kernel,bias,readout,intercept]=bundle.weights;
  const logits=intercept.slice();
  let row=0;
  for(const rgb of pixels.flat()) {
    for(let i=0;i<8;i++){
      let z=bias[i];
      for(let j=0;j<3;j++) z+=rgb[j]/255*kernel[j][i];
      const h=Math.tanh(z);
      for(let j=0;j<5;j++) logits[j]+=h*readout[row][j];
      row++;
    }
  }
  const ex=logits.map(x=>Math.exp(x-Math.max(...logits)));
  const sum=ex.reduce((a,b)=>a+b);
  return ex.map(x=>x/sum);
}
function randomStream(seed) {
  let n=seed;
  return limit=>{ n=(Math.imul(n,1664525)+1013904223)>>>0; return Math.floor(limit*n/4294967296); };
}
function decide(agent,sim){
  const {x,y}=agent;
  const contains=(points,i,j)=>points.some(([a,b])=>a===i&&b===j);
  const pixels=[];
  for(let j=y-3;j<=y+3;j++){
    const row=[];
    for(let i=x-3;i<=x+3;i++){
      const code=sim.policy==='blind'?0:
        i<0||j<0||i>=12||j>=12?1:
        sim.agents.some(a=>a.x===i&&a.y===j)?4:
        contains(sim.food,i,j)?2:contains(sim.stones,i,j)?3:0;
      row.push(bundle.palette[code]);
    }
    pixels.push(row);
  }
  agent.pixels=pixels;
  const p=agent.probs=sim.policy==='random'?Array(5).fill(.2):brain(pixels);
  agent.action=sim.policy==='random'?sim.sample(5):p.indexOf(Math.max(...p));
  if(sim.policy==='memory' && contains(agent.path,x,y)){
    const candidates=[];
    for(let k=1;k<=4;k++){
      const i=x+moves[k][0],j=y+moves[k][1];
      if(i>=0&&j>=0&&i<12&&j<12)
        candidates.push([agent.path.filter(([a,b])=>a===i&&b===j).length,-p[k],k]);
    }
    candidates.sort((a,b)=>a[0]-b[0]||a[1]-b[1]||a[2]-b[2]);
    let stuck=0;
    for(const [a,b] of agent.path.slice().reverse()){
      if(a!==x||b!==y)break;
      stuck++;
    }
    agent.action=candidates[Math.max(0,stuck-1)%candidates.length][2];
  }
}
function initial(episode=1,policy='vision',paused=false,speed=5){
  const m=bundle.maps[(episode-1)%bundle.maps.length];
  const agents=m.agents.map(([id,[[x,y],energy]])=>({id,x,y,energy,path:[]}));
  const sim={episode,policy,paused,speed,agents,size:12,food:m.food.slice(),stones:m.stones,
    seed:m.seed,pickups:0,tick:0,history:[{tick:0,food:0,alive:8}],events:['Map '+m.seed+' loaded'],
    training:bundle.training,rng:randomStream(m.seed),sample:randomStream(m.seed+100000)};
  for(const a of agents)decide(a,sim);
  return sim;
}
function advance(s){
  if(s.tick===128||!s.agents.length)return initial(s.episode+1,s.policy,s.paused,s.speed);
  const occupied=new Set(s.agents.map(a=>a.x+12*a.y));
  const order=s.agents.slice();
  for(let k=order.length-1;k>0;k--){
    const j=s.rng(k+1);
    [order[j],order[k]]=[order[k],order[j]];
  }
  s.tick++;
  for(const a of order){
    a.path.push([a.x,a.y]);
    if(a.path.length>8)a.path.shift();
    const [dx,dy]=moves[a.action],x=a.x+dx,y=a.y+dy;
    if(x>=0&&y>=0&&x<12&&y<12&&!occupied.has(x+12*y)){
      a.x=x;a.y=y;occupied.add(x+12*y);
    }
    const idx=s.food.findIndex(([i,j])=>a.x===i&&a.y===j);
    const tag='T'+s.tick+' · #'+a.id;
    a.energy-=1+Number(a.action!==0);
    if(idx>=0){
      s.food.splice(idx,1);s.pickups++;a.energy=Math.min(100,a.energy+30);
      s.events.unshift(tag+' collected food');
    }
    if(a.energy<=0)s.events.unshift(tag+' ran out of energy');
  }
  s.agents=s.agents.filter(a=>a.energy>0);
  for(const [x,y] of s.food)occupied.add(x+12*y);
  const free=Array.from({length:144},(_,i)=>i).filter(i=>!occupied.has(i));
  while(s.food.length<12){
    const [i]=free.splice(s.rng(free.length),1);
    s.food.push([i%12,Math.floor(i/12)]);
  }
  s.history.push({tick:s.tick,food:s.pickups,alive:s.agents.length});
  s.events.length=Math.min(s.events.length,18);
  for(const a of s.agents)decide(a,s);
  return s;
}
let sim=initial(),timer;
function draw(){
  clearTimeout(timer);
  show(sim);
  if(!sim.paused)timer=setTimeout(()=>{sim=advance(sim);draw()},1000/sim.speed);
}
function control(d){
  if(d.policy||d.reset)sim=initial(sim.episode,d.policy||sim.policy,sim.paused,sim.speed);
  if(d.speed)sim.speed=d.speed;
  if(d.paused!==undefined)sim.paused=d.paused;
  if(d.step){sim.paused=true;sim=advance(sim)}
  draw();
}
