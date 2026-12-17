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
function recurrentChoice(a,p,mode){
  const w=bundle.recurrent;
  const mul=(v,m)=>m[0].map((_,j)=>v.reduce((s,x,i)=>s+x*m[i][j],0));
  const sigmoid=x=>1/(1+Math.exp(-x));
  let cost=[0,0,0,0,0];
  if(mode!=='collision'){
    const h=mode!=='erased' && a.h ? a.h : Array(w.z[0].length).fill(0);
    const x=[...moves.map((_,i)=>Number(i===a.move)),1];
    const u=x.concat(h);
    const z=mul(u,w.z).map(sigmoid),r=mul(u,w.r).map(sigmoid);
    const n=mul(x.concat(h.map((v,i)=>v*r[i])),w.n).map(Math.tanh);
    a.h=h.map((v,i)=>z[i]*v+(1-z[i])*n[i]);
    a.risk=mul([1,...a.h],w.out).map(sigmoid);
    cost=a.risk.slice();
    if(mode==='adaptive'){
      // With a zero prior state the reset gate drops out of the GRU.
      const zero=x.concat(Array(h.length).fill(0));
      const update=mul(zero,w.z).map(sigmoid);
      const recent=mul(zero,w.n).map((v,i)=>(1-update[i])*Math.tanh(v));
      const shortRisk=mul([1,...recent],w.out).map(sigmoid);
      const [b,m,c,d]=bundle.gate, confidence=4*(Math.max(...p)-.5);
      a.scales=[2*sigmoid(b+m*confidence),2*sigmoid(c+d*confidence)];
      cost=cost.map((v,i)=>v*a.scales[0]+shortRisk[i]*a.scales[1]);
    }
  }
  if(a.blocked)cost[a.blocked]+=3;
  const q=p.map((v,i)=>v*Math.exp(-bundle.penalty*cost[i]));
  const total=q.reduce((a,b)=>a+b);
  return q.map(v=>v/total);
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
  let p=sim.policy==='random'?Array(5).fill(.2):brain(pixels);
  if(sim.tick && ['adaptive','gru','erased','collision'].includes(sim.policy))p=recurrentChoice(agent,p,sim.policy);
  agent.probs=p;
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
    seed:m.seed,revisits:0,decisions:0,pickups:0,tick:0,history:[{tick:0,food:0,alive:8}],events:['Map '+m.seed+' loaded'],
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
    s.revisits+=Number(a.path.some(([x,y])=>x===a.x&&y===a.y));
    s.decisions++;
    a.path.push([a.x,a.y]);
    if(a.path.length>8)a.path.shift();
    const [dx,dy]=moves[a.action],x=a.x+dx,y=a.y+dy;
    if(x>=0&&y>=0&&x<12&&y<12&&!occupied.has(x+12*y)){
      a.x=x;a.y=y;occupied.add(x+12*y);
    }
    a.move=(a.x===x&&a.y===y)?a.action:0;
    a.blocked=a.move?0:a.action;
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
const paired=['vision','collision','erased','gru','adaptive'];
let sim=initial(1,'adaptive'),timer,peers=[];
function match(){
  peers=paired.map(mode=>mode===sim.policy?sim:initial(sim.episode,mode));
}
match();
function tickAll(){
  if(paired.includes(sim.policy)){
    const active=peers.filter(s=>s.agents.length && s.tick<128);
    if(!active.length){
      sim=initial(sim.episode+1,sim.policy,sim.paused,sim.speed);match();return;
    }
    for(const s of active)advance(s);
    return;
  }
  if(sim.tick===128||!sim.agents.length){
    sim=advance(sim);match();return;
  }
  advance(sim);
}

function draw(){
  clearTimeout(timer);
  show(sim);
  $('paired').hidden=!paired.includes(sim.policy);
  $('scores').innerHTML=peers.map((s,i)=>'<div class="row" style="padding:5px 0;color:'+(s===sim?'#b9f57d':'#c0cbd7')+'"><span>'+['Vision','Collision','Cleared','GRU','Adaptive'][i]+'</span><output>'+s.pickups+' · '+(s.decisions?Math.round(100*s.revisits/s.decisions)+'%':'—')+'</output></div>').join('');
  if(!sim.paused)timer=setTimeout(()=>{tickAll();draw()},1000/sim.speed);
}
function control(d){
  if(d.policy && paired.includes(d.policy) && paired.includes(sim.policy)){
    const dest=peers[paired.indexOf(d.policy)];
    dest.paused=sim.paused;dest.speed=sim.speed;sim=dest;draw();return;
  }
  if(d.policy||d.reset)sim=initial(sim.episode,d.policy||sim.policy,sim.paused,sim.speed);
  if(d.reset||d.policy)match();
  if(d.speed)sim.speed=d.speed;
  if(d.paused!==undefined)sim.paused=d.paused;
  if(d.step){sim.paused=true;tickAll()}
  draw();
}
