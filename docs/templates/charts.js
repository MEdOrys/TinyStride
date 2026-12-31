const el=id=>document.getElementById(id);
const SENSOR={FUSION:['Both sensors','var(--fusion)','o'],ACC:['Accelerometer','var(--acc)','s'],GYRO:['Gyroscope','var(--gyro)','t']};
const name=s=>SENSOR[s][0], int=v=>Number(v).toLocaleString('en-US'), kib=b=>(b/1024).toFixed(2);
const pct=(v,n=2)=>(100*v).toFixed(n)+'%', signed=(v,n=2)=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(n), pp=(v,n=2)=>signed(100*v,n);
const range=(a,b,f=pct)=>f(a)+(f===pct?' – ':' to ')+f(b), tag=s=>'<i class="dot '+s+'"></i>'+name(s);

/* Small SVG vocabulary shared by every chart */
const text=(x,y,s,a='middle',c='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'" class="'+c+'">'+s+'</text>';
const line=(x,y,u,v,c='var(--line)',w=1,d='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>';
const path=(p,c,w=2,d='')=>'<polyline fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" stroke-dasharray="'+d+'" points="'+p.map(q=>q.join()).join(' ')+'"/>';
function mark(shape,x,y,r,c,open,tip='',more=''){
 const look=' fill="'+(open?'var(--paper)':c)+'" stroke="'+(open?c:'var(--paper)')+'" stroke-width="'+(open?2:1.5)+'"'+(tip?' data-tip="'+tip+'"':'')+' '+more;
 if(shape==='s')return '<rect x="'+(x-r*.9)+'" y="'+(y-r*.9)+'" width="'+r*1.8+'" height="'+r*1.8+'"'+look+'/>';
 if(shape==='t')return '<path d="M'+x+' '+(y-r*1.15)+'L'+(x+r*1.1)+' '+(y+r*.85)+'H'+(x-r*1.1)+'Z"'+look+'/>';
 return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'"'+look+'/>';
}
/* Axes: o = {W,H,l,r,t,b, x:[lo,hi], y:[lo,hi], xt,yt, xf,yf, xl,yl, zero} */
function axes(o){
 o={l:54,r:16,t:30,b:50,xf:String,yf:String,...o};
 const X=v=>o.l+(o.W-o.l-o.r)*(v-o.x[0])/(o.x[1]-o.x[0]), Y=v=>o.H-o.b-(o.H-o.t-o.b)*(v-o.y[0])/(o.y[1]-o.y[0]);
 let s='';
 for(const v of o.yt)s+=line(o.l,Y(v),o.W-o.r,Y(v),v===0&&o.zero?'var(--ink)':'var(--line)')+text(o.l-9,Y(v)+5,o.yf(v),'end');
 for(const v of o.xt)s+=text(X(v),o.H-o.b+22,o.xf(v));
 s+=text(0,14,o.yl,'start','axis')+text(o.W-o.r,o.H-4,o.xl,'end','axis');
 return {X,Y,s,W:o.W,H:o.H};
}
const charts=new Map();
function chart(id,label,draw){charts.set(id,[label,draw]);paint(id)}
function paint(id){
 const [label,draw]=charts.get(id),box=el(id),W=Math.max(280,box.clientWidth),r=draw(W);
 box.innerHTML='<svg role="img" aria-label="'+label+'" viewBox="0 0 '+W+' '+r.H+'" style="height:'+r.H+'px">'+r.s+'</svg>';
}
let seen=innerWidth;addEventListener('resize',()=>{if(innerWidth!==seen){seen=innerWidth;hide();for(const k of charts.keys())paint(k)}});

/* One tooltip for every mark that carries data-tip */
const tip=document.createElement('div');tip.id='tip';tip.hidden=true;document.body.append(tip);
const hide=()=>{tip.hidden=true};
addEventListener('pointerover',e=>{
 const t=e.target.closest?.('[data-tip]');if(!t)return hide();
 tip.textContent=t.dataset.tip;tip.hidden=false;
 const b=t.getBoundingClientRect(),x=b.left+b.width/2;
 tip.style.left=scrollX+Math.max(8,Math.min(document.documentElement.clientWidth-tip.offsetWidth-8,x-tip.offsetWidth/2))+'px';
 tip.style.top=scrollY+(b.top>tip.offsetHeight+14?b.top-tip.offsetHeight-9:b.bottom+9)+'px';
});

/* Segmented choice. options: [[value,label],...] */
function choice(id,title,options,act,pick=options[0][0]){
 el(id).innerHTML='<legend>'+title+'</legend><div class="seg">'+options.map(([v,t])=>'<label><input type="radio" name="'+id+'" value="'+v+'"'+(String(v)===String(pick)?' checked':'')+'>'+t+'</label>').join('')+'</div>';
 el(id).onchange=act;
}
const chosen=id=>el(id).querySelector(':checked').value;

/* Table. cols: [heading, cell(row), sort value(row)?] */
const order={};
function table(id,cols,rows,label){
 const o=order[id], data=o?[...rows].sort((a,b)=>{const p=cols[o.i][2](a),q=cols[o.i][2](b);return (p>q?1:p<q?-1:0)*o.d}):rows;
 el(id).innerHTML='<table><thead><tr>'+cols.map(([h,,k],i)=>'<th scope="col"'+(o&&o.i===i?' aria-sort="'+(o.d>0?'ascending':'descending')+'"':'')+'>'+(k?'<button type="button" data-i="'+i+'">'+h+'</button>':h)+'</th>').join('')+'</tr></thead><tbody>'+data.map(r=>'<tr>'+cols.map(c=>'<td>'+c[1](r)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
 el(id).tabIndex=0;el(id).setAttribute('role','region');el(id).setAttribute('aria-label',label);
 el(id).onclick=e=>{const i=e.target.dataset.i;if(i===undefined)return;const p=order[id];order[id]={i:+i,d:p&&p.i===+i?-p.d:1};table(id,cols,rows,label);el(id).querySelector('[data-i="'+i+'"]').focus()};
}

/* Charts used on more than one page */
const RATES=[2,5,10,20], place=i=>i;
function rateChart(rows,W){
 const H=Math.min(400,Math.max(300,W*.6)),lab=W>520,a=axes({W,H,r:lab?116:12,x:[-.25,3.25],y:[.55,.9],xt:[0,1,2,3],yt:[.6,.7,.8,.9],xf:i=>RATES[i],yf:v=>Math.round(100*v),yl:'Macro F1 (%)',xl:'Sampling rate (Hz)'});
 let s=a.s;
 ['GYRO','ACC','FUSION'].forEach((k,j)=>{
  const [n,c,m]=SENSOR[k],d=rows.filter(r=>r.sensor===k).sort((p,q)=>p.rate_hz-q.rate_hz);if(!d.length)return;
  const x=r=>a.X(RATES.indexOf(r.rate_hz)+(j-1)*.07);
  s+=path(d.map(r=>[x(r),a.Y(r.oof_f1)]),c);
  d.forEach(r=>s+=line(x(r),a.Y(r.ci_low),x(r),a.Y(r.ci_high),c,1.5)+mark(m,x(r),a.Y(r.oof_f1),6,c,false,n+', '+r.rate_hz+' Hz '+r.precision+'\n'+pct(r.oof_f1)+' (95% CI '+range(r.ci_low,r.ci_high)+')\n'+int(r.macs)+' MACs'));
  if(lab)s+=text(W-104,a.Y(d.at(-1).oof_f1)+(k==='FUSION'?-5:k==='ACC'?14:5),n,'start','strong');
 });
 return {H,s};
}
const sensorKey=(list=['FUSION','ACC','GYRO'])=>'<ul class="key">'+list.map(k=>'<li><svg viewBox="0 0 30 14">'+line(0,7,30,7,SENSOR[k][1],2)+mark(SENSOR[k][2],15,7,5,SENSOR[k][1])+'</svg>'+name(k)+'</li>').join('')+'</ul>';
function gapChart(pairs,W){
 const lo=Math.max(0,Math.min(.7,Math.floor(Math.min(...pairs.flat())*10)/10)),H=66+pairs.length*44,l=58,r=72,X=v=>l+(W-l-r)*(v-lo)/(1-lo);
 let s=text(0,14,'Outer fold','start','axis')+text(W,14,'Gap (pp)','end','axis');
 for(let k=Math.round(lo*10);k<=10;k++)s+=line(X(k/10),26,X(k/10),H-42)+text(X(k/10),H-22,k*10);
 s+=text(W-r,H-2,'Macro F1 (%)','end','axis');
 pairs.forEach(([v,t],i)=>{const y=48+44*i;
  s+=text(0,y+5,'Fold '+(i+1),'start')+line(X(v),y,X(t),y,'var(--faint)',4)+mark('o',X(v),y,7,'var(--ink)',true,'Fold '+(i+1)+', validation\n'+pct(v))+mark('o',X(t),y,7,'var(--fusion)',false,'Fold '+(i+1)+', test\n'+pct(t))+text(W,y+5,pp(v-t),'end','strong')});
 return {H,s};
}
const gapKey='<ul class="key"><li><svg viewBox="0 0 30 14">'+mark('o',15,7,5,'var(--ink)',true)+'</svg>Validation people</li><li><svg viewBox="0 0 30 14">'+mark('o',15,7,6,'var(--fusion)')+'</svg>Test people</li></ul>';
function gainChart(rows,folds,W){
 const H=Math.min(380,Math.max(290,W*.52)),slim=W<460,a=axes({W,H,x:[slim?-.75:-.5,3.5],y:[-.06,.07],xt:[0,1,2,3],yt:[-.06,-.04,-.02,0,.02,.04,.06],xf:i=>RATES[i],yf:v=>v?signed(100*v,0):'0',yl:'Gain in macro F1 (pp)',xl:'Sampling rate (Hz)',zero:true});
 let s=a.s;
 rows.forEach(r=>{const i=RATES.indexOf(r.rate_hz),x=a.X(i),y=a.Y(r.delta),sure=r.ci_low>0||r.ci_high<0;
  folds.filter(f=>f.rate_hz===r.rate_hz).forEach(f=>s+=mark('o',x+(slim?9+f.fold*4:22+f.fold*5),a.Y(f.delta),3.5,'var(--faint)',false,'Fold '+f.fold+', '+r.rate_hz+' Hz\n'+pp(f.delta)+' pp'));
  s+=line(x,a.Y(r.ci_low),x,a.Y(r.ci_high),'var(--fusion)',2.5)+mark('o',x,y,7,'var(--fusion)',!sure,r.rate_hz+' Hz '+r.precision+'\n'+pp(r.delta)+' pp (95% CI '+range(r.ci_low,r.ci_high,pp)+')')+text(x-13,y+5,pp(r.delta),'end','strong')});
 return {H,s};
}
const LINES=[['ACC',5],['ACC',20],['FUSION',5],['FUSION',20]];
const lineKey='<ul class="key">'+LINES.map(([k,h])=>'<li><svg viewBox="0 0 30 14">'+line(0,7,30,7,SENSOR[k][1],2,h===20?'5 4':'')+mark(SENSOR[k][2],15,7,4.5,SENSOR[k][1],h===20)+'</svg>'+name(k)+', '+h+' Hz</li>').join('')+'</ul>';
function disturbChart(rows,ticks,xl,W){
 const n=ticks.length,lo=Math.floor(10*Math.min(...rows.map(r=>r.ci_low)))/10,H=Math.min(420,Math.max(300,W*.52)),a=axes({W,H,x:[-.3,n-.7],y:[lo,.9],xt:ticks.map((_,i)=>i),yt:[.2,.3,.4,.5,.6,.7,.8,.9].filter(v=>v>lo-.01),xf:i=>ticks[i],yf:v=>Math.round(100*v),yl:'Macro F1 (%)',xl});
 let s=a.s;
 LINES.forEach(([k,h],j)=>{const [n0,c,m]=SENSOR[k],d=rows.filter(r=>r.sensor===k&&r.rate_hz===h).sort((p,q)=>p.level-q.level);
  const pts=[[d[0].clean_f1],...d.map(r=>[r.f1,r.ci_low,r.ci_high,r.change])].map((q,i)=>[a.X(i)+(j-1.5)*6,...q]);
  s+=path(pts.map(q=>[q[0],a.Y(q[1])]),c,2,h===20?'6 5':'');
  pts.forEach((q,i)=>{if(i)s+=line(q[0],a.Y(q[2]),q[0],a.Y(q[3]),c,1.5);s+=mark(m,q[0],a.Y(q[1]),5,c,h===20,n0+', '+h+' Hz at '+ticks[i].toLowerCase()+'\n'+pct(q[1])+(i?' ('+pp(q[4])+' pp)':''))})});
 return {H,s};
}
