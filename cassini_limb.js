// Cassini limb test (PRL paper, "Real images: Saturn from Cassini").
// Run in the browser console on https://opus.pds-rings.seti.org (same origin as the PDS holdings):
//   await runAll()
// It fetches the calibrated wide-angle frames, extracts the sunlit limb, fits a conic and compares
// kappa(f) with the value predicted from the 1-bar spheroid seen from the spacecraft position.

const IDS = ['co-iss-w1567783608','co-iss-w1568759274','co-iss-w1476813509','co-iss-w1837733399',
             'co-iss-w1839816740','co-iss-w1840418559','co-iss-w1789061728','co-iss-w1774983931'];
const AEQ = 60268, CPO = 54364, F_MM = 200.77, PIX_MM = 0.012;

function jacobiEig(A){ const n=A.length, a=A.map(r=>r.slice()); const V=a.map((_,i)=>a.map((_,j)=>i===j?1:0));
  for(let sw=0;sw<100;sw++){ let off=0; for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)off+=a[i][j]**2; if(off<1e-30)break;
    for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){ if(Math.abs(a[p][q])<1e-300)continue; const th=(a[q][q]-a[p][p])/(2*a[p][q]);
      const t=Math.sign(th||1)/(Math.abs(th)+Math.sqrt(th*th+1)), c=1/Math.sqrt(t*t+1), s=t*c;
      for(let k=0;k<n;k++){const x=a[k][p],y=a[k][q];a[k][p]=c*x-s*y;a[k][q]=s*x+c*y;}
      for(let k=0;k<n;k++){const x=a[p][k],y=a[q][k];a[p][k]=c*x-s*y;a[q][k]=s*x+c*y;}
      for(let k=0;k<n;k++){const x=V[k][p],y=V[k][q];V[k][p]=c*x-s*y;V[k][q]=s*x+c*y;} } }
  return {vals:a.map((r,i)=>r[i]), vecs:V}; }
function solve(M,b){ const n=b.length, A=M.map((r,i)=>[...r,b[i]]); for(let i=0;i<n;i++){ let p=i; for(let r=i+1;r<n;r++) if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;
  [A[i],A[p]]=[A[p],A[i]]; if(Math.abs(A[i][i])<1e-14) return null; for(let r=0;r<n;r++){ if(r===i)continue; const f=A[r][i]/A[i][i]; for(let c=i;c<=n;c++)A[r][c]-=f*A[i][c]; } } return A.map((r,i)=>r[n]/r[i]); }
const conic5 = P => { const s=solve(P.map(([x,y])=>[x*x,x*y,y*y,x,y]),[1,1,1,1,1]); return s?[...s,-1]:null; };
function conicLS(P){ const S=Array.from({length:6},()=>Array(6).fill(0)); for(const [x,y] of P){ const r=[x*x,x*y,y*y,x,y,1]; for(let i=0;i<6;i++)for(let j=0;j<6;j++)S[i][j]+=r[i]*r[j]; }
  const e=jacobiEig(S); let k=0; for(let i=1;i<6;i++) if(e.vals[i]<e.vals[k])k=i; return e.vecs.map(r=>r[k]); }
function ellParams([A,B,C,D,E,F]){ const det=4*A*C-B*B; if(det<=0) return null; const x0=(B*E-2*C*D)/det, y0=(B*D-2*A*E)/det;
  const k=-(A*x0*x0+B*x0*y0+C*y0*y0+D*x0+E*y0+F), e=jacobiEig([[A,B/2],[B/2,C]]); if(k/e.vals[0]<=0||k/e.vals[1]<=0) return null;
  const r1=Math.sqrt(k/e.vals[0]), r2=Math.sqrt(k/e.vals[1]); return {x0,y0,a:Math.max(r1,r2),b:Math.min(r1,r2)}; }
const sampson = ([A,B,C,D,E,F],x,y) => Math.abs(A*x*x+B*x*y+C*y*y+D*x+E*y+F)/Math.hypot(2*A*x+B*y+D,B*x+2*C*y+E);

async function load(id){
  const files=(await fetch('/opus/api/files/'+id+'.json').then(r=>r.json())).data[id];
  const md=(await fetch('/opus/api/data.json?'+new URLSearchParams({opusid:id, cols:'opusid,SURFACEGEOsaturn_centerdistance1,SURFACEGEOsaturn_subobserverplanetocentriclatitude1,SURFACEGEOsaturn_centerphaseangle1'})).then(r=>r.json())).page[0];
  const buf=await fetch(files.coiss_calib[0]).then(r=>r.arrayBuffer()); const head=new TextDecoder('latin1').decode(new Uint8Array(buf,0,4096));
  const g=k=>{const m=head.match(new RegExp('\\b'+k+"=\\s*'?([A-Z0-9_.]+)'?")); return m?m[1]:null};
  const LBL=+g('LBLSIZE'), REC=+g('RECSIZE'), NL=+g('NL'), NS=+g('NS'), NLB=+(g('NLB')||0), NBB=+(g('NBB')||0);   // REALFMT='RIEEE': little-endian
  const dv=new DataView(buf), off=LBL+NLB*REC, img=new Float32Array(NL*NS);
  for(let i=0;i<NL;i++) for(let j=0;j<NS;j++) img[i*NS+j]=dv.getFloat32(off+i*REC+NBB+4*j,true);
  return {img,NL,NS,D:+md[1],lat:+md[2]*Math.PI/180,phase:+md[3]};
}

function analyze(fr, seed=1){
  const {img,NL,NS,D,lat}=fr; const f=F_MM/PIX_MM/(1024/NS), cx=(NS-1)/2, cy=(NL-1)/2, sc=NS/2, aexp=f*AEQ/D;
  const s=Float32Array.from(img).sort(), sky=s[Math.floor(0.05*s.length)], p98=s[Math.floor(0.98*s.length)];
  const low=s.slice(0,Math.floor(0.3*s.length)), med=low[low.length>>1], sig=1.4826*low.map(v=>Math.abs(v-med)).sort()[low.length>>1]+1e-9;
  const at=(x,y)=>{const i=Math.floor(y), j=Math.floor(x); if(i<0||j<0||i>=NL-1||j>=NS-1) return NaN; const fy=y-i, fx=x-j;
    return (1-fy)*((1-fx)*img[i*NS+j]+fx*img[i*NS+j+1])+fy*((1-fx)*img[(i+1)*NS+j]+fx*img[(i+1)*NS+j+1]); };
  let rnd=seed*9301+49297; const rand=()=>{rnd=(rnd*9301+49297)%233280; return rnd/233280;};
  const ransac=(P,tol,iters)=>{ let best=null,bn=0; for(let it=0;it<iters;it++){ const q=conic5([0,1,2,3,4].map(()=>P[Math.floor(rand()*P.length)])); if(!q) continue;
    const e=ellParams(q); if(!e||e.a*sc<0.95*aexp||e.a*sc>1.05*aexp||e.a/e.b>1.3) continue; let n=0; for(const [x,y] of P) if(sampson(q,x,y)*sc<tol) n++; if(n>bn){bn=n;best=q;} } return best; };
  // stage 1: rough disk from a low threshold, to get the center
  const t=sky+0.05*(p98-sky); const B=[]; for(let i=1;i<NL-1;i++) for(let j=1;j<NS-1;j++){ const v=img[i*NS+j]; if(v>t&&(img[i*NS+j-1]<t||img[i*NS+j+1]<t||img[(i-1)*NS+j]<t||img[(i+1)*NS+j]<t)) B.push([(j-cx)/sc,(i-cy)/sc]); }
  const step=Math.max(1,Math.floor(B.length/2500)); const q0=ransac(B.filter((_,k)=>k%step===0),1.0,3000); if(!q0) return {err:'stage 1'};
  const e0=ellParams(q0), X0=e0.x0*sc+cx, Y0=e0.y0*sc+cy;
  // stage 2: half-maximum limb crossing along rays, with at least 12 px of dark sky beyond
  const skyT=sky+Math.max(6*sig,0.02*(p98-sky)), pts=[];
  for(let k=0;k<1440;k++){ const th=k*Math.PI/720, dx=Math.cos(th), dy=Math.sin(th); const prof=[]; for(let r=0.8*aexp;r<=1.2*aexp+12;r+=0.25) prof.push([r,at(X0+r*dx,Y0+r*dy)]);
    if(prof.some(p=>isNaN(p[1]))) continue; let idx=-1; for(let i=prof.length-49;i>=0;i--){ if(prof[i][1]>skyT){ let ok=true; for(let j=i+4;j<i+48;j++) if(!(prof[j][1]<skyT)){ok=false;break;} if(ok) idx=i; break; } }
    if(idx<8) continue; const inside=Math.max(...prof.slice(Math.max(0,idx-20),idx+1).map(p=>p[1])); if(inside<sky+0.1*(p98-sky)) continue;
    const lev=sky+0.5*(inside-sky); let r=null; for(let i=Math.max(0,idx-20);i<idx+8;i++) if(prof[i][1]>=lev&&prof[i+1][1]<lev) r=prof[i][0]+0.25*(prof[i][1]-lev)/(prof[i][1]-prof[i+1][1]);
    if(r!==null) pts.push([(X0+r*dx-cx)/sc,(Y0+r*dy-cy)/sc]); }
  if(pts.length<40) return {err:'too few limb points'};
  let q=ransac(pts,0.7,3000); if(!q) return {err:'stage 2'};
  let inl=pts.filter(([x,y])=>sampson(q,x,y)*sc<0.7); q=conicLS(inl); for(let r=0;r<3;r++){ inl=pts.filter(([x,y])=>sampson(q,x,y)*sc<0.5); q=conicLS(inl); }
  const kap=qq=>{ const [A,Bb,C,Dd,E,F]=qq, s2=1/(sc*sc), s1=1/sc, Cm=[[A*s2,Bb*s2/2,Dd*s1/2],[Bb*s2/2,C*s2,E*s1/2],[Dd*s1/2,E*s1/2,F]], K=[f,f,1];
    let ev=jacobiEig(Cm.map((r,i)=>r.map((v,j)=>v*K[i]*K[j]))).vals; if(ev.filter(v=>v>0).length!==2) ev=ev.map(v=>-v); const p=ev.filter(v=>v>0).sort((x,y)=>x-y); return Math.sqrt(p[1]/p[0]); };
  // predicted kappa: tangent cone of the 1-bar spheroid from the spacecraft position
  const O=[D*Math.cos(lat),0,D*Math.sin(lat)], Lam=[AEQ**-2,AEQ**-2,CPO**-2], sg=O.reduce((s,o,i)=>s+o*o*Lam[i],0)-1, u=O.map((o,i)=>o*Lam[i]);
  const mv=jacobiEig([0,1,2].map(i=>[0,1,2].map(j=>(i===j?sg*Lam[i]:0)-u[i]*u[j]))).vals.filter(v=>v>0).sort((x,y)=>x-y);
  let sd=1; const R=()=>{sd=(sd*16807)%2147483647; return sd/2147483647;}; const ks=[]; for(let b=0;b<300;b++) ks.push(kap(conicLS(inl.map(()=>inl[Math.floor(R()*inl.length)]))));
  const mean=ks.reduce((a,b)=>a+b,0)/ks.length; const e=ellParams(q);
  return {n:inl.length, size:e.a*sc/aexp, kappa:kap(q), kappa_sd:Math.sqrt(ks.reduce((a,b)=>a+(b-mean)**2,0)/ks.length), kappa_pred:Math.sqrt(mv[1]/mv[0]), bound:AEQ/CPO};
}

async function runAll(){ const out=[]; for(const id of IDS){ const fr=await load(id); out.push({id, latc:fr.lat*180/Math.PI, phase:fr.phase, ...analyze(fr)}); } console.table(out); return out; }
