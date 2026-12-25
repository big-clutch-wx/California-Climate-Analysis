"""
plume.py - member plume: every ensemble member's running precipitation total, with the 10-90% and
25-75% bands, mean and median. Hovering (or tapping) near a line highlights it and shows its total.

Plotly cannot highlight a line on hover inside Streamlit, so this is a small canvas chart in an iframe.
It loads nothing from other sites.

steps(raw, daily)         hourly members -> 6-hourly running totals on the page's own days (inches)
show(st, steps, ...)      draw it. steps: {model: DataFrame[time x member]}; more than one = the blend
"""
import json
import re

import numpy as np
import pandas as pd

MM_PER_INCH = 25.4
STEP_H = 6
MODEL_COLORS = {"WN2": "#2f6fde", "EPS": "#e07b12", "AIFS-ENS": "#1f9d61"}
SITE = "caclimateanalysis.streamlit.app"


def member_label(name):
    """'precipitation_member07' -> 'M07'; the control run -> 'CONT', as in the member matrix."""
    if "control" in str(name).lower():
        return "CONT"
    m = re.search(r"(\d+)$", str(name))
    return f"M{int(m.group(1)):02d}" if m else str(name)


def steps(raw, daily):
    """Running total per member (inches) every 6 h from the first complete day.

    raw: hourly long frame (member, time, grid_index, precip_mm), averaged here over grid cells.
    daily: the daily totals made from it. Only its days count, so each line ends on the same total as
    the rest of the page."""
    days = pd.DatetimeIndex(sorted(pd.to_datetime(daily["date"]).unique()))
    t = pd.to_datetime(raw["time"])
    use = raw["precip_mm"].notna().to_numpy() & t.dt.normalize().isin(days).to_numpy()
    wide = raw.loc[use].groupby(["time", "member"])["precip_mm"].mean().unstack("member").sort_index()
    cum = np.vstack([np.zeros(wide.shape[1]), np.nancumsum(wide.to_numpy(), axis=0)]) / MM_PER_INCH
    at = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq=f"{STEP_H}h")
    n = np.searchsorted(wide.index.to_numpy(), at.to_numpy(), side="left")     # hours counted by each time
    return pd.DataFrame(cum[n], index=at, columns=list(wide.columns))


def _wquantile(v, w, qs):
    o = np.argsort(v)
    pos = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(qs, pos, v[o])


def combine(by_model):
    """(times, values [member, time], weights, [(model, label)]) over the days every model has."""
    start = max(df.index[0] for df in by_model.values())
    end = min(df.index[-1] for df in by_model.values())
    vals, wts, names = [], [], []
    for model, df in by_model.items():
        sub = df.loc[start:end]
        sub = sub - sub.iloc[0]
        order = sorted(sub.columns, key=lambda c: (member_label(c) != "CONT", member_label(c)))
        vals.append(sub[order].to_numpy().T)
        wts.append(np.full(len(order), 1.0 / (len(by_model) * len(order))))
        names += [(model, member_label(c)) for c in order]
    return sub.index, np.vstack(vals), np.concatenate(wts), names


def summary(v, w):
    """mean and 10/25/50/75/90th percentiles at each time. The blend's are weighted, as elsewhere."""
    mean = w @ v / w.sum()
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    if np.allclose(w, w[0]):
        q = np.quantile(v, qs, axis=0)
    else:
        q = np.array([_wquantile(v[:, k], w, qs) for k in range(v.shape[1])]).T
    return mean, q


def chances(final, w):
    """Four totals worth quoting for this forecast, with the % of members that reach each."""
    ladder = np.array([0.01, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100])
    lo, hi = _wquantile(final, w, [0.05, 0.97])
    i = int(np.clip(np.searchsorted(ladder, lo, side="right") - 1, 0, len(ladder) - 4))
    j = int(max(np.searchsorted(ladder, hi, side="right") - 1, i + 3))
    pick = sorted({int(round(x)) for x in np.linspace(i, j, 4)})
    return [[f"{ladder[k]:g}", round(float(w[final >= ladder[k]].sum() / w.sum() * 100))] for k in pick]


def payload(by_model, title, note="", what="precipitation", phone=False):
    t, v, w, names = combine(by_model)
    mean, q = summary(v, w)
    r = lambda a: np.round(a, 3).tolist()  # noqa: E731
    models = list(by_model)
    last = t[-1] - pd.Timedelta(days=1)
    return dict(
        title=title, note=note, what=what, phone=bool(phone), site=SITE, blend=len(models) > 1,
        day=[f"{x:%a} {x.month}/{x.day}" if x.hour == 0 else "" for x in t],
        when=[f"{x:%a} {x:%b} {x.day}, {x.hour % 12 or 12} {'AM' if x.hour < 12 else 'PM'}" for x in t],
        v=r(v), names=[f"{m} {n}" if len(models) > 1 else n for m, n in names],
        model=[models.index(m) for m, _ in names], models=models,
        colors=[MODEL_COLORS.get(m, "#777777") for m in models],
        mean=r(mean), p10=r(q[0]), p25=r(q[1]), med=r(q[2]), p75=r(q[3]), p90=r(q[4]),
        lo=r(v.min(axis=0)), hi=r(v.max(axis=0)),
        through=f"{last:%b} {last.day}", chance=chances(v[:, -1], w))


def html(data):
    # "</" would end the script early if it ever appeared in a name
    return _HTML.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))


def show(st, by_model, title, note="", what="precipitation", phone=False):
    page = html(payload(by_model, title, note, what, phone))
    height = 520 if phone else 640
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:                                                    # Streamlit before st.iframe
        import streamlit.components.v1 as components
        components.html(page, height=height)


_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;overflow:hidden;background:transparent;
 font-family:"Source Sans Pro","Source Sans 3",-apple-system,"Segoe UI",Roboto,sans-serif}
#w{position:relative;width:100%;height:calc(100% - 38px)}
canvas{display:block;width:100%;height:100%;touch-action:pan-y;cursor:crosshair}
#tip{position:absolute;display:none;pointer-events:none;background:#16181d;color:#fff;border-radius:7px;
 padding:8px 11px;font-size:13px;line-height:1.45;box-shadow:0 3px 14px rgba(0,0,0,.35);white-space:nowrap;
 border:1px solid rgba(255,255,255,.16);font-variant-numeric:tabular-nums}
#tip .h{font-weight:700;font-size:15px;display:flex;align-items:center;gap:7px;margin:1px 0 3px}
#tip .s{width:11px;height:11px;border-radius:50%;flex:none}
#tip .r{display:flex;justify-content:space-between;gap:18px}#tip .r span:first-child{opacity:.72}
#b{height:38px;display:flex;align-items:center;gap:12px;font-size:12.5px}
button{font:inherit;padding:4px 11px;border-radius:7px;background:transparent;color:inherit;cursor:pointer;
 border:1px solid currentColor;opacity:.8}button:hover,button:focus-visible{opacity:1}
#k{opacity:.65}</style></head><body>
<div id="w"><canvas id="c" role="img"></canvas><div id="tip"></div></div>
<div id="b"><button id="png">Save as image (PNG)</button><span id="k"></span></div>
<script>
const D=/*DATA*/null;
const c=document.getElementById('c'),g=c.getContext('2d'),tip=document.getElementById('tip'),W=document.getElementById('w');
const N=D.day.length,HI='#e8590c',MEAN=['#1d4ed8','#6ea0ff'],MED=['#0f8f7d','#2dd4bf'];
let dark=false,bg='#ffffff',hot=null,pin=null,box=null,w=0,h=0,scale=0;
document.getElementById('k').textContent=D.phone?'Tap a line to highlight it':'Hover a line to highlight it, click to keep it';
c.setAttribute('aria-label',D.title+'. Mean '+D.mean[N-1].toFixed(1)+' in, median '+D.med[N-1].toFixed(1)+' in through '+D.through+'.');
function theme(){            // follow the page's light or dark theme
 let col=null;try{col=parent.getComputedStyle(parent.document.querySelector('.stApp')||parent.document.body).backgroundColor}catch(e){}
 let m=col&&col.match(/[\d.]+/g);
 if(!m||(m.length>3&&+m[3]===0)){const d=matchMedia('(prefers-color-scheme: dark)').matches;m=d?[14,17,23]:[255,255,255]}
 const b='rgb('+m.slice(0,3).join(',')+')';if(b===bg&&theme.done)return false;
 theme.done=1;bg=b;dark=(.299*m[0]+.587*m[1]+.114*m[2])<128;document.body.style.color=dark?'#e8eaed':'#262a33';return true}
const rgba=(x,a)=>'rgba('+[1,3,5].map(i=>parseInt(x.substr(i,2),16)).join(',')+','+a+')';
const font=(s,b)=>(b?'600 ':'')+s+'px "Source Sans Pro","Source Sans 3",-apple-system,"Segoe UI",Roboto,sans-serif';
const fmt=v=>v>=10?v.toFixed(1):v.toFixed(2);
function step(max,n){const r=max/n,p=Math.pow(10,Math.floor(Math.log10(r)));for(const m of [1,2,2.5,5,10])if(m*p>=r)return m*p}
function wrap(t,max){const o=[];let l='';for(const q of t.split(' ')){const s=l?l+' '+q:q;if(l&&g.measureText(s).width>max){o.push(l);l=q}else l=s}o.push(l);return o}
const series=k=>k==='mean'?D.mean:k==='med'?D.med:D.v[k];
const nameOf=k=>k==='mean'?(D.blend?'Blend mean':'Mean'):k==='med'?(D.blend?'Blend median':'Median'):D.names[k];
const colOf=k=>k==='mean'?MEAN[+dark]:k==='med'?MED[+dark]:HI;
function draw(sel,cursor){
 const r=scale||devicePixelRatio||1;w=W.clientWidth;h=W.clientHeight;if(!w||!h)return;
 if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
 g.setTransform(r,0,0,r,0,0);g.fillStyle=bg;g.fillRect(0,0,w,h);
 const small=w<620,ink=dark?'#f1f3f5':'#1b1f27',soft=dark?'#aab1bd':'#5b6472',grid=dark?'rgba(255,255,255,.10)':'rgba(30,41,80,.10)';
 g.textBaseline='alphabetic';g.textAlign='left';
 let y=small?16:19;g.font=font(small?14:16,1);g.fillStyle=ink;
 for(const l of wrap(D.title,w-8)){g.fillText(l,4,y);y+=small?18:20}
 g.font=font(small?11.5:12.5);g.fillStyle=soft;
 if(D.note){for(const l of wrap(D.note,w-8)){g.fillText(l,4,y);y+=16}}
 // legend, wrapped to the width
 const last=N-1,items=[['band',.16,'10–90%'],['band',.36,'25–75%'],['line',MEAN[+dark],nameOf('mean')+' ('+fmt(D.mean[last])+')'],
  ['dash',MED[+dark],nameOf('med')+' ('+fmt(D.med[last])+')']];
 if(D.blend)D.models.forEach((m,i)=>items.push(['thin',D.colors[i],m]));else items.push(['thin',dark?'#9aa3b2':'#8a93a3','Members']);
 let x=4;y+=2;
 const place=wd=>{if(x>4&&x+wd>w-4){x=4;y+=17}};
 for(const [k,a,t] of items){const wd=24+g.measureText(t).width+14;place(wd);
  if(k==='band'){g.fillStyle=rgba(MEAN[+dark],a);g.fillRect(x,y-9,17,10)}
  else{g.strokeStyle=a;g.lineWidth=k==='thin'?1.4:2.6;g.setLineDash(k==='dash'?[5,3]:[]);g.beginPath();g.moveTo(x,y-4);g.lineTo(x+18,y-4);g.stroke();g.setLineDash([])}
  g.fillStyle=k==='line'||k==='dash'?a:soft;g.fillText(t,x+23,y);x+=wd}
 g.fillStyle=soft;const ch='Through '+D.through+': '+D.chance.map(q=>'≥'+q[0]+' in '+q[1]+'%').join(' · ');
 place(g.measureText(ch).width);for(const [i,l] of wrap(ch,w-8).entries()){if(i){x=4;y+=16}g.fillText(l,x,y)}
 const top=y+14,bot=h-(small?38:40),max=Math.max(D.hi[last],.05)*1.07,s=step(max,small?5:6);
 g.font=font(small?11.5:12.5);const lab=v=>String(+v.toFixed(3));
 let left=0;for(let v=0;v<=max;v+=s)left=Math.max(left,g.measureText(lab(v)).width);left+=12;
 const right=w-6,X=i=>left+i*(right-left)/(N-1),Y=v=>bot-v/max*(bot-top);box={left,right,top,bot,X,Y,max};
 const days=D.day.map((d,i)=>d?i:-1).filter(i=>i>=0),every=Math.max(1,Math.ceil((small?52:74)/((right-left)/Math.max(1,days.length-1))));
 g.strokeStyle=grid;g.lineWidth=1;g.fillStyle=soft;g.textAlign='right';
 for(let v=0;v<=max;v+=s){const q=Math.round(Y(v))+.5;g.beginPath();g.moveTo(left,q);g.lineTo(right,q);g.stroke();g.fillText(lab(v),left-7,q+4)}
 days.forEach((i,n)=>{const q=Math.round(X(i))+.5;if(n%every)return;g.beginPath();g.moveTo(q,top);g.lineTo(q,bot);g.stroke();
  const tx=small?D.day[i].split(' ')[1]:D.day[i],tw=g.measureText(tx).width;g.textAlign='center';g.fillText(tx,Math.min(Math.max(q,left+tw/2-6),w-tw/2-1),bot+16)});
 g.strokeStyle=dark?'rgba(255,255,255,.2)':'rgba(30,41,80,.2)';g.strokeRect(left+.5,top+.5,right-left-1,bot-top-1);
 const path=a=>{g.beginPath();a.forEach((v,i)=>i?g.lineTo(X(i),Y(v)):g.moveTo(X(i),Y(v)))};
 const band=(a,b,o)=>{path(b);for(let i=N-1;i>=0;i--)g.lineTo(X(i),Y(a[i]));g.closePath();g.fillStyle=rgba(MEAN[+dark],o);g.fill()};
 band(D.p10,D.p90,.16);band(D.p25,D.p75,.24);
 g.lineJoin='round';g.lineWidth=1;const dim=sel===null?1:.55;
 D.v.forEach((a,k)=>{g.strokeStyle=D.blend?rgba(D.colors[D.model[k]],(dark?.34:.30)*dim):(dark?'rgba(200,208,222,'+.30*dim+')':'rgba(70,80,100,'+.26*dim+')');path(a);g.stroke()});
 g.lineWidth=2.6;g.strokeStyle=MEAN[+dark];path(D.mean);g.stroke();
 g.setLineDash([7,4]);g.lineWidth=2.4;g.strokeStyle=MED[+dark];path(D.med);g.stroke();g.setLineDash([]);
 if(cursor!=null){g.strokeStyle=dark?'rgba(255,255,255,.4)':'rgba(30,41,80,.35)';g.lineWidth=1;g.beginPath();g.moveTo(X(cursor),top);g.lineTo(X(cursor),bot);g.stroke()}
 if(sel!==null){const a=series(sel),col=colOf(sel);path(a);g.strokeStyle=bg;g.lineWidth=6.5;g.stroke();
  if(sel==='med')g.setLineDash([7,4]);g.strokeStyle=col;g.lineWidth=3.4;g.stroke();g.setLineDash([]);
  if(cursor!=null){g.beginPath();g.arc(X(cursor),Y(a[cursor]),5,0,7);g.fillStyle=col;g.fill();g.strokeStyle=bg;g.lineWidth=2;g.stroke()}
  // name the line at its end, so a saved image says which one it is
  const t=nameOf(sel)+': '+fmt(a[last])+' in';g.font=font(small?12.5:14,1);g.textAlign='right';
  let q=Y(a[last])-9;if(q<top+15)q=Y(a[last])+19;g.lineWidth=4;g.strokeStyle=bg;g.strokeText(t,right-7,q);g.fillStyle=col;g.fillText(t,right-7,q)}
 g.font=font(11);g.fillStyle=soft;g.textAlign='left';g.fillText(D.site,4,h-5);
 g.textAlign='right';g.fillText('Pacific time',right,h-5)}
function near(px,py){     // time under the pointer, and the closest line there
 const i=Math.max(0,Math.min(N-1,Math.round((px-box.left)/(box.right-box.left)*(N-1))));
 const f=Math.max(0,Math.min(N-1,(px-box.left)/(box.right-box.left)*(N-1))),a=Math.floor(f),b=Math.min(N-1,a+1);
 const d=s=>{ // distance to the line itself, so steep parts are as easy to hit as flat ones
  let m=1e9;for(let j=Math.max(0,a-1);j<=Math.min(N-2,b);j++){const x0=box.X(j),y0=box.Y(s[j]),dx=box.X(j+1)-x0,dy=box.Y(s[j+1])-y0,
   t=Math.max(0,Math.min(1,((px-x0)*dx+(py-y0)*dy)/(dx*dx+dy*dy)));m=Math.min(m,Math.hypot(px-x0-t*dx,py-y0-t*dy))}return m};
 let k=null,m=D.phone?34:26;D.v.forEach((s,n)=>{const q=d(s);if(q<m){m=q;k=n}});
 for(const n of ['med','mean']){const q=d(series(n));if(q<8&&q<m+5){m=q-5;k=n}}   // the thick lines win close calls
 return [i,k]}
const row=(a,b)=>'<div class="r"><span>'+a+'</span><span>'+b+'</span></div>';
const esc=s=>s.replace(/[&<>]/g,q=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[q]));
function info(i,k,px,py){
 let t='<div>'+D.when[i]+'</div>';
 if(k!==null)t+='<div class="h"><i class="s" style="background:'+(typeof k==='number'?HI:colOf(k))+'"></i>'+esc(nameOf(k))+': '+fmt(series(k)[i])+' in</div>';
 if(k!=='mean')t+=row('Mean',fmt(D.mean[i])+' in');if(k!=='med')t+=row('Median',fmt(D.med[i])+' in');
 t+=row('10–90%',fmt(D.p10[i])+'–'+fmt(D.p90[i])+' in')+row('25–75%',fmt(D.p25[i])+'–'+fmt(D.p75[i])+' in')+row('Lowest / highest',fmt(D.lo[i])+' / '+fmt(D.hi[i])+' in');
 tip.innerHTML=t;tip.style.display='block';const tw=tip.offsetWidth,th=tip.offsetHeight;
 let x=px+18;if(x+tw>w-4)x=px-tw-18;x=Math.max(4,Math.min(x,w-tw-4));
 let y=py-th-14;if(y<4)y=py+18;tip.style.left=x+'px';tip.style.top=Math.max(4,Math.min(y,h-th-4))+'px'}
function at(e){const r=c.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
const inside=(x,y)=>box&&x>=box.left-12&&x<=box.right+12&&y>=box.top-12&&y<=box.bot+12;
function move(e){const [x,y]=at(e);if(!inside(x,y)){leave();return}
 const [i,k]=near(x,y);hot=k;draw(k===null?pin:k,i);info(i,k===null?pin:k,x,y)}
function leave(){hot=null;tip.style.display='none';draw(pin,null)}
c.addEventListener('pointermove',e=>{if(e.pointerType!=='touch'||e.buttons)move(e)});
c.addEventListener('pointerleave',e=>{if(e.pointerType!=='touch')leave()});
c.addEventListener('pointerdown',e=>{if(e.pointerType==='touch')move(e)});
c.addEventListener('click',e=>{const [x,y]=at(e);if(!inside(x,y)){pin=null;leave();return}
 const [i,k]=near(x,y);pin=k===pin?null:k;draw(pin,i);info(i,k,x,y)});
document.getElementById('png').addEventListener('click',()=>{scale=Math.max(2,devicePixelRatio||1);draw(pin,null);tip.style.display='none';
 const a=document.createElement('a');a.download=D.title.toLowerCase().replace(/[^a-z0-9]+/g,'_').replace(/^_|_$/g,'').slice(0,70)+'_plume.png';
 a.href=c.toDataURL('image/png');scale=0;draw(pin,null);document.body.appendChild(a);a.click();a.remove()});
new ResizeObserver(()=>{draw(pin,null);tip.style.display='none'}).observe(W);
theme();draw(null,null);setInterval(()=>{if(theme())draw(pin,null)},1200);
</script></body></html>"""
