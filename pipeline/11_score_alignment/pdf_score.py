"""Stage 11: MusicXML read directly from the vector PDF of a printed score, for the three graded pieces
whose Audiveris recognition lost too many notes (moon, bach, maiden).

The PDFs were engraved by MuseScore, so every notehead, accidental, rest, stem, beam, tie and 8va line is a
font glyph or a vector line with exact coordinates: nothing is recognised from pixels. Pitch comes from the
staff position, clef, key and accidentals; duration from head, stem, flags, beams and dots; onset from the
bar's rhythm (bach: 16 columns; moon: 12 triplet columns; maiden: each staff summed in order, checked to
fill the bar). The printed notes are kept as printed, also where all pianists play another note.

Not written: dynamics, pedal, slurs, fermatas, trill signs, arpeggio signs.

Writes Data/Score/set1_pdf/<same name as set1_xml>.mxl

Usage (from the repository root; needs pymupdf):
  python pipeline/11_score_alignment/pdf_score.py
"""
from __future__ import annotations

import collections as C
import zipfile
from fractions import Fraction as F
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf

R = "Data/Score/set1_split/"
OUT = Path("Data/Score/set1_pdf")
FILES = {'maiden':'05_Badarzewska_The_Maidens_Prayer','moon':'06_Beethoven_Moonlight_Sonata_Op27_No2_Mvt1','bach':'11_Bach_Prelude_in_C_major_BWV846'}
HEAD={0xe0a2:F(4),0xe0a3:F(2),0xe0a4:F(1)}
REST={0xe4e3:F(4),0xe4e4:F(2),0xe4e5:F(1),0xe4e6:F(1,2),0xe4e7:F(1,4)}
def page(p,conv):
    g=[]
    for b in p.get_text('rawdict')['blocks']:
        for l in b.get('lines',[]):
            for s in l['spans']:
                for c in s['chars']:
                    o=ord(c['c'])
                    g.append((c['origin'][0],c['origin'][1],conv.get(o,o) if s['font']=='MScore' else o,s['size'],s['font']))
    H=[];V=[];Q=[]
    for x in p.get_drawings():
        its=x['items']
        if x['type']=='f' and len(its)==4 and all(i[0]=='l' for i in its):
            pts=[i[1] for i in its]; Q.append(pts)
        elif x['type']=='f' and len(its)==1 and its[0][0] in('qu','re'):
            q=its[0][1]; Q.append([q.ul,q.ur,q.lr,q.ll] if its[0][0]=='qu' else [q.tl,q.tr,q.br,q.bl])
        else:
            for i in its:
                if i[0]=='l':
                    a,b=i[1],i[2]
                    if abs(a.y-b.y)<.05: H.append((min(a.x,b.x),max(a.x,b.x),a.y))
                    elif abs(a.x-b.x)<.05: V.append((a.x,min(a.y,b.y),max(a.y,b.y),x.get('width') or 0))
    return g,H,V,Q
MS={0xe12d:0xe0a4,0xe12c:0xe0a3,0xe12b:0xe0a2,0xe19e:0xe050,0xe19c:0xe062,0xe10e:0xe262,0xe114:0xe260,0xe113:0xe261,0xe109:0xe4e6,0xe10a:0xe4e7,0xe127:0xe1e7}
ACC={0xe260:-1,0xe261:0,0xe262:1,0xe263:2,0xe264:-2}
FLAG={0xe240:1,0xe241:1,0xe242:2,0xe243:2,0xe190:1,0xe194:1}
KNOWN=set(HEAD)|set(REST)|set(ACC)|set(FLAG)|{0xe050,0xe062,0xe1e7}
def staff_space(p):
    """Distance between staff lines: a quarter of the music font size."""
    c=C.Counter(round(q['size'],3) for b in p.get_text('rawdict')['blocks'] for l in b.get('lines',[])
                for q in l['spans'] for ch in q['chars'] if ord(ch['c']) in (0xe0a4,0xe12d))
    return c.most_common(1)[0][0]/4
def decode(k):
    d=pymupdf.open(R+FILES[k]+'.pdf'); out=[]; m0=1; unk=C.Counter()
    for p in d:
        g,H,V,Q=page(p,MS if k=='bach' else {}); s=staff_space(p)
        ys=sorted({round(h[2],2) for h in H if h[1]-h[0]>75})
        # a staff: five lines, s apart
        st=[]; i=0
        while i<len(ys):
            q=[ys[i]]
            for y in ys[i+1:]:
                if abs(y-q[-1]-s)<.12: q.append(y)
                if len(q)==5: break
            if len(q)==5: st.append(q); i=ys.index(q[-1])+1
            else: i+=1
        assert len(st)%2==0
        led=[h for h in H if h[1]-h[0]<16]
        sysl=[(st[i],st[i+1]) for i in range(0,len(st),2)]
        for si,(T,B) in enumerate(sysl):
            lo=(sysl[si-1][1][4]+T[0])/2 if si else 0; hi=(B[4]+sysl[si+1][0][0])/2 if si+1<len(sysl) else p.rect.height
            bars=sorted({round(v[0],1) for v in V if v[3]>.69*s/5 and abs(v[1]-T[0])<.8})
            bb=[]
            for b in bars:
                if bb and b-bb[-1][-1]<6: bb[-1].append(b)
                else: bb.append([b])
            G=[x for x in g if lo<x[1]<hi and ('Lel' in x[4] or x[4]=='MScore')]
            for x in G:
                if x[2] not in KNOWN: unk[hex(x[2])]+=1
            bars=[(b[0],b[-1]) for b in bb]
            # drop the strip before a repeat sign at the line start
            regs=[(bars[i][1],bars[i+1][0]) for i in range(len(bars)-1)]
            heads=[x for x in G if x[2] in HEAD]
            regs=[r for r in regs if any(r[0]<h[0]<r[1] for h in heads)]
            def staff_of(x,y):
                c=[]
                for sn,S in((1,T),(2,B)):
                    ok=True; y2=S[0]-s
                    while y2>=y-.3: 
                        ok&=any(abs(l[2]-y2)<.2 and l[0]-1<x+3<l[1]+1 for l in led); y2-=s
                    y2=S[4]+s
                    while y2<=y+.3:
                        ok&=any(abs(l[2]-y2)<.2 and l[0]-1<x+3<l[1]+1 for l in led); y2+=s
                    dist=max(S[0]-y,y-S[4],0); c.append((not ok,dist,sn))
                return min(c)[2],min(c)[0]
            clef={1:'G',2:'F'}; key={1:{},2:{}}
            evs=sorted(G,key=lambda x:x[0])
            firstx=min([h[0] for h in heads],default=0)
            keysig=C.Counter()
            for mi,(x0,x1) in enumerate(regs):
                acc={1:{},2:{}}; notes=[];rests=[]
                items=[e for e in evs if (x0 if mi else 0)<e[0]<x1]
                accs=[e for e in items if e[2] in ACC]
                clefs=[e for e in items if e[2] in(0xe050,0xe062)]
                for e in items:
                    if e[2] in(0xe050,0xe062):
                        S=min((1,2),key=lambda n:abs((T if n==1 else B)[2]-e[1])); clef[S]='G' if e[2]==0xe050 else 'F'
                    elif e[2] in ACC:
                        sn=min((1,2),key=lambda n:max((T if n==1 else B)[0]-e[1],e[1]-(T if n==1 else B)[4],0)) if 0 else None
                        # accidental if a head follows at the same height, else key signature
                        nh=[h for h in heads if abs(h[1]-e[1])<.3 and 3<h[0]-e[0]<32]
                        if mi==0 and e[0]<firstx-10 and not (nh and min(nh)[0]-e[0]<11 and e[0]>firstx-11):
                            keysig[ACC[e[2]]]+=1; sn=1 if e[1]<(T[4]+B[0])/2 else 2; S=T if sn==1 else B
                            stp=round((S[4]-e[1])/(s/2)); key[sn][dia(stp,clef[sn])%7]=ACC[e[2]]
                        elif nh:
                            sn,_=staff_of(min(nh)[0],e[1]); S=T if sn==1 else B
                            acc[sn][dia(round((S[4]-e[1])/(s/2)),clef[sn])]=ACC[e[2]]
                        else: print('??acc',k,p.number,si,mi,e[:3])
                    elif e[2] in HEAD:
                        sn,bad=staff_of(e[0],e[1]); S=T if sn==1 else B
                        if bad: print('??ledger',m0+mi,e[:3])
                        q=(S[4]-e[1])/(s/2); stp=round(q); assert abs(q-stp)<.15,(q,e)
                        dd=dia(stp,clef[sn]); al=acc[sn].get(dd,key[sn].get(dd%7,0))
                        notes.append(dict(x=e[0],y=e[1],staff=sn,step='CDEFGAB'[dd%7],oct=dd//7,alter=al,pitch=12*(dd//7+1)+[0,2,4,5,7,9,11][dd%7]+al,g=e[2],grace=e[3]<s*3.4))
                    elif e[2] in REST: rests.append(dict(x=e[0],y=e[1],dur=REST[e[2]],staff=1 if e[1]<(T[4]+B[0])/2 else 2))
                # stems
                w=6.2*s/5
                stems=[v for v in V if .3*s/5<v[3]<.6 and lo<v[1]<hi and v[2]-v[1]>2 and x0-2<v[0]<x1]
                chords={}; shared=[]
                for n in notes:
                    c=[]
                    for v in stems:
                        if v[1]-1.2<=n['y']<=v[2]+1.2 and (abs(v[0]-n['x'])<1.0 or abs(v[0]-n['x']-w)<1.2 or (n['grace'] and abs(v[0]-n['x']-w*.7)<1.2)) : c.append(v)
                    if n['g']==0xe0a2: c=[]
                    if len(c)>1: # the stem whose end is nearest the head
                        c.sort(key=lambda v:min(abs(v[1]-n['y']),abs(v[2]-n['y'])))
                    if not c and n['g']!=0xe0a2: print('??stem',k,m0+mi,n)
                    twin=[q for q in notes if q is not n and 'stem' in q and abs(q['x']-n['x'])<.6 and abs(q['y']-n['y'])<.2 and q['staff']==n['staff']]
                    if twin: # two voices on one position: take the other stem
                        c=[v for v in c if all(v is not q['stem'] for q in twin)]
                        if not c: print('twin without stem',m0+mi,nm(n)); n['dup']=True
                    n['stem']=c[0] if c else None; n['alts']=c
                    chords.setdefault(c[0] if c else ('w',round(n['x']),n['staff']),[]).append(n)
                # one head with two stems: shared by two voices
                for n in list(notes):
                    if n['g']==0xe0a4 and not n['grace'] and not any(q is not n and abs(q['x']-n['x'])<.6 and abs(q['y']-n['y'])<.2 for q in notes):
                        up=[v for v in n['alts'] if abs(v[2]-n['y'])<1.2 and v[0]>n['x']+3]; dn=[v for v in n['alts'] if abs(v[1]-n['y'])<1.2 and v[0]<n['x']+1]
                        if up and dn:
                            other=dn[0] if n['stem'] is up[0] else up[0]
                            print('head shared by two voices',k,m0+mi,nm(n)); chords.setdefault(other,[]).append(dict(n,stem=other)); notes.append(chords[other][-1])
                cl=[]
                for v,ns in chords.items():
                    base=HEAD[ns[0]['g']]; nb=0; hs=ns
                    if v[0]!='w' and base==1:
                        ylo,yhi=min(n['y'] for n in ns),max(n['y'] for n in ns)
                        up=(ylo-v[1])>(v[2]-yhi); tip=v[1] if up else v[2]
                        for z in Q:
                            zx=[q.x for q in z]
                            if min(zx)-.6<=v[0]<=max(zx)+.6 and max(zx)-min(zx)>3:
                                L=min(z,key=lambda q:q.x);RR=max(z,key=lambda q:q.x)
                                yl=[q.y for q in z if abs(q.x-L.x)<.5]; yr=[q.y for q in z if abs(q.x-RR.x)<.5]
                                t=(v[0]-L.x)/max(RR.x-L.x,1e-6); ym=(sum(yl)/len(yl))*(1-t)+(sum(yr)/len(yr))*t
                                if abs(ym-tip)<s*2.2 and (ym-tip)*(1 if up else -1)>-s*1.3: nb+=1
                        for e in items:
                            if e[2] in FLAG and abs(e[0]-v[0])<1.0 and abs(e[1]-tip)<s*2: nb=max(nb,FLAG[e[2]])
                        xm=v[0]-w if up else v[0]
                    else:
                        up=None if v[0]=='w' else abs(v[2]-max(n['y'] for n in ns))<abs(v[1]-min(n['y'] for n in ns))
                        xm=ns[0]['x'] if v[0]=='w' else (v[0]-w if up else v[0])
                    up2=up; dots=max(len({round(e[0]) for e in items if e[2]==0xe1e7 and 0<e[0]-n['x']-w<s*1.9 and abs(e[1]-n['y'])<s*.6}) for n in ns)
                    if nb and up and k=='moon' and any(q is not n and q['stem'] is not v and abs(q['x']-n['x'])<.6 and abs(q['y']-n['y'])<.2 for n in ns for q in notes): dots=0
                    dur=base/2**nb
                    if dots: dur=dur*F(3,2) if dots==1 else dur*F(7,4)
                    cl.append(dict(x=xm,dur=dur,nb=nb,dots=dots,up=up,notes=ns,staff=ns[0]['staff'],grace=ns[0]['grace'],stem=v))
                for r in rests:
                    dd=sum(1 for e in items if e[2]==0xe1e7 and 0<e[0]-r['x']<s*2.6 and abs(e[1]-r['y'])<s*.8)
                    if dd: r['dur']*=F(3,2)
                digits=[(round(x[0],1),round(x[1],1),chr(x[2])) for x in g if lo<x[1]<hi and x0<x[0]<x1 and x[2] in map(ord,'3567') and 'Ital' in x[4]]
                tens=[(round(a[0],1)+2.5,10) for a in g if a[2]==0x31 and 'Ital' in a[4] and lo<a[1]<hi and x0<a[0]<x1 and any(b[2]==0x30 and abs(b[1]-a[1])<.5 and 0<b[0]-a[0]<9 for b in g)]
                beams=[(min(q.x for q in z),max(q.x for q in z),sum(q.y for q in z)/4) for z in Q if lo<z[0].y<hi and x0<z[0].x<x1]
                out.append(dict(m=m0+mi,page=p.number,sys=si,x0=x0,x1=x1,chords=sorted(cl,key=lambda c:c['x']),rests=rests,digits=digits,tens=tens,beams=beams,clef=dict(clef),clefs=[(c[0],c[2]) for c in clefs]))
            out[-1]['last']=True
            m0+=len(regs)
            if si==0: print(k,p.number,'key',key)
    print(k,'measures',len(out),'notes',sum(len(c['notes']) for m in out for c in m['chords']),'unknown',dict(unk))
    return out
def dia(stp,cl): return (4*7+2 if cl=='G' else 2*7+4)+stp   # bottom line: G clef E4, F clef G2
NN='C C# D D# E F F# G G# A A# B'.split()
def nm(n): return n['step']+{0:'',1:'#',-1:'b',2:'x',-2:'bb'}[n['alter']]+str(n['oct'])
def ties(k):
    o=decode(k); d=pymupdf.open(R+FILES[k]+'.pdf'); w=5.5 if k=='bach' else 6.2
    arcs={}
    for p in d:
        for x in p.get_drawings():
            its=x['items']
            if len(its)==2 and all(i[0]=='c' for i in its):
                a,b=its[0][1],its[0][4]
                if a.x>b.x:a,b=b,a
                arcs.setdefault(p.number,[]).append((a.x,a.y,b.x,b.y,x['rect'].height))
    # match each flat arc to two heads of one pitch
    prev=None; res=[]
    sysn={}
    for m in o: sysn.setdefault((m['page'],m['sys']),[]).append(m)
    keys=sorted(sysn); used=0; tot=0
    for ki,key in enumerate(keys):
        ns=[(n,m,c) for m in sysn[key] for c in m['chords'] for n in c['notes']]
        nxt=[(n,m,c) for m in sysn[keys[ki+1]] for c in m['chords'] for n in c['notes']] if ki+1<len(keys) else []
        ymin=min(n['y'] for n,_,_ in ns)-25; ymax=max(n['y'] for n,_,_ in ns)+25; x1=max(m['x1'] for m in sysn[key])
        for a in arcs.get(key[0],[]):
            if not ymin<a[1]<ymax or abs(a[1]-a[3])>.4: continue
            tot+=1
            L=[q for q in ns if -4<a[0]-q[0]['x']<w+5 and abs(q[0]['y']-a[1])<6]
            Rr=[q for q in ns if -4<q[0]['x']-a[2]+w/2<w+5 and abs(q[0]['y']-a[3])<6]
            ok=[(l,r) for l in L for r in Rr if l[0]['y']==r[0]['y'] and l[0]['pitch']==r[0]['pitch'] and r[0]['x']>l[0]['x']+4 and l[0]['staff']==r[0]['staff']]
            if not ok and L and a[2]>x1-14:
                ok=[(l,r) for l in L for r in nxt if r[0]['pitch']==l[0]['pitch'] and r[0]['staff']==l[0]['staff'] and r[1] is nxt[0][1] and r[0]['x']<min(q[0]['x'] for q in nxt)+8]
            ok.sort(key=lambda z:abs(z[0][0]['x']+w/2-a[0])+abs(abs(z[0][0]['y']-a[1])-4))
            # several candidates: the nearest
            if ok: res.append((ok[0],a))
            else: res.append((None,(key,)+tuple(round(v,1) for v in a)))
    return o,res
META={'maiden':("The Maiden's Prayer",'Tekla Badarzewska-Baranowska',-3,(4,4,None),'badarzewska_maidens_prayer'),
 'moon':('Sonate No. 14, Moonlight, 1st Movement','Ludwig van Beethoven',4,(2,2,'cut'),'beethoven_moonlight_1'),
 'bach':('Prelude in C major, BWV 846','Johann Sebastian Bach',0,(4,4,None),'bach_prelude_c_wtc1')}
def build(k):
    o,res=ties(k); s=4.4425 if k=='bach' else 5.
    if k=='maiden':  # 8va: raise the upper-staff notes under each dashed line
        d=pymupdf.open(R+FILES[k]+'.pdf'); n8=0
        for pg in d:
            g,H,V,Q=page(pg,{}); gl=[x for x in g if x[2]==0xe510]
            dl=[(i[1],i[2]) for x in pg.get_drawings() if x.get('dashes') and x['dashes']!='[] 0' for i in x['items'] if i[0]=='l' and abs(i[1].y-i[2].y)<.1]
            assert len(gl)==len(dl)
            for x in gl:
                a,b=min(dl,key=lambda q:abs(q[0].x-x[0])+abs(q[0].y-x[1])); assert abs(a.x-x[0])<12 and abs(a.y-x[1])<12
                ms=[m for m in o if m['page']==pg.number]
                sy=min({m['sys'] for m in ms},key=lambda q:(lambda t:(t<0,abs(t)))(min(n['y'] for m in ms if m['sys']==q for c in m['chords'] for n in c['notes'] if n['staff']==1)-x[1]+12))
                for m in ms:
                    if m['sys']!=sy: continue
                    for c in m['chords']:
                        if c['staff']==1 and x[0]-3<=c['x']<=b.x+1:
                            for n in c['notes']: assert not n.get('o8'); n['o8']=True;n['oct']+=1;n['pitch']+=12;n8+=1
        print('8va notes',n8)
    for m in o:
        cs=m['chords']; m['ev']=[]
        def put(c,t,dur,tm=None): c['t']=t;c['d']=dur;c['tm']=tm;m['ev'].append(c)
        if k=='bach':
            col=[]
            for c in cs:
                if not col or c['x']-col[-1]>4: col.append(c['x'])
            if len(col) not in(16,1): print('bach cols',m['m'],len(col))
            for c in cs: put(c,F(max(i for i,x in enumerate(col) if x<=c['x']+.01),4),c['dur'])
        elif k=='moon':
            tr=[c for c in cs if c['dur']==F(1,2) and not c['dots']]+[dict(x=r['x'],rest=1) for r in m['rests'] if r['dur']==F(1,2)]
            tr.sort(key=lambda c:c['x']); col=[]
            for c in tr:
                if not col or c['x']-col[-1]>3: col.append(c['x'])
            if len(col)!=12: print('moon triplets',m['m'],len(col))
            last=None
            for c in cs:
                near=min(range(len(col)),key=lambda i:abs(col[i]-c['x'])) if col else 0
                dx=c['x']-col[near] if col else 0
                if c['dur']==F(1,2) and not c['dots']: put(c,F(near,3),F(1,3),(3,2)); continue
                if last is not None and c['staff']==1 and c['up'] and c['dur'] in(F(1,8),F(1,4)): put(c,last+F(3,4),F(1,4)); c['nt']=F(1,4); last=None; continue
                if abs(dx)>9: print('moon far',m['m'],c['x'],dx)
                if c['dots'] and c['dur']<1: put(c,F(near,3),F(3,4)); c['nt']=F(3,4); last=F(near,3); continue
                if m['m']==37 and c['dur'] in(1,F(3,2)): put(c,F(near,3),c['dur']*F(2,3),(3,2)); continue
                put(c,F(near,3),c['dur'])
        else:
            for sn in(1,2):
                ev=sorted([c for c in cs if c['staff']==sn and not c['grace']]+[dict(r,rest=1) for r in m['rests'] if r['staff']==sn],key=lambda c:c['x'])
                tm=[None]*len(ev)
                if sn==1:
                    dg=[]
                    for x,y,ch in [q for q in sorted(m['digits']) if q[0]>ev[0]['x']]: dg.append((x,int(ch)))
                    for x,n in dg+[q for q in m['tens'] if q[0]>ev[0]['x']]:
                        i=min(range(len(ev)-n+1),key=lambda i:abs((ev[i]['x']+ev[i+n-1]['x'])/2+3-x-2.5) if len({e['dur'] for e in ev[i:i+n]})==1 else 1e9)
                        for j in range(i,i+n): tm[j]=(n,{3:2,10:8,7:8}[n])
                t=F(0)
                for e,q in zip(ev,tm):
                    dd=e['dur']*(F(q[1],q[0]) if q else 1)
                    if 'rest' not in e: put(e,t,dd,q)
                    else: m.setdefault('rs',{})[sn,t]=(e['dur'],dd,q)
                    t+=dd
                if t!=4: print('maiden bar sum',m['m'],sn,t,[(str(e['dur']),q) for e,q in zip(ev,tm)])
                gs=[c for c in cs if c['staff']==sn and c['grace']]
                for c in gs:
                    nx=min((e for e in ev if 'rest' not in e and e['x']>c['x']),key=lambda e:e['x'],default=None)
                    if nx is None: print('grace at end',m['m'])
                    else: nx.setdefault('gr',[]).append(c)
    for z,a in res:
        if z: z[0][0]['ts']=True; z[1][0]['te']=True
    # MusicXML
    DIV=1680; T={F(4):'whole',F(2):'half',F(1):'quarter',F(1,2):'eighth',F(1,4):'16th',F(1,8):'32nd'}
    title,comp,fif,(b,bt,sym),pid=META[k]
    X=['<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="3.1">',
     f'<work><work-title>{escape(title)}</work-title></work><identification><creator type="composer">{escape(comp)}</creator><encoding><software>SKY-Piano pdf_score.py (read from the vector PDF)</software></encoding></identification>',
     '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">']
    nid=0; cnt=0
    def rest(e,v,sn,pos):
        du,dd,q=e; assert (dd*DIV).denominator==1
        X.append(f'<note><rest/><duration>{dd*DIV}</duration><voice>{v}</voice><type>{T[du]}</type>'+(f'<time-modification><actual-notes>{q[0]}</actual-notes><normal-notes>{q[1]}</normal-notes></time-modification>' if q else '')+f'<staff>{sn}</staff></note>')
        return pos+dd
    def note(n,c,chord,v,grace=False):
        nonlocal nid; nid+=1
        nt=c.get('nt',c['dur']); dots=c['dots']; base=nt/(F(3,2) if dots else 1)
        q=[f'<note id="n{nid}">']
        if grace: q.append('<grace slash="yes"/>')
        if chord: q.append('<chord/>')
        q.append(f'<pitch><step>{n["step"]}</step>'+(f'<alter>{n["alter"]}</alter>' if n['alter'] else '')+f'<octave>{n["oct"]}</octave></pitch>')
        if not grace:
            dv=c['d']*DIV; assert dv.denominator==1; q.append(f'<duration>{dv}</duration>')
        if n.get('te'): q.append('<tie type="stop"/>')
        if n.get('ts'): q.append('<tie type="start"/>')
        q.append(f'<voice>{v}</voice><type>{T[base]}</type>'+'<dot/>'*dots+n.get('acc',''))
        if c.get('tm') and not grace: q.append(f'<time-modification><actual-notes>{c["tm"][0]}</actual-notes><normal-notes>{c["tm"][1]}</normal-notes></time-modification>')
        if c['up'] is not None: q.append(f'<stem>{"up" if c["up"] else "down"}</stem>')
        q.append(f'<staff>{n["staff"]}</staff>')
        if n.get('te') or n.get('ts'): q.append('<notations>'+('<tied type="stop"/>' if n.get('te') else '')+('<tied type="start"/>' if n.get('ts') else '')+'</notations>')
        q.append('</note>'); return ''.join(q)
    # accidentals to show: where the note differs from the key or from the bar so far
    kalt={d:(1 if fif>0 else -1) for d in ('FCGDAEB' if fif>0 else 'BEADGCF')[:abs(fif)]}
    for m in o:
        now={}
        for c in sorted(m['chords'],key=lambda c:c['x']):
            for n in c['notes']:
                q=(n['staff'],n['step'],n['oct'])
                if n['alter']!=now.get(q,kalt.get(n['step'],0)):
                    now[q]=n['alter']; n['acc']='<accidental>'+{0:'natural',1:'sharp',-1:'flat',2:'double-sharp',-2:'flat-flat'}[n['alter']]+'</accidental>'
    for m in o:
        X.append(f'<measure number="{m["m"]}">')
        if k=='maiden' and m['m'] in(5,13,21): X.append('<barline location="left"><bar-style>heavy-light</bar-style><repeat direction="forward"/></barline>')
        if m['m']==1:
            X.append(f'<attributes><divisions>{DIV}</divisions><key><fifths>{fif}</fifths></key><time'+(f' symbol="{sym}"' if sym else '')+f'><beats>{b}</beats><beat-type>{bt}</beat-type></time><staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>')
        first=True
        for sn in(1,2):
            vs=[]
            for c in sorted([c for c in m['ev'] if c['staff']==sn],key=lambda c:(c['t'],-c['d'])):
                for v in vs:
                    if v[-1]['t']+v[-1]['d']<=c['t'] and (k!='moon' or (v[-1]['tm'] is None)==(c['tm'] is None)): v.append(c);break
                else: vs.append([c])
            assert len(vs)<=4
            for vi,v in enumerate(vs):
                if not first: X.append(f'<backup><duration>{4*DIV}</duration></backup>')
                first=False; pos=F(0); vn=(sn-1)*4+vi+1
                for c in v:
                    while (sn,pos) in m.get('rs',{}): pos=rest(m['rs'][sn,pos],vn,sn,pos)
                    if c['t']>pos: X.append(f'<forward><duration>{(c["t"]-pos)*DIV}</duration><voice>{vn}</voice><staff>{sn}</staff></forward>')
                    for gc in c.get('gr',[]):
                        for i,n in enumerate(sorted(gc['notes'],key=lambda n:n['pitch'])): X.append(note(n,gc,i>0,vn,True)); cnt+=1
                    for i,n in enumerate(sorted(c['notes'],key=lambda n:n['pitch'])): X.append(note(n,c,i>0,vn)); cnt+=1
                    pos=c['t']+c['d']
                assert pos<=4,(m['m'],pos)
                while (sn,pos) in m.get('rs',{}): pos=rest(m['rs'][sn,pos],vn,sn,pos)
                if pos<4: X.append(f'<forward><duration>{(4-pos)*DIV}</duration><voice>{vn}</voice><staff>{sn}</staff></forward>')
        if k=='maiden' and m['m'] in(12,20,28): X.append('<barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward"/></barline>')
        X.append('</measure>')
    X.append('</part></score-partwise>')
    assert cnt==sum(len(c['notes']) for m in o for c in m['chords']),cnt
    print(k,'notes written',cnt); return '\n'.join(X)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for k, name in FILES.items():
        xml = build(k)
        with zipfile.ZipFile(OUT / f"{name}.mxl", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("META-INF/container.xml", '<?xml version="1.0" encoding="UTF-8"?>\n<container><rootfiles><rootfile full-path="score.xml" media-type="application/vnd.recordare.musicxml+xml"/></rootfiles></container>')
            z.writestr("score.xml", xml)


if __name__ == "__main__":
    main()
