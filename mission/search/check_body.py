# symbolic check of a dumped loop body: every accumulator must collect each product exactly once
import re,sys
from collections import Counter
def check(fn):
    L=[l.split('#')[0].strip() for l in open(fn)]; hdr=open(fn).readline().split(); sa,sb=int(hdr[2]),int(hdr[3]); L=[l.replace('{vex3} ','') for l in L if l and not l.startswith('#')]
    reg={}; acc=[Counter() for _ in range(8)]
    for turn in range(4):
        for l in L:
            r=[int(x) for x in re.findall(r'ymm(\d+)',l)]; m=re.search(r'(-?\d+)\(',l); d=int(m[1]) if m else 0
            if l.startswith('vmovaps'): reg[r[0]]=('b',d+turn*sb)
            elif l.startswith('vbroadcastss'): reg[r[0]]=('a',d+turn*sa)
            elif l.startswith('vbroadcastsd'): reg[r[0]]=('d',d+turn*sa)
            elif l.startswith('vpermilps'): reg[r[1]]=('sw',reg.get(r[0]))
            elif l.startswith('vaddps') and m: reg[r[1]]=('+',frozenset([('b',d+turn*sb),reg.get(r[0])]))
            elif l.startswith('vfmadd') and m: acc[r[1]-8][frozenset([('b',d+turn*sb),reg.get(r[0])])]+=1
            elif l.startswith('vaddps'): reg[r[2]]=('+',frozenset([reg.get(r[0]),reg.get(r[1])]))
            elif l.startswith('vfmadd'): acc[r[2]-8][frozenset([reg.get(r[0]),reg.get(r[1])])]+=1
    n=[len(a) for a in acc]; return n, sa, sb, acc
def norm(x,sa,sb): pass
if __name__=='__main__':
    import itertools
    for fn in sys.argv[1:]:
        n,sa,sb,acc=check(fn); pairs=0
        # turns 1..2 fully inside: products must be: direct (a_k,b_k)/(d,u)/(sw d,v); pair (a1+b2)(a2+b1), all b disps used once per row
        bad=[]
        for c,a in enumerate(acc):
            row,col=c//4,c%4; seen=Counter()
            for f,k in a.items():
                def leaves(t):
                    if t is None: return ['?']
                    if t[0]=='+': return sum((leaves(z) for z in t[1]),[])
                    if t[0]=='sw': return [('sw',)+tuple(leaves(t[1]))]
                    return [t]
                ls=sum((leaves(z) for z in f),[]); bs=[z[1] for z in ls if z[0]=='b']; as_=[z for z in ls if z[0]!='b']
                for b in bs: seen[b]+=k; 
                if any((b%128)//32!=col for b in bs): bad.append((c,'column',f))
                def ai(z): return (z[1],0) if z[0]=='a' else (z[1],0) if z[0]=='d' else (z[1][1],1)
                if not all(isinstance(z,tuple) for z in ls): continue
                # partner check: product terms must match the same k pair
                fs=[z for z in f]
                if len(f)!=2: bad.append((c,'square',f)); continue
                x,y=fs; key=(tuple(sorted(bs)),tuple(sorted(map(str,as_)),))
                pairs+=1
            cnt=Counter(seen.values()); miss=[b for b in range(col*32+sb,col*32+3*sb,128) if seen[b]!=1]
            if miss: bad.append((c,'b used wrong number of times',miss[:4]))
        print(fn,'products per accumulator',n,'problems',bad[:4])
    for fn in sys.argv[1:]:
        n,sa,sb,acc=check(fn); np=sa//16; bad=0; ok=0
        lead = 'lead' in sys.argv
        for c,a in enumerate(acc):
            row=c//4
            for f,k in a.items():
                xs=[]
                for t in f:
                    parts=list(t[1]) if t and t[0]=='+' else [t]
                    if any(p is None for p in parts): xs=None; break
                    xs.append(parts)
                if xs is None: continue
                if len(xs)==2 and len(xs[0])==1==len(xs[1]):   # direct
                    ps=[xs[0][0],xs[1][0]]; b=[p for p in ps if p[0]=='b']; o=[p for p in ps if p[0]!='b']
                    if len(b)!=1: bad+=1; print('odd',f); continue
                    o=o[0]; q=b[0][1]//256; hi=(b[0][1]%256)//128
                    if o[0]=='a': good=(o[1]//16==q and (o[1]%16)//8==row and (o[1]%8)//4==hi)
                    elif o[0]=='d': good=(o[1]//16==q and (o[1]%16)//8==row and hi==0)
                    else: good=o[1] is None or (o[1][1]//16==q and (o[1][1]%16)//8==row and hi==1)
                else:
                    good=True; his=set()
                    for p in xs:
                        b=[z for z in p if z[0]=='b']; o=[z for z in p if z[0]!='b']
                        if len(b)!=1 or len(o)!=1: good=False; break
                        o=o[0]; q=b[0][1]//256; hi=(b[0][1]%256)//128; his.add(hi)
                        if o[0]=='sw' and o[1] is None: continue
                        ea,e=(o[1],(o[1]%8)//4) if o[0]=='a' else (o[1],0) if o[0]=='d' else (o[1][1],1)
                        if not (ea//16==q and (ea%16)//8==row and e==1-hi): good=False
                    if len(his)!=2: good=False
                ok+=good; bad+=not good
                if not good and bad<4: print('  wrong',c,f)
        print(fn,'right',ok,'wrong',bad)
