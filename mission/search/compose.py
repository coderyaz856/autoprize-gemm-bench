# build long bodies out of a leader's own block order: k regular blocks (one Winograd + one direct pair each) and extra Winograd pairs between them
import re,sys
def parse(fn):
    I=[]
    for l in open(fn):
        r=[int(x) for x in re.findall(r'ymm(\d+)',l)]; m=re.search(r'(-?\d*)\(',l); d=int(m[1] or 0) if m else None
        k='L' if 'vmovaps' in l else 'B' if 'broadcast' in l else 'A' if 'vaddps' in l else 'M' if 'fmadd' in l else None
        if k: I.append([k,r,d])
    n=len(I); S=[]
    def back(i,r):
        for z in range(1,n+1):
            j=(i-z)%n
            if I[j][0]!='M' and I[j][1][-1]==r: return j,(1 if j>i else 0)
    # role of each op: value = ('b',k-step,col) or ('a',k-step,row), in the leader's own numbering, with the turn it belongs to
    ops=[]
    for i,(k,r,d) in enumerate(I):
        o={'k':k,'src':[]}
        if k=='L': d+=1024 if min(x[2] for x in I if x[0]=='L')<0 else 0; o['val']=('b',d//128,(d%128)//32)
        elif k=='B':
            t,e=divmod(d,128); pair=(e%32)//8; step=(e%8)//4; row=(e%64)//32; o['val']=('a',(t,'P' if e>=64 else 'S',pair),step,row)
        else: o['src']=[back(i,r[0]),back(i,r[1])]; o['dst']=r[2]
        ops.append(o)
    return ops
def template(fn):
    O=parse(fn); n=len(O); blk=O[:64]; T=[]; hold={}
    val=lambda j: O[j]
    # which pair do this block's sums use
    for i,o in enumerate(blk):
        if o['k']=='B':
            (t,ty,p),st,row=o['val'][1:]; T.append(['Bs' if ty=='S' else 'Bp',row,st])
        elif o['k']=='L': T.append(['L',o['val'][1],o['val'][2]])
        elif o['k']=='A':
            a=[O[j] for j,_ in o['src']]; b=next(x for x in a if x['k']=='B'); l=next(x for x in a if x['k']=='L'); T.append(['A',b['val'][3],b['val'][2],l['val'][1],l['val'][2]])
        else:
            acc=o['dst']-8; s=[O[j]['k'] for j,_ in o['src']]; T.append(['Mp' if s==['A','A'] else 'Ms',acc//4,acc%4]+([] if s==['A','A'] else [next(O[j]['val'][2] for j,_ in o['src'] if O[j]['k']=='B')]))
    # name the loads by use
    out=[]
    for i,t in enumerate(T):
        if t[0]=='L':
            u=[x for x in T if x[0]=='A' and x[3]%4==t[1]%4 and x[4]==t[2]]
            if u:   # Winograd: partner step is the other one; the column comes from the product it feeds
                z=1-u[0][2]; half=1 if t[1]%4==2 else 0; out.append(['Lp',2*half+t[2]//2,z])
            else: out.append(['Ls',t[2],None,t[1]])
        elif t[0]=='A': half=1 if t[3]%4==2 else 0; out.append(['A',t[1],t[2],2*half+t[4]//2])
        else: out.append(t)
    steps=sorted({x[3] for x in out if x[0]=='Ls'}); assert len(steps)==2
    for x in out:
        if x[0]=='Ls': x[2]=steps.index(x[3]); del x[3]
    return out
def build(T,seq,W=(),fold=()):
    """seq: 'B' regular block, 'X' extra Winograd pair; W: set of (p index, row) whose second value is a swap of the first"""
    nP=len(seq); q=0; Pq=[]; Sq=[]
    for c in seq:
        Pq.append(q); q+=1
        if c=='B': Sq.append(q); q+=1
        else: Sq.append(None)
    N=q; out=[]; v=[100]; reg={}
    def new(key): v[0]+=1; reg[key]=v[0]; return v[0]
    seen=set()
    def bp(p,row,st):
        if (p,row) in W: st=1 if (p,row) in seen else 0; seen.add((p,row))
        a=Pq[p]*16+row*8+(N*16 if p==0 else 0)   # the first pair's values are fetched at the end of the turn before
        if (p,row) in W:
            if st==0: out.append(('vbroadcastsd %d(%%rdx), %%ymm{}'%a,('d',p,row,0))) 
            else: out.append(('vpermilps $177, %ymm[], %ymm{}',('d',p,row,1),('d',p,row,0)))
        else: out.append(('vbroadcastss %d(%%rdx), %%ymm{}'%(a+4*st),('d',p,row,st)))
    lastorder=None
    order=[]
    for t in T:
        if t[0] in('Mp','Ms') and t[1]==0: order.append(t[2])
    order=order[-4:]
    for p,c in enumerate(seq):
        nx=(p+1)%nP
        if c=='B':
            for t in T:
                if t[0]=='Bp':
                    st=t[2]
                    bp(nx,t[1],st)
                elif t[0]=='Bs': out.append(('vbroadcastss %d(%%rdx), %%ymm{}'%(Sq[p]*16+t[1]*8+4*t[2]),('s',p,t[1],t[2])))
                elif t[0]=='Lp': out.append(('vmovaps %d(%%rax), %%ymm{}'%(Pq[p]*256+t[2]*128+t[1]*32),('x',p,t[1],t[2])))
                elif t[0]=='Ls': out.append(('vmovaps %d(%%rax), %%ymm{}'%(Sq[p]*256+t[2]*128+t[1]*32),('y',p,t[1],t[2])))
                elif t[0]=='A': out.append(('vaddps %ymm[], %ymm[], %ymm{}',('u',p,t[1],t[3],t[2]),('d',p,t[1],t[2]),('x',p,t[3],1-t[2])))
                elif t[0]=='Mp': out.append(('vfmadd231ps %%ymm[], %%ymm[], %%ymm%d'%(8+4*t[1]+t[2]),None,('u',p,t[1],t[2],0),('u',p,t[1],t[2],1)))
                else: out.append(('vfmadd231ps %%ymm[], %%ymm[], %%ymm%d'%(8+4*t[1]+t[2]),None,('s',p,t[1],t[3]),('y',p,t[2],t[3])))
        else:
            for i,col in enumerate(order):
                for z in(0,1): out.append(('vmovaps %d(%%rax), %%ymm{}'%(Pq[p]*256+z*128+col*32),('x',p,col,z)))
                for row in(0,1):
                    for st in(0,1): out.append(('vaddps %ymm[], %ymm[], %ymm{}',('u',p,row,col,st),('d',p,row,st),('x',p,col,1-st)))
                if i==3: bp(nx,0,0); bp(nx,0,1)
                for row in(0,1): out.append(('vfmadd231ps %%ymm[], %%ymm[], %%ymm%d'%(8+4*row+col),None,('u',p,row,col,0),('u',p,row,col,1)))
                if i==3: bp(nx,1,0); bp(nx,1,1)
    for o in out:
        if o[1] is not None: new(o[1])
    L=['# strides %d %d'%(N*16,N*256)]
    for o in out:
        s=o[0]
        if o[1] is not None: s=s.replace('{}',str(reg[o[1]]))
        for k in o[2:]: s=s.replace('[]',str(reg[k]),1)
        L.append(s)
    return '\n'.join(L)+'\n'
if __name__=='__main__':
    import os,sys; os.makedirs('cmpz',exist_ok=True)
    for f in ['store','store_q','add','u3']:
        T=template(f'lead_{f}.s')
        for n,seq,W in [('std','BBBB',()),('nine','BBBXBBBBX',()),('nine9','BBBXBBBBX',[(p,1) for p in range(9)]),('nine4','BBBXBBBBX',[(p,1) for p in (1,3,5,7)]),('nine8','BBBXBBBBX',[(p,1) for p in range(1,9)]),('five','BBXBX',()),('five4','BBXBX',[(p,1) for p in (0,1,3,4)])]:
            open(f'cmpz/{f}_{n}.s','w').write(build(T,seq,W))
