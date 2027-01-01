# hill climbing over block layouts: runs, formats, folded halves; score = the model at the laid-out order
import random,subprocess,os,re,sys,time
from concurrent.futures import ThreadPoolExecutor
env=dict(os.environ,SIM='1',EXT='2',SOFT='1',NOREP='1')
def text(L):
    runs,mixp,mixs,fold=L; out=[]; p=s=0; num={}
    idx=lambda k: num.setdefault(k,len(num))
    for r in runs:
        for _ in range(r):
            k=p//2; e='ab'[p%2]; e=e.upper() if p in fold else e; out.append(('Q' if k in mixp else 'P')+str(idx(('p',k)))+e); p+=1
        k=s//2; out.append(('T' if k in mixs else 'S')+str(idx(('s',k)))+'uv'[s%2]); s+=1
    return '#'+' '.join(out)
cache={}
def score(L):
    t=text(L)
    if t in cache: return cache[t]
    r=subprocess.run(['./search',t,'0','1'],env=env,capture_output=True,text=True).stdout; m=re.search(r'start ([\d.]+)',r); v=float(m[1]) if m else 99.; cache[t]=v; return v
def mutate(L,R):
    runs,mp,ms,f=[list(L[0]),set(L[1]),set(L[2]),set(L[3])]
    for _ in range(R.choice([1,1,2,3])):
        c=R.random()
        if c<.35:
            i=R.randrange(len(runs)); j=R.randrange(len(runs))
            if runs[i]>0 and i!=j: runs[i]-=1; runs[j]+=1
        elif c<.55: mp^={R.randrange(sum(runs)//2)}
        elif c<.75: ms^={R.randrange(len(runs)//2)}
        else: f^={R.randrange(sum(runs))}
    return (tuple(runs),frozenset(mp),frozenset(ms),frozenset(f))
def climb(a):
    seed,start,secs=a; R=random.Random(seed); cur=start; cs=score(cur); best=(cs,cur); t0=time.time()
    while time.time()-t0<secs:
        n=mutate(cur,R); v=score(n); T=.25*(1-(time.time()-t0)/secs)+.02
        if v<=cs+T*R.expovariate(1)*.7: cur,cs=n,v
        if v<best[0]: best=(v,n)
    return best
if __name__=='__main__':
    secs=float(sys.argv[1]); P=int(sys.argv[2]); S=int(sys.argv[3]); seeds=range(int(sys.argv[4]),int(sys.argv[4])+4)
    base=[P*2//(2*S)]*(2*S)
    for i in range(P*2-sum(base)): base[(i*2*S)//(P*2-sum(base)) if False else (i*7)%(2*S)]+=1
    L=(tuple(base),frozenset(range(0,P,2)),frozenset(),frozenset())
    with ThreadPoolExecutor(4) as ex: R=sorted(ex.map(climb,[(s,L,secs) for s in seeds]),key=lambda x:x[0])
    for v,l in R: print('%.2f'%v,text(l))
    print(len(cache),'layouts')
