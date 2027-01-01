import sys
def seq(runs,mix=(),smix=()):
    # runs[i] = number of P halves before the i-th direct half; mix = which P pairs use the mixed format
    out=[]; p=0; s=0; num={}; 
    def idx(k):
        if k not in num: num[k]=len(num)
        return num[k]
    for r in runs:
        for _ in range(r): k=p//2; out.append(('Q' if k in mix else 'P')+str(idx(('p',k)))+'ab'[p%2]); p+=1
        k=s//2; out.append(('T' if k in smix else 'S')+str(idx(('s',k)))+'uv'[s%2]); s+=1
    assert p%2==0 and s%2==0
    return '#'+' '.join(out)
def nest(runs):
    # like seq, all mixed; runs before a v half sit inside a live direct pair, so their loads are folded
    t=seq(runs,range(99),range(99))[1:].split(); out=[]; live=False
    for x in t:
        if x[0]=='T': live = x[-1]=='u'
        elif live: x=x[:-1]+x[-1].upper()
        out.append(x)
    return '#'+' '.join(out)
K={'r1':lambda:nest([2,1,1,1,2,1,1,1,2,1,1,1,2,1]), 'r2':lambda:nest([1,1,2,1,2,1,1,1,2,1,1,1,2,1]),
 'rs':lambda:nest([1]*8),
'std':lambda:seq([1]*8,()),
 'n9m4':lambda:seq([2,1,1,1,2,1,1,1,2,1,1,2,1,1],(0,2,4,6)),
 'n9m5':lambda:seq([2,1,1,1,2,1,1,1,2,1,1,2,1,1],(0,2,4,6,8)),
 'n9m9':lambda:seq([2,1,1,1,2,1,1,1,2,1,1,2,1,1],range(9)),
 'n9all':lambda:seq([2,1,1,1,2,1,1,1,2,1,1,2,1,1],range(9),range(7)),
 'n9b':lambda:seq([2,1,1,2,1,1,1,2,1,1,2,1,1,1],range(9),range(7)),
 'p5all':lambda:seq([2,2,1,2,2,1],range(5),range(3)),
 'p5m5':lambda:seq([2,2,1,2,2,1],range(5)),
 'p5m3':lambda:seq([2,2,1,2,2,1],(0,2,4)),
}
if __name__=='__main__': print(K[sys.argv[1]]())
