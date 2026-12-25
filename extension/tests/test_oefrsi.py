"""OEFRSI (Pan et al.): vectorised e1j_reducers.OEFRSI vs an independent loop reference (ref_oefrsi.py).
Fails (AssertionError) if OFI/overlap values differ by >1e-12 or Algorithm 1 selections disagree."""
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
import numpy as np, e1j_reducers as R, ref_oefrsi as F
rng=np.random.default_rng(0); worst=0; neps=0; ninf=0; ntot=0
for trial in range(60):
    n=int(rng.integers(12,40)); m=4
    Z=np.column_stack([rng.random(n).round(int(rng.integers(1,3))), rng.random(n), rng.integers(0,3,n), rng.integers(0,2,n)]).astype(float)
    isc=np.array([False,False,True,True])
    q=int(rng.integers(2,4)); p=np.array([0.65,0.25,0.10][:q]); p/=p.sum()
    y=rng.choice(q,n,p=p)
    if len(np.unique(y))<q: continue
    k=int(rng.integers(2,8)); delta=float(rng.choice([0.01,0.05,0.3]))
    for A in ([0],[2],[0,1],[1,2,3],[0,1,2,3]):
        o=R.OEFRSI(Z,y,isc,k,delta)
        d=np.max([R.attr_dist(Z,isc,a) for a in A],axis=0)
        v=o.ofi(d); E=o.overlap_eps(d)
        vr,Er=F.ofi_ref(Z.tolist(),y.tolist(),isc.tolist(),A,k,delta)
        ntot+=1
        neps+=int((np.array(Er)<1).any())
        if np.isinf(v) or np.isinf(vr):
            ninf+=1; assert np.isinf(v)==np.isinf(vr),(trial,A,v,vr); continue
        worst=max(worst,abs(v-vr), np.abs(E-np.array(Er)).max())
print('cases',ntot,'with eps<1',neps,'inf',ninf,'max abs diff',worst)
assert ntot>=200 and neps>0, (ntot, neps)
assert worst<1e-12, worst
# vectorised vs loop on larger random tables, incl. heavy ties
worst=0; cnt=0
for trial in range(40):
    n=int(rng.integers(40,200))
    Z=np.column_stack([rng.random(n).round(1), rng.random(n), rng.integers(0,3,n), rng.integers(0,2,n), rng.integers(0,4,n)]).astype(float)
    isc=np.array([False,False,True,True,True])
    q=int(rng.integers(2,5)); p=np.array([0.6,0.2,0.12,0.08][:q]); p/=p.sum(); y=rng.choice(q,n,p=p)
    if len(np.unique(y))<q: continue
    k=int(rng.integers(2,0.3*n)); delta=float(rng.choice([0.01,0.05]))
    o=R.OEFRSI(Z,y,isc,k,delta)
    for A in ([0],[2,3],[0,2],[1,2,3,4],[0,1,2,3,4]):
        d=np.max([R.attr_dist(Z,isc,a) for a in A],axis=0)
        E1=o.overlap_eps(d); E2=o.overlap_eps_loop(d); cnt+=1
        worst=max(worst,np.abs(E1-E2).max())
print('vec vs loop cases',cnt,'max diff',worst)
assert cnt>=100 and worst<1e-12, (cnt, worst)
# Algorithm 1 vs a greedy loop on the reference OFI
import math
def select_ref(Z,y,isc,k,delta):
    m=Z.shape[1]; red=[]; o_red=math.inf
    while len(red)<m:
        cand=[(F.ofi_ref(Z.tolist(),y.tolist(),isc.tolist(),red+[a],k,delta)[0],a) for a in range(m) if a not in red]
        if not red:
            fin=[c for c in cand if math.isfinite(c[0])]
            if not fin: break
            o,a=min(fin); red=[a]; o_red=o; continue
        best=None; mx=delta
        for o,a in cand:
            if o_red-o>mx: mx=o_red-o; best=(o,a)
        if best is None: break
        red.append(best[1]); o_red=best[0]
    return red
agree=0; tot=0
for trial in range(25):
    n=int(rng.integers(15,35))
    Z=np.column_stack([rng.random(n).round(1), rng.random(n), rng.integers(0,3,n), rng.integers(0,2,n), rng.random(n)]).astype(float)
    isc=np.array([False,False,True,True,False])
    y=rng.choice(2,n,p=[0.7,0.3])
    if len(np.unique(y))<2: continue
    k=int(rng.integers(2,8)); delta=float(rng.choice([0.01,0.05]))
    r1=R.OEFRSI(Z,y,isc,k,delta).select(); r2=select_ref(Z,y,isc,k,delta); tot+=1; agree+=int(r1==r2)
    if r1!=r2: print('DIFF',trial,r1,r2)
print('select agree',agree,'/',tot)
assert tot>=20 and agree==tot, (agree, tot)
print('ALL OEFRSI ASSERTIONS PASSED')
