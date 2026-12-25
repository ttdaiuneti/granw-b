"""Independent, literal reference for OEFRSI (Pan et al. 2026), written from Defs 1-8 without
reusing e1j_reducers code. Slow; only for tiny tables."""
import math
def cheb(Z, isc, A, i, j):
    return max((0.0 if Z[i][a]==Z[j][a] else 1.0) if isc[a] else min(1.0,abs(Z[i][a]-Z[j][a])) for a in A)
def knn(dist_to, cand, k):
    k=int(min(max(1,round(k)),len(cand)))
    return sorted(cand, key=lambda j:(dist_to[j], j))[:k]
def ofi_ref(Z, y, isc, A, k, delta):
    n=len(y); cl=sorted(set(y)); q=len(cl)
    size={c:sum(1 for v in y if v==c) for c in cl}
    D=[[cheb(Z,isc,A,i,j) for j in range(n)] for i in range(n)]
    # K_A(x) with x first
    K=[]
    for x in range(n):
        rest=sorted([j for j in range(n) if j!=x], key=lambda j:(D[x][j],j))
        K.append(([x]+rest)[:min(k,n)])
    iov=[x for x in range(n) if any(y[j]!=y[x] for j in K[x])]
    SD={}
    for x in iov:
        ci=y[x]; vals=[]
        for cj in cl:
            if cj==ci: continue
            si,sj=size[ci],size[cj]; ir=max(si,sj)/min(si,sj)
            kh=k/ir if si<sj else k; km=k/ir if sj<si else k
            own=[j for j in range(n) if y[j]==ci and j!=x]
            if not own: continue
            hit=knn(D[x],own,kh); miss=knn(D[x],[j for j in range(n) if y[j]==cj],km)
            dh=[D[x][j] for j in hit]; dm=[D[x][j] for j in miss]; kk=len(miss); mh=max(dh)
            MOH=[v for v in dm if v>mh]; MIH=[v for v in dm if v<=mh]
            if not MOH: od=0.0
            elif min(MOH)==0: od=math.inf
            else: od=mh/min(MOH)*(kk-len(MOH))/kk
            if not MIH: idv=math.inf
            else:
                if mh>0: base=min(MIH)/mh
                else: base=0.0 if min(MIH)==0 else math.inf
                idv=base*(kk-len(MIH))/kk
            if idv==0: sd=0.0
            elif od==0: sd=math.inf
            else: sd=idv/od
            vals.append(sd)
        if vals: SD[x]=min(vals)
    Ov={x for x in iov if SD.get(x,math.inf)<=1}
    minority={c for c in cl if size[c]<n/q}
    def sim(yv, c, kk):
        cand=[j for j in range(n) if y[j]==c and j!=yv]
        if not cand: return 0.0
        nb=knn(D[yv],cand,kk)
        return sum(math.exp(-D[yv][j]**2/delta) for j in nb)/len(nb)
    def eps(x,yv):
        if y[x] not in minority or x not in Ov or yv not in Ov or y[yv]==y[x] or yv not in K[x]: return 1.0
        ci,cj=y[x],y[yv]; si,sj=size[ci],size[cj]; ir=max(si,sj)/min(si,sj)
        s_own=sim(yv,cj,k/ir if sj<si else k); s_oth=sim(yv,ci,k/ir if si<sj else k)
        return min(1.0,(1+s_own)/(1+s_oth))
    E=[[eps(x,j) for j in range(n)] for x in range(n)]
    tot=0.0
    for c in cl:
        low=[min(max(1-E[x][j]*(1-D[x][j]), 1.0 if y[j]==c else 0.0) for j in range(n)) for x in range(n)]
        up=[max(min(E[x][j]*(1-D[x][j]), 1.0 if y[j]==c else 0.0) for j in range(n)) for x in range(n)]
        a=sum(low)/n; b=sum(up)/n; p=size[c]/n; r=a/b if b>0 else 0
        if r<=0 or r>=1: return math.inf, E
        tot+=-p*math.log(r)-(1-p)*math.log(1-r)
    return tot, E
