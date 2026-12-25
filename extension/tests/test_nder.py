"""SMOTE-NDERR (Zhang et al. 2018): reproduce Example 1 of the source; fails on any mismatch."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, e1j_reducers as R
T=np.array([[0.2760,0.7513,0.8407,0.3517,1],[0.6797,0.2551,0.2543,0.8308,1],[0.6550,0.5060,0.8143,0.5853,1],
[0.1626,0.6991,0.2435,0.5497,2],[0.1189,0.8909,0.9293,0.9172,2],[0.4984,0.9593,0.3500,0.2858,1],
[0.9597,0.5472,0.1966,0.7572,1],[0.3404,0.1386,0.2511,0.7537,1],[0.5853,0.1493,0.6160,0.3804,1],[0.2238,0.2575,0.4733,0.5678,1]])
Z=T[:,:4]; y=T[:,4].astype(int)-1; ic=np.zeros(4,bool)
full=sum(R.attr_dist(Z,ic,a)**2 for a in range(4))
e,p=R.nec_loo_errors(full,y,0.12); print('NDER_AT',e,'pred',p+1)
e1,p1=R.nec_loo_errors(R.attr_dist(Z,ic,0)**2,y,0.12); print('NDER a1',e1,p1+1)
for a in range(4): print(a+1, R.nec_loo_errors(R.attr_dist(Z,ic,a)**2,y,0.12)[0])
print('reduct', [a+1 for a in R.smote_nderr(Z,y,ic,0.12)])

# Expected values stated in Zhang et al. (2018), Example 1 (delta = 0.12):
# predictions with AT = {1,1,1,1,1,2,1,1,1,1}, NDER_AT = 0.3, reduct A = {a1}, predictions with A all 1.
# Ties in Step 5 are broken by the attribute at the top of the rank (lowest index), as the source states.
assert abs(e-0.3)<1e-12, e
assert (p+1).tolist()==[1,1,1,1,1,2,1,1,1,1], (p+1).tolist()
assert (p1+1).tolist()==[1]*10, (p1+1).tolist()
assert [a+1 for a in R.smote_nderr(Z,y,ic,0.12)]==[1]
print('ALL SMOTE-NDERR ASSERTIONS PASSED')
