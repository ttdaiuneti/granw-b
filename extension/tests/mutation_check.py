"""Shows that test_oefrsi.py can detect errors: each mutation changes one reading in the reference
(0/0 rule, rounding of k/IR, kernel width, nominal distance); the test must fail for every one.
Run: python3 mutation_check.py  (uses a temporary directory; ~5 min)."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'ref_oefrsi.py')).read()
MUTS = {
 '0/0 := inf instead of 0': ("if idv==0: sd=0.0", "if idv==0 and od>0: sd=0.0\n            elif idv==0: sd=math.inf"),
 'ceil(k/IR) instead of round': ("k=int(min(max(1,round(k)),len(cand)))", "k=int(min(max(1,math.ceil(k)),len(cand)))"),
 'kernel width 1 instead of delta': ("math.exp(-D[yv][j]**2/delta)", "math.exp(-D[yv][j]**2/1.0)"),
 'nominal distance 0.5': ("(0.0 if Z[i][a]==Z[j][a] else 1.0) if isc[a]", "(0.0 if Z[i][a]==Z[j][a] else 0.5) if isc[a]"),
}
ok = True
for name, (a, b) in MUTS.items():
    assert a in src, name
    d = tempfile.mkdtemp()
    for f in ('test_oefrsi.py',):
        shutil.copy(os.path.join(HERE, f), d)
    shutil.copy(os.path.join(HERE, '..', 'e1j_reducers.py'), d)
    open(os.path.join(d, 'ref_oefrsi.py'), 'w').write(src.replace(a, b))
    r = subprocess.run([sys.executable, 'test_oefrsi.py'], cwd=d, capture_output=True, text=True)
    detected = r.returncode != 0 and 'AssertionError' in r.stderr
    print(f'{name:35s} detected={detected}')
    ok &= detected
    shutil.rmtree(d)
assert ok, 'a mutation was not detected'
print('ALL MUTATIONS DETECTED')
