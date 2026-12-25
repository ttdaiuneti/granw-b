"""E1p (e1p_config.md), shared-reduct part: the untuned external methods on GranW's reduct (as e1_shared_check.py,
which is locked) rerun without the global min-max of e1_run._prep. kNN_polar/SVM_polar: see e1n_polar_foldwise.
Output: e1p_out/shared/shared.csv.   usage: python3 e1p_shared.py [--workers N]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent


def one(name):
    import e1_shared_check as S
    from r020_const_rerun import patch
    patch()
    return S.run_one(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from e1_data import all_loaders
    names = [n for n, g, l in all_loaders() if g in ("A", "B")]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for rs in ex.map(one, names) for r in rs]
    out = HERE / "e1p_out" / "shared"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "shared.csv", index=False)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
