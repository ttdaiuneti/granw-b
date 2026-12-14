"""Rerun every group-C MAR condition with average-rank MAR (mar_avg.py) through the same four
stages as the locked results: E1 (COFRS pipelines + E1 baselines), E1d (Lenz et al.), then E1b
(tuned baselines, P2atP4delta, fallback stats) and E1c (baselines on GranW-B's reduct), which
read the E1 P4 rows. Outputs: extension/e1h/<stage>/<name>_MAR.csv. Locked code is unchanged;
module paths are redirected inside each worker process.

usage: python3 e1h_run_all.py [--workers N]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

NAMES = ["libras_move", "oil", "solar_flare_m0", "car_eval_4", "yeast_me2", "ecoli"]


def job(stage, name):
    import mar_avg
    mar_avg.patch()
    t0 = time.perf_counter()
    if stage == "e1_out":
        import e1_run
        e1_run.OUT = mar_avg.outdir("e1_out")
        e1_run.run_dataset(f"{name}_MAR", "C")
    elif stage == "e1d_out":
        import e1d_lenz
        e1d_lenz.OUT = mar_avg.outdir("e1d_out")
        e1d_lenz.run_dataset(f"{name}_MAR")
    elif stage == "e1b_out":
        import e1b_run
        e1b_run.OUT = mar_avg.outdir("e1b_out")
        e1b_run.HERE = mar_avg.ROOT  # P4 rows from e1h/e1_out
        e1b_run.run_dataset(f"{name}_MAR")
    elif stage == "e1c_out":
        import e1c_run
        e1c_run.OUT = mar_avg.outdir("e1c_out")
        e1c_run.HERE = mar_avg.ROOT
        e1c_run.run_dataset(f"{name}_MAR")
    return stage, name, time.perf_counter() - t0


def run(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(job, s, n) for s, n in jobs]):
            s, n, t = fu.result()
            print(f"DONE {s} {n}_MAR {t/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run([("e1_out", n) for n in NAMES] + [("e1d_out", n) for n in NAMES], a.workers)
    run([("e1b_out", n) for n in NAMES] + [("e1c_out", n) for n in NAMES], a.workers)
    print("ALL DONE", flush=True)
