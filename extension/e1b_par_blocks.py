"""Chạy song song các khối (seed, fold) còn thiếu của MỘT bộ dữ liệu trong E1b.
Mỗi khối chạy trong tiến trình riêng, ghi ra e1b_tmp/<name>/<seed>_<fold>.csv (OUT tạm),
sau đó gộp vào e1b_out/<name>.csv theo thứ tự (seed, fold). Không sửa e1b_run.py.
usage: python3 e1b_par_blocks.py NAME [--workers N]"""
import argparse, csv, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent


def one(name, seed, fold):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import e1b_run as E
    tmp = HERE / "e1b_tmp" / name / f"{seed}_{fold}"
    tmp.mkdir(parents=True, exist_ok=True)
    E.OUT = tmp
    E.run_dataset(name, only_block=(seed, fold))
    return seed, fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import e1b_run as E
    import e1_run as R
    fout = E.OUT / f"{a.name}.csv"
    done = E.done_blocks(fout)
    todo = [(s, f) for s in R.SEEDS for f in range(1, 6) if (s, f) not in done]
    print("todo", len(todo), todo, flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for fu in as_completed([ex.submit(one, a.name, s, f) for s, f in todo]):
            print("DONE block", fu.result(), flush=True)
    with open(fout, "a", newline="") as out:
        for s, f in sorted(todo):
            p = HERE / "e1b_tmp" / a.name / f"{s}_{f}" / f"{a.name}.csv"
            rows = list(csv.reader(open(p)))[1:]
            assert rows, p
            csv.writer(out).writerows(rows)
    print("MERGED", len(todo), "blocks into", fout, flush=True)


if __name__ == "__main__":
    main()
