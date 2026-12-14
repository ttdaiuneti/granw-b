"""Local copies of the UCI/GitHub files read by the dataset loaders.

pandas.read_csv on an http(s) URL reads uci_cache/<sha1 of the URL>.data instead. A missing file is
downloaded once, with a timeout and retries; with GRANWB_OFFLINE=1 a missing file is an error, so a
run can be checked to use the shipped copies only. Imported by the top-level modules before the
cofrs_code loaders (same mechanism as v4/netcache.py of the cofrs repository)."""
import hashlib
import os
import time
import urllib.request

import pandas as pd

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uci_cache")
os.makedirs(CACHE, exist_ok=True)
_orig = pd.read_csv


def _local(url):
    fn = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest() + ".data")
    if not os.path.exists(fn):
        if os.environ.get("GRANWB_OFFLINE") == "1":
            raise FileNotFoundError(f"{url} is not in uci_cache/ (GRANWB_OFFLINE=1)")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                with open(fn + ".tmp", "wb") as fh:
                    fh.write(data)
                os.replace(fn + ".tmp", fn)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5)
    return fn


def read_csv(path, *a, **k):
    if isinstance(path, str) and path.startswith(("http://", "https://")):
        path = _local(path)
    return _orig(path, *a, **k)


if getattr(pd.read_csv, "__name__", "") != "read_csv_cached":
    read_csv.__name__ = "read_csv_cached"
    pd.read_csv = read_csv
