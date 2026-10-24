"""How long a backward run takes as the number of receptors grows.

Runs ``rewind.backtrack`` on the China 36 km WRF records (169 x 113 x 48; the history files
``wrfout_d01_YYYY-MM-DD_00:00:00`` of ``/mnt/x/china_new``) for ``--hours`` hours back
with 1, 8, 32, ... receptors, all surface boxes observed at the end of the met, and reports the seconds per 300 s step. The time of a met record is taken from the log line
``backtrack`` writes per record, and the median over the records is used, so that the records
in which a new step function is compiled do not count.

Run: python benchmarks/bench_tracers.py --out benchmarks/output/tracers_gpu.json
     JAX_PLATFORMS=cpu python benchmarks/bench_tracers.py --out benchmarks/output/tracers_cpu.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import jax
import numpy as np

import rewind
from rewind import wrf

DX, DT, STEPS_PER_RECORD, TOPK = 36000.0, 300.0, 6, 6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrf-dir", default="/mnt/x/china_new")
    ap.add_argument("--end", default="2018-03-03T00:00")
    ap.add_argument("--hours", type=int, default=12)
    ap.add_argument("--receptors", type=int, nargs="+", default=[1, 8, 32, 64, 96])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    end = dt.datetime.fromisoformat(a.end)
    nrec = a.hours * 2
    records = wrf.WRFRecords(a.wrf_dir, end - dt.timedelta(hours=a.hours), nrec)
    met = [records[r] for r in range(nrec)]  # read once, so that the timing is the transport
    grid = records.grid(DX)
    nx, ny, _ = grid.shape
    rng = np.random.default_rng(0)
    device = jax.devices()[0]
    rows = []
    for nr in a.receptors:
        receptors = [
            rewind.Receptor(int(rng.integers(20, nx - 20)), int(rng.integers(20, ny - 20)))
            for _ in range(nr)
        ]
        stamps = [time.perf_counter()]
        try:
            res = rewind.backtrack(
                receptors,
                met,
                grid,
                dt=DT,
                steps_per_record=STEPS_PER_RECORD,
                topk=TOPK,
                log=lambda line: stamps.append(time.perf_counter()),
            )
        except Exception as error:  # out of memory on the card ends the sweep
            print(f"{nr:4d} receptors: stopped, {type(error).__name__}: {str(error)[:200]}")
            break
        per_record = np.diff(stamps)
        stats = getattr(device, "memory_stats", lambda: None)() or {}
        row = {
            "receptors": nr,
            "seconds_per_step": float(np.median(per_record)) / STEPS_PER_RECORD,
            "seconds_total": float(stamps[-1] - stamps[0]),
            "substeps_median": float(np.median(res.substeps[:, 0])),
            "peak_gb": stats.get("peak_bytes_in_use", 0) / 2**30,
        }
        rows.append(row)
        print(
            f"{nr:4d} receptors: {1000 * row['seconds_per_step']:8.1f} ms per step, "
            f"{row['seconds_total']:7.1f} s for {a.hours} h, peak memory {row['peak_gb']:.2f} GB",
            flush=True,
        )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(
            {"device": str(device), "platform": device.platform, "grid": list(grid.shape),
             "hours": a.hours, "rows": rows},
            f,
            indent=1,
        )  # fmt: skip
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
