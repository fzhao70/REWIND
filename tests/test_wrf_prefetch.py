"""``WRFRecords`` reads ahead in the direction of use, and shares records between instances.

The reader is replaced by a function that only notes what it was asked for, so no WRF file is
needed (the folder only has to hold files of the right names).
"""

from __future__ import annotations

import collections
import datetime as dt
import os
import threading
import time

import pytest

from rewind import wrf

START = dt.datetime(2018, 3, 1, 0, 0)


@pytest.fixture
def reads(tmp_path, monkeypatch):
    """Two days of empty files, and the list of ``(file, record, thread)`` that were read."""
    for day in (1, 2):
        (tmp_path / f"wrfout_d01_2018-03-0{day}_mean.nc").write_bytes(b"")
    seen = []

    def read_record(path, r, *, margin=5):
        seen.append((os.path.basename(path), r, threading.current_thread().name))
        time.sleep(0.01)
        return ("record", os.path.basename(path), r, margin)

    monkeypatch.setattr(wrf, "read_record", read_record)
    monkeypatch.setattr(wrf, "_SHARED", collections.OrderedDict())
    wrf.record_cache_size(0)
    yield str(tmp_path), seen
    wrf.record_cache_size(0)


def settle(records):
    for future in list(records._pending.values()):
        future.result()


def test_a_backward_run_is_read_ahead_downwards(reads):
    folder, seen = reads
    records = wrf.WRFRecords(folder, START, 60)
    for r in range(59, 30, -1):  # what backtrack asks: r, then r - 1 for the tendency
        records[r]
        records[r - 1]
        settle(records)
        assert r - 2 in records._pending  # the next one is on its way before it is asked for
    asked = [(f, r) for f, r, _ in seen]
    assert len(asked) == len(set(asked))  # no record read twice
    assert not any(f.endswith("03-02_mean.nc") and r > 11 for f, r in asked)  # nothing above 59
    workers = {t for _, _, t in seen if t.startswith("rewind-wrf")}
    assert len(workers) == 1 and sum(t in workers for _, _, t in seen) > 25  # one worker thread


def test_a_forward_run_is_read_ahead_upwards(reads):
    folder, seen = reads
    records = wrf.WRFRecords(folder, START, 60)
    for r in range(20):
        records[r]
        settle(records)
        assert r + 1 in records._pending
    assert max(r for _, r, _ in seen) <= 20 + 1


def test_the_first_access_reads_both_neighbours_ahead(reads):
    folder, _ = reads
    records = wrf.WRFRecords(folder, START, 60)
    records[30]
    assert set(records._pending) == {29, 31}


def test_records_are_those_of_a_direct_read_and_come_from_the_right_file(reads):
    folder, _ = reads
    lazy = wrf.WRFRecords(folder, START, 60)
    direct = wrf.WRFRecords(folder, START, 60, prefetch=0)
    for r in (59, 58, 58, 57, 3, 2, 50, 49, 48):
        assert lazy[r] == direct[r]
    assert lazy[50] == ("record", "wrfout_d01_2018-03-02_mean.nc", 2, 5)
    assert lazy[47] == ("record", "wrfout_d01_2018-03-01_mean.nc", 47, 5)


def test_out_of_range_is_an_error(reads):
    folder, _ = reads
    records = wrf.WRFRecords(folder, START, 4)
    with pytest.raises(IndexError):
        records[4]
    with pytest.raises(IndexError):
        records[-1]


def test_only_the_last_few_records_are_kept(reads):
    folder, _ = reads
    records = wrf.WRFRecords(folder, START, 60, keep=3)
    for r in range(10):
        records[r]
    assert len(records._cache) == 3 and set(records._cache) == {7, 8, 9}


def test_records_are_shared_between_instances_when_asked(reads):
    folder, seen = reads
    assert wrf.record_cache_size(10) == 10
    first = wrf.WRFRecords(folder, START, 12, prefetch=0)
    for r in range(12):
        first[r]
    n = len(seen)
    second = wrf.WRFRecords(folder, START + dt.timedelta(hours=2), 8, prefetch=0)
    for r in range(8):
        second[r]
    assert len(seen) == n  # records 4 .. 11 of the first are records 0 .. 7 of the second
    assert second[0] is first[4]
    assert wrf.record_cache_size(0) == 0
