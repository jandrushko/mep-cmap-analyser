"""The Spike2 reader opens files lazily and loads only what is analysed.

It used to read every channel of every block at full precision, three or four
times per analysis, although one analogue and one event channel are used. On
a 260 MB recording that peaked near 2 GB: slow on the desktop and more than a
browser tab can hold. Values must be unchanged; these tests guard the parts of
that which do not need a recording.
"""
import inspect

import numpy as np
import pytest

neo = pytest.importorskip("neo")
import quantities as pq

from mep_cmap.formats import spike2_smr as R

SRC = inspect.getsource(R)


def _segment(sig_start, sig_len, event_times):
    seg = neo.Segment()
    seg.analogsignals.append(neo.AnalogSignal(
        np.zeros((sig_len, 1)), units="mV", sampling_rate=1000 * pq.Hz,
        t_start=sig_start * pq.s))
    seg.events.append(neo.Event(np.asarray(event_times) * pq.s,
                                labels=np.array(["A"] * len(event_times))))
    return seg


@pytest.mark.parametrize("sig_start,sig_len,events", [
    (0.0, 5000, [1.0, 2.0]),          # events inside the signal
    (2.0, 1000, [1.5, 2.5]),          # an event BEFORE the signal starts
    (0.0, 1000, [0.5, 1.7]),          # an event AFTER the signal ends
    (1.0, 1000, []),                  # no events
])
def test_block_bounds_follow_the_fully_loaded_rule(sig_start, sig_len, events):
    seg = _segment(sig_start, sig_len, events)
    a, b = R._seg_bounds(seg)
    assert a == seg.t_start and b == seg.t_stop


def test_loaded_leaves_loaded_objects_alone():
    sig = neo.AnalogSignal(np.ones((3, 1)), units="mV", sampling_rate=1 * pq.Hz)
    assert R._loaded(sig) is sig


def test_the_file_is_opened_lazily():
    assert "read_block(lazy=True)" in SRC
    assert "read_block(lazy=False)" not in SRC


def test_block_bounds_never_come_from_neo_directly():
    # A lazy Segment's own t_start/t_stop can differ from a loaded one's.
    for bad in ("sg.t_start", "sg.t_stop", "seg.t_start", "seg.t_stop"):
        assert bad not in SRC, f"{bad} used; go through _seg_bounds"


def test_samples_and_times_are_loaded_before_use():
    for needle in ("np.asarray(_loaded(first))", "np.asarray(_loaded(sig))",
                   "_t = _loaded(_t)", "_loaded(ch).times",
                   "_get_event_codes(_loaded(ch))", "_get_event_codes(_loaded(target))",
                   "trig_sig = _loaded("):
        assert needle in SRC, needle
