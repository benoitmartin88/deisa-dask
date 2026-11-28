"""Regression tests: a failed rank must not leave its peers blocked in a collective.

This is the mechanism behind the intermittent full-suite stall: ``async_map``/``async_close_bridges`` run one
collective step as ``asyncio.gather`` over ``asyncio.to_thread`` tasks. When one rank raises (a transient dask error
under load, a dead client, ...) the other ranks stay parked in a FakeComm collective that can never complete, and
``asyncio.run``'s executor shutdown then joins those threads forever. The xdist worker never reports the test, so the
controller waits in ``DSession.loop_once`` for a result that never comes and the whole run hangs at ~99% with no
crash, no INTERNALERROR and every worker idle.
"""

import time

import pytest
from utils import CollectiveAborted, FakeComm, async_map

pytestmark = pytest.mark.timeout(60)


def _bcast_from_root(state, rank):
    return FakeComm(state, rank).bcast(None, root=0)


def _failures(func):
    """Run ``func`` and return the exception it raised (None on success)."""
    try:
        func()
    except BaseException as exc:  # noqa: BLE001 - the point is to capture whatever ended the step
        return exc
    return None


def test_failed_rank_does_not_leave_peers_blocked():
    """A rank failing before the collective must end the step instead of parking its peers."""
    state = FakeComm.State(4)

    def run(rank):
        if rank == 0:
            raise RuntimeError("transient dask error on rank 0")
        return _bcast_from_root(state, rank)

    start = time.monotonic()
    failure = _failures(lambda: async_map(range(4), run))
    elapsed = time.monotonic() - start

    assert failure is not None, "the step must fail, not return as if every rank took part"
    assert elapsed < 30, f"the step took {elapsed:.1f}s: a peer waited for a rank that will never arrive"


def test_peers_already_waiting_raise_collective_aborted():
    """Peers already parked in the collective are woken with CollectiveAborted, not left waiting."""
    state = FakeComm.State(4)
    aborted = []

    def run(rank):
        if rank == 0:
            time.sleep(0.2)  # let the peers park in bcast first
            raise RuntimeError("scheduler gone")
        try:
            return _bcast_from_root(state, rank)
        except CollectiveAborted:
            aborted.append(rank)
            raise

    start = time.monotonic()
    failure = _failures(lambda: async_map(range(4), run))
    elapsed = time.monotonic() - start

    assert failure is not None, "the step must fail"
    assert sorted(aborted) == [1, 2, 3], f"expected the 3 peers to give up, got ranks {sorted(aborted)}"
    assert elapsed < 30, f"the peers waited {elapsed:.1f}s instead of raising"


def test_aborted_communicator_raises_instead_of_blocking():
    """Once a communicator is aborted, its collectives fail loudly rather than waiting for a gone rank."""
    state = FakeComm.State(2)
    state.abort(RuntimeError("rank 0 died"))

    start = time.monotonic()
    with pytest.raises(CollectiveAborted):
        FakeComm(state, 1).bcast(None, root=0)
    assert time.monotonic() - start < 30


def test_healthy_collective_still_works_after_a_failed_step():
    """A failed step must not poison later, unrelated communicators."""
    broken = FakeComm.State(4)

    def run(rank):
        if rank == 0:
            raise RuntimeError("boom")
        return _bcast_from_root(broken, rank)

    _failures(lambda: async_map(range(4), run))

    healthy = FakeComm.State(4)
    assert async_map(range(4), lambda rank: FakeComm(healthy, rank).bcast(rank, root=0)) == [0, 0, 0, 0]
    assert async_map(range(4), lambda rank: FakeComm(healthy, rank).barrier()) == [None, None, None, None]
