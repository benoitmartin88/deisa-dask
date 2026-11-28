"""Regression tests: a teardown collective must never nest inside an in-flight collective step.

The full suite could hang at ~93-99% under ``pytest -n auto --dist loadgroup`` with no failing test: one xdist worker
stopped reporting the test it had been given. The py-spy capture of the live stall shows the shape (see
``test/test_collective_abort.py`` for the sibling mechanism):

* the xdist worker's ``MainThread`` was inside ``TestSimulation.__del__`` -> ``async_close_bridges`` ->
  ``_run_collective`` -> ``loop.run_until_complete``, i.e. a **destructor started its own collective step** midway
  through a test, and
* the close's participant threads were parked in ``FakeComm.Free`` while the ranks of the still-open *send* step were
  parked in ``FakeComm.bcast`` -- two collective steps re-entering the same communicators.

A ``Free`` that needs a rank which is parked inside another step can never complete, so the destructor -- running on
whichever thread dropped the last reference -- parks forever and the worker never reports. These tests pin both halves
of the fix: a nested step is refused instead of run, and the destructor skips a close that would nest.
"""

import threading
import time
from typing import Callable, Dict, Optional

import pytest
from TestSimulator import TestSimulation
from utils import FakeComm, NestedCollective, async_map, collective_step_in_flight

from deisa.dask import Bridge

pytestmark = pytest.mark.timeout(60)


class _ClosingBridge(Bridge):
    """A bridge that only takes part in ``Bridge.close``'s coordinated step (no client, no handshake needed).

    ``async_close_bridges`` gathers ``Bridge.close`` over the simulation's bridges, so a stand-in only has to provide
    what that path reads: a world communicator (its barrier synchronizes the closed ranks) and the per-array
    sub-communicators, whose ``Free`` is the collective that parks when one of its members is still inside another
    step. ``Bridge.__init__`` is deliberately not called: it would need a dask client and a handshake. The bridge is
    numbered non-zero because rank 0's close also drives the handshake actor, which these tests do not exercise.
    """

    def __init__(self, comm: FakeComm, array_comms: Dict[str, FakeComm], bridge_id: int = 1) -> None:
        self.id = bridge_id
        self.comm = comm
        self._array_comms = dict(array_comms)
        self._has_close_been_called = False
        self.handshake = None
        self.client = None


class _HeldStep:
    """One collective step held in flight by a background thread, its peer parked in a communicator collective.

    ``:param state:`` communicator the peer parks in (it waits in ``bcast`` for a root that only sends when the step is
    released, so no wall-clock timing decides when the peer is parked -- ``ready`` is set from inside the collective).
    ``:param action:`` what the step's other rank does while the step is still in flight, before it releases the peer.

    Exiting the context manager lets the step finish normally: the holding rank broadcasts, the parked peer returns.
    """

    def __init__(self, state: FakeComm.State, action: Callable[[], None]) -> None:
        self._state = state
        self._action = action
        self._parked = threading.Event()
        self._release = threading.Event()
        self.failure: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="held-collective-step", daemon=True)

    def _participant(self, rank: int) -> None:
        if rank != 0:
            # Park inside the step's collective: the root only broadcasts once the step is released.
            self._parked.set()
            assert FakeComm(self._state, rank).bcast(None, root=0) == "released"
            return
        assert self._parked.wait(30), "the peer never parked in the step's collective"
        self._action()
        assert self._release.wait(30), "the held step was never released"
        FakeComm(self._state, 0).bcast("released", root=0)

    def _run(self) -> None:
        try:
            async_map(range(self._state.size), self._participant)
        except BaseException as exc:  # noqa: BLE001 - surfaced through ``failure`` instead of lost in the thread
            self.failure = exc

    def __enter__(self) -> "_HeldStep":
        self._thread.start()
        assert self._parked.wait(30), "the step never started"
        assert collective_step_in_flight() is not None, "the step should be registered as in flight"
        return self

    def __exit__(self, *exc_info) -> bool:
        self._release.set()
        self._thread.join(30)
        assert not self._thread.is_alive(), "the held step never finished"
        assert self.failure is None, f"the held step failed instead of completing: {self.failure!r}"
        assert collective_step_in_flight() is None, "the step stayed registered as in flight after its thread ended"
        return False


def test_nested_collective_is_refused_while_a_step_is_in_flight():
    """A second step started during one must raise instead of re-entering the collectives the first one is using."""
    state = FakeComm.State(2)
    failures = []

    def attempt() -> None:
        try:
            async_map([0], lambda rank: None)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            failures.append(exc)

    with _HeldStep(state, attempt):
        pass

    assert len(failures) == 1, f"the nested step was not refused, got {failures}"
    assert isinstance(failures[0], NestedCollective), f"wrong failure for a nested step: {failures[0]!r}"
    assert "in flight" in str(failures[0]), f"the error should name the step it collided with: {failures[0]}"


def test_gc_triggered_destructor_does_not_join_the_step_that_dropped_it():
    """The stall itself: a simulation collected inside an active step must not close through its collectives.

    Shape of the py-spy capture: the step's peer is parked in the array's sub-communicator, and the destructor's
    ``Bridge.close`` -> ``Free`` would wait for that peer, which is waiting for the step -- a deadlock the destructor
    cannot escape. The destructor runs on the thread that dropped the last reference, exactly as here.
    """
    sub_comm_state = FakeComm.State(2)  # one array's sub-communicator; rank 1 is still inside the step
    bridge = _ClosingBridge(
        comm=FakeComm(FakeComm.State(1), 0), array_comms={"temperature": FakeComm(sub_comm_state, 0)}
    )
    simulation = TestSimulation.__new__(TestSimulation)
    simulation.bridges = [bridge]
    holder = [simulation]
    del simulation  # only ``holder`` keeps the simulation alive now

    with _HeldStep(sub_comm_state, holder.clear):
        pass

    assert holder == [], "the test must have dropped the simulation from inside the step"
    assert not sub_comm_state.freed, "the destructor freed the sub-communicator the step's peer is parked in"
    assert bridge._has_close_been_called, (
        "the skipped close must disarm the bridges, or Bridge.__del__ retries the same collective and hangs instead"
    )


def test_destructor_still_closes_when_no_step_is_in_flight():
    """The skip is conditional: with nothing in flight the destructor still frees the sub-communicators."""
    sub_comm_state = FakeComm.State(1)
    bridge = _ClosingBridge(
        comm=FakeComm(FakeComm.State(1), 0), array_comms={"temperature": FakeComm(sub_comm_state, 0)}
    )
    simulation = TestSimulation.__new__(TestSimulation)
    simulation.bridges = [bridge]

    assert collective_step_in_flight() is None
    TestSimulation.__del__(simulation)

    assert bridge._has_close_been_called, "the destructor skipped a close that could not block"
    assert sub_comm_state.freed, "the sub-communicator was not freed by the close"
    assert collective_step_in_flight() is None


def test_aborted_step_does_not_poison_later_teardown():
    """Once the failed step is over, a destructor close works again: the in-flight marker is not sticky."""
    state = FakeComm.State(2)

    def participant(rank: int):
        if rank == 1:
            return FakeComm(state, rank).bcast(None, root=0)
        time.sleep(0.2)  # let the peer park, then fail
        raise RuntimeError("scheduler gone")

    with pytest.raises(RuntimeError):
        async_map(range(2), participant)

    assert collective_step_in_flight() is None, "a failed step must not stay registered as in flight"

    sub_comm_state = FakeComm.State(1)
    bridge = _ClosingBridge(
        comm=FakeComm(FakeComm.State(1), 0), array_comms={"temperature": FakeComm(sub_comm_state, 0)}
    )
    simulation = TestSimulation.__new__(TestSimulation)
    simulation.bridges = [bridge]

    TestSimulation.__del__(simulation)
    assert sub_comm_state.freed, "a close after a failed step must still free the sub-communicator"
