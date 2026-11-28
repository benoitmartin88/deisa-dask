# =============================================================================
# Copyright (C) 2026 Commissariat a l'energie atomique et aux energies alternatives (CEA)
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the names of CEA, nor the names of the contributors may be used to
#   endorse or promote products derived from this software without specific
#   prior written  permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# =============================================================================
import asyncio
import contextvars
import multiprocessing
import queue
import textwrap
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import dask.array as da
import numpy as np
from deisa.core import ICommunicator

from deisa.dask import Bridge


def wait_for(predicate, timeout=5.0, interval=0.01, nb_checks=1):
    """
    Wait until predicate() is True for nb_checks consecutive evaluations.

    Args:
        predicate: callable returning bool
        timeout: max time to wait (seconds)
        interval: delay between checks
        nb_checks: number of consecutive successful checks required

    Returns:
        True if condition satisfied, False otherwise
    """
    start = time.time()
    consecutive = 0

    while time.time() - start < timeout:
        if predicate():
            consecutive += 1
            if consecutive >= nb_checks:
                return True
        else:
            consecutive = 0  # reset if the condition breaks

        time.sleep(interval)

    return False


def dask_array_element_wise_equal(a, b):
    assert isinstance(a, da.Array) or issubclass(type(b), da.Array), "a and b must be dask arrays"
    assert isinstance(b, da.Array) or issubclass(type(b), da.Array), "a and b must be dask arrays"
    return (a.compute() == b.compute()).all(), "a and b are not equal"


class CollectiveAborted(RuntimeError):
    """A communicator collective failed because another participating rank did.

    Raised inside the threads that were still waiting in a collective after one of their peers raised: the collective
    can never complete (the missing rank has already left it), so waiting is pointless.
    """


class NestedCollective(RuntimeError):
    """A collective step was started while another step's ranks are still inside collectives.

    Steps are process-wide in this harness (``async_map`` / ``async_close_bridges`` gather one thread per MPI rank and
    each rank can park in a ``FakeComm`` collective waiting for a peer), so a second step started meanwhile re-enters
    those same communicators from the thread the outer step is waiting on: its own waits can never be satisfied and the
    calling thread parks in ``run_until_complete``. The ``TestSimulation.__del__`` -> ``async_close_bridges`` path is
    the one that bit us: the collector runs the destructor on whichever thread dropped the last reference, so a
    teardown close started during an active step froze that thread and, under xdist, the whole run stalled with no
    failing test to point at. Raised *before* the nested step creates its loop or touches a communicator, so the caller
    can skip its close instead of wedging.
    """


# Communicators that may have a thread blocked in a collective right now. Weak so a leaked (or already collected)
# simulation cannot keep its communicator state alive; only the abort path below ever iterates it.
_LIVE_COMM_STATES: "weakref.WeakSet[FakeComm.State]" = weakref.WeakSet()


class _CollectiveStep:
    """Bookkeeping for one collective step: lets a failed rank unblock its peers.

    One instance per step, handed to each of the step's threads. ``failure`` is set by the rank that raised; the ranks
    still parked in a collective read it and raise ``CollectiveAborted`` instead of waiting for a rank that already
    left the collective. ``:param failure:`` the first exception raised by any rank of the step. ``:param origin:``
    what started the step, for the nested-step error message. ``:param finished:`` True once the step's loop has
    joined its threads; until then the step is in flight and a second step must not start (see ``NestedCollective``).
    """

    __slots__ = ("failure", "origin", "finished")

    def __init__(self, origin: str = "collective step") -> None:
        self.failure: Optional[BaseException] = None
        self.origin = origin
        self.finished = False


# Steps still in flight in this process (a step leaves the set only when its loop has joined its threads). Regular set,
# not weak: an unfinished step must stay visible precisely when its threads are parked forever and nothing else
# references it -- that is the state the nested-step check has to see.
_LIVE_STEPS: "set[_CollectiveStep]" = set()


def collective_step_in_flight() -> Optional[_CollectiveStep]:
    """Return the collective step currently running in this process, if any.

    A step is in flight from the moment it starts until its event loop has joined its participant threads, so a
    non-``None`` result means some ranks may be parked inside a collective right now.
    """
    for step in _LIVE_STEPS:
        if not step.finished:
            return step
    return None


# Per-thread view of the step that thread belongs to. ``asyncio.to_thread`` copies the context, so setting this before
# the tasks are created makes it visible inside every participant without threading it through user code.
_CURRENT_STEP: "contextvars.ContextVar[Optional[_CollectiveStep]]" = contextvars.ContextVar(
    "deisa_collective_step", default=None
)


def _step_failure() -> Optional[BaseException]:
    """Return the failure of the collective step this thread belongs to, if it already happened."""
    step = _CURRENT_STEP.get()
    return None if step is None else step.failure


def _abort_blocked_collectives(exc: BaseException) -> None:
    """Abort every communicator whose threads are blocked in a collective.

    Called when one thread of a collective step failed: its peers are still inside a collective (``bcast``, ``gather``,
    ``barrier``, ...) that lost a participant and therefore can never complete. Aborting the state wakes them up with
    ``CollectiveAborted`` so the step ends instead of blocking the thread forever. This mirrors what MPI does on a
    failed rank (abort the job); without it, one transient error parks an xdist worker mid-test forever, so the
    controller waits for a test result that never comes and the whole run stalls with no failing test to point at.
    """
    for state in list(_LIVE_COMM_STATES):
        if state.waiters:
            state.abort(exc)


def _run_collective(coro_factory, *, origin: str = "collective step") -> Any:
    """Run one collective step (a gather of thread-bound communicator calls) to completion or a clean failure.

    ``:param coro_factory:`` zero-argument callable returning the awaitable that gathers the step's threads.
    ``:param origin:`` what started the step, used to name it when a nested step is refused.

    Unlike ``asyncio.run`` this cannot outlive its own executors: when one participant raises, its peers are still
    blocked in a collective that can never complete, and ``asyncio.run``'s shutdown joins them forever. Here the failed
    step is published and the blocked communicators are aborted first (see ``_abort_blocked_collectives``), so the
    survivors raise and the joining shutdown is bounded.

    A step started while another one is still in flight is refused (``NestedCollective``) instead of run: the ranks of
    the outer step are inside collectives on the very communicators the new step would use, so the new step would wait
    for threads that are themselves waiting -- the deadlock that froze xdist workers when a GC-triggered
    ``TestSimulation.__del__`` closed bridges during an active step.
    """
    running = collective_step_in_flight()
    if running is not None:
        raise NestedCollective(
            f"refusing to start '{origin}': the '{running.origin}' step is still in flight, so a nested step would "
            f"re-enter communicator collectives from a thread the outer step's ranks are waiting on"
        )

    step = _CollectiveStep(origin)
    _LIVE_STEPS.add(step)
    reset = _CURRENT_STEP.set(step)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro_factory())
    except BaseException as exc:
        step.failure = exc
        _abort_blocked_collectives(exc)
        raise
    finally:
        _CURRENT_STEP.reset(reset)
        try:
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()
            asyncio.set_event_loop(None)
            # Only now are the participant threads gone: until the executor join above returned, a nested step would
            # still have been refused.
            step.finished = True
            _LIVE_STEPS.discard(step)


def _run_participant(step: Optional[_CollectiveStep], func, *args, **kwargs) -> Any:
    """Run one rank's part of a collective step, publishing its failure for the ranks still in a collective."""
    try:
        return func(*args, **kwargs)
    except BaseException as exc:
        if step is not None and step.failure is None:
            step.failure = exc
        raise


async def _gather_participants(func, items, *args, **kwargs):
    """Gather one thread per participant of the current collective step.

    ``:param func:`` the per-rank call (a ``Bridge`` method, typically), ``:param items:`` its per-rank argument.
    Failures are published on the step (see ``_run_participant``) so the other ranks leave their collective.
    """
    step = _CURRENT_STEP.get()
    return await asyncio.gather(
        *[asyncio.to_thread(_run_participant, step, func, item, *args, **kwargs) for item in items]
    )


def _callable_name(func: Callable) -> str:
    """Name a step by the call it gathers (``Bridge.close`` -> ``close``), for logs and nested-step errors."""
    return getattr(func, "__name__", None) or type(func).__name__


def async_map(iterable, func, *args, **kwargs):
    """Run ``func`` on every item of ``iterable`` as one collective step (one thread per item)."""
    items = list(iterable)

    async def _f():
        return await _gather_participants(func, items, *args, **kwargs)

    return _run_collective(_f, origin=f"async_map({_callable_name(func)})")


def async_close_bridges(bridges: List[Bridge], timestep: int):
    """Close every bridge as one collective step (``Bridge.close`` coordinates through the communicator)."""

    async def _close_bridges():
        return await _gather_participants(Bridge.close, bridges, timestep=timestep)

    return _run_collective(_close_bridges, origin="async_close_bridges(close)")


def run_on_all_ranks(comm_builder, fn):
    """
    MPI-style:
        - build one communicator per rank
        - run fn(comm) in parallel
    """

    base = comm_builder()
    size = base.Get_size()

    results = [None] * size
    errors = queue.Queue()

    def worker(rank: int):
        try:
            comm = comm_builder().clone(rank)
            results[rank] = fn(comm)
        except BaseException as e:
            errors.put((rank, e))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(size)]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if not errors.empty():
        rank, exc = errors.get()
        raise AssertionError(f"Rank {rank} failed") from exc

    return results


def _make_callback(name: str, body: str, params: str = "arr") -> Callable:
    """Compile ``def <name>(<params>): <body>`` and return the function with ``__source__`` set.

    Shared by analyzer tests so ``analyze_callback`` can walk source via ``inspect.getsource``. The compiled filename is
    generic (``<test-utils:name>``); no test asserts on the filename.
    """
    src = textwrap.dedent(f"def {name}({params}):\n{textwrap.indent(body, '    ')}")
    scope: Dict[str, Any] = {}
    exec(compile(src, f"<test-utils:{name}>", "exec"), scope)
    fn = scope[name]
    fn.__source__ = src  # type: ignore[attr-defined]
    return fn


def _analyze(body: str, params: str = "arr", name: str = "analyze_cb", meta: Dict[str, Any] = None) -> Any:
    """Build a callback from ``body`` and run ``_analyze_callback_for_branches`` against ``meta``.

    Defaults to a single array ``f`` with an (8, 8) global shape and (4, 4) chunk shape.
    """
    from deisa.dask.branch import _analyze_callback_for_branches

    if meta is None:
        meta = {"f": {"global_shape": (8, 8), "chunk_shape": (4, 4)}}
    cb = _make_callback(name, body, params=params)
    return _analyze_callback_for_branches(cb, meta)


def _scalar(value: Any) -> float:
    """Unwrap a (1, 1) keepdims partial (sum chunk layer has keepdims=True) to a scalar."""
    return float(np.asarray(value).reshape(-1)[0])


class FakeComm(ICommunicator):
    class State:
        def __init__(self, size: int, mode: Literal["thread", "process"] = "thread"):
            self.size = size

            if mode == "thread":
                self.condition = threading.Condition()
            elif mode == "process":
                self.condition = multiprocessing.Condition()
            else:
                raise ValueError(f"Invalid mode: {mode}")

            # gather state
            self.gather_data: dict[int, Any] = {}
            self.gather_result: Optional[list[Any]] = None
            self.gather_count = 0
            self.gather_generation = 0

            # bcast state
            self.bcast_value: Any = None
            self.bcast_ready = False
            self.bcast_count = 0
            self.bcast_generation = 0

            # split state
            self.split_data: dict[int, tuple[Any, int]] = {}
            self.split_comms: Optional[dict[int, Optional["FakeComm"]]] = None
            self.split_count = 0
            self.split_generation = 0

            # barrier state
            self.barrier_count = 0
            self.barrier_generation = 0

            # free state
            self.free_generation = 0
            self.free_count = 0
            self.freed = False
            self.free_phase_done = False

            # collective failure state: set by ``abort`` when a rank leaves a collective it entered, so the ranks still
            # waiting inside it raise ``CollectiveAborted`` instead of waiting for a participant that will never come.
            self.aborted: Optional[BaseException] = None
            self.waiters = 0

            _LIVE_COMM_STATES.add(self)

        def abort(self, exc: BaseException) -> None:
            """Abort the communicator: wake every thread blocked in a collective and make it raise.

            ``:param exc:`` the failure that made the current collective impossible to complete.
            """
            with self.condition:
                if self.aborted is None:
                    self.aborted = exc
                self.condition.notify_all()

        def wait_collective(self, predicate) -> None:
            """Wait for ``predicate`` (a collective's completion condition) or fail when the collective is impossible.

            Must be called with ``self.condition`` held, like every other collective update. ``:param predicate:``
            zero-argument callable returning True once the collective completed for this rank.

            The wait ends early when another rank of the same step failed (``_COLLECTIVE_STEP_FAILURE``) or when this
            communicator was aborted: the collective can then never complete, so raising is the only way out.
            """
            self.waiters += 1
            try:
                self.condition.wait_for(lambda: predicate() or self.aborted is not None or _step_failure() is not None)
            finally:
                self.waiters -= 1

            if not predicate():
                failure = self.aborted or _step_failure()
                if failure is not None:
                    raise CollectiveAborted(
                        "a participating rank failed, so this collective can never complete"
                    ) from failure

    def __init__(self, state: State, rank: int):
        self._state = state
        self._rank = rank

    def clone(self, rank: int) -> "FakeComm":
        return FakeComm(self._state, rank)

    def Get_rank(self) -> int:
        self._check_valid()
        return self._rank

    def Get_size(self) -> int:
        self._check_valid()
        return self._state.size

    def gather(self, data: Any, root: int = 0) -> Optional[list[Any]]:
        self._check_valid()
        state = self._state

        with state.condition:
            generation = state.gather_generation

            state.gather_data[self._rank] = data

            if len(state.gather_data) == state.size:
                state.gather_result = [state.gather_data[r] for r in range(state.size)]
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.gather_result is not None)

            result = state.gather_result

            state.gather_count += 1

            if state.gather_count == state.size:
                state.gather_data = {}
                state.gather_result = None
                state.gather_count = 0
                state.gather_generation += 1
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.gather_generation != generation)

        return result if self._rank == root else None

    def bcast(self, obj: Any, root: int = 0) -> Any:
        self._check_valid()
        state = self._state

        with state.condition:
            generation = state.bcast_generation

            if self._rank == root:
                state.bcast_value = obj
                state.bcast_ready = True
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.bcast_ready)

            result = state.bcast_value

            state.bcast_count += 1

            if state.bcast_count == state.size:
                state.bcast_value = None
                state.bcast_ready = False
                state.bcast_count = 0
                state.bcast_generation += 1
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.bcast_generation != generation)

            return result

    def barrier(self) -> None:
        self._check_valid()
        state = self._state

        with state.condition:
            generation = state.barrier_generation
            state.barrier_count += 1

            if state.barrier_count == state.size:
                state.barrier_count = 0
                state.barrier_generation += 1
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.barrier_generation != generation)

    def Split(self, color: Any, key: int = 0) -> Optional["FakeComm"]:
        self._check_valid()
        state = self._state

        with state.condition:
            generation = state.split_generation

            state.split_data[self._rank] = (color, key)

            if len(state.split_data) == state.size:
                groups: dict[Any, list[tuple[int, int]]] = {}

                for rank, (c, k) in state.split_data.items():
                    if c is None:  # MPI_UNDEFINED
                        continue
                    groups.setdefault(c, []).append((rank, k))

                split_comms: dict[int, Optional["FakeComm"]] = {}

                for members in groups.values():
                    members.sort(key=lambda x: (x[1], x[0]))

                    new_state = FakeComm.State(len(members))

                    for new_rank, (old_rank, _) in enumerate(members):
                        split_comms[old_rank] = FakeComm(new_state, new_rank)

                for rank in range(state.size):
                    split_comms.setdefault(rank, None)

                state.split_comms = split_comms
                state.condition.notify_all()

            else:
                state.wait_collective(lambda: state.split_comms is not None)

            result = state.split_comms[self._rank]

            state.split_count += 1

            if state.split_count == state.size:
                state.split_data = {}
                state.split_comms = None
                state.split_count = 0
                state.split_generation += 1
                state.condition.notify_all()
            else:
                state.wait_collective(lambda: state.split_generation != generation)

            return result

    def Free(self) -> None:
        state = self._state

        with state.condition:
            if state.freed:
                return  # idempotent

            generation = state.free_generation
            state.free_count += 1

            # LAST rank arrives
            if state.free_count == state.size:
                state.free_count = 0
                state.free_generation += 1

                # release phase first (important!)
                state.condition.notify_all()

            else:
                state.wait_collective(lambda: state.free_generation != generation)

            # ONLY AFTER ALL RANKS PASSED BARRIER:
            state.freed = True
            state.condition.notify_all()

    def _check_valid(self):
        if self._state is None:
            raise RuntimeError("Communicator has been freed")

        if getattr(self._state, "freed", False):
            raise RuntimeError("Communicator has been freed")


class FakeCartComm(FakeComm):
    def __init__(self, state: FakeComm.State, rank: int, dims: Sequence[int], periods: Optional[Sequence[bool]] = None):
        super().__init__(state, rank)

        self._dims = tuple(dims)
        self._periods = tuple(periods or [False] * len(dims))

        size = 1
        for d in self._dims:
            size *= d

        if size != state.size:
            raise ValueError(f"Cartesian dimensions {self._dims} do not match communicator size {state.size}")

    def clone(self, rank: int) -> "FakeCartComm":
        return FakeCartComm(state=self._state, rank=rank, dims=self._dims, periods=self._periods)

    @property
    def dims(self) -> tuple[int, ...]:
        return self._dims

    @property
    def periods(self) -> tuple[bool, ...]:
        return self._periods

    def Get_coords(self, rank: int) -> list[int]:
        """
        Compatible with mpi4py MPI.Cartcomm.Get_coords.

        Converts a linear rank into Cartesian coordinates
        using row-major ordering.
        """
        if not (0 <= rank < self._state.size):
            raise ValueError(f"Invalid rank: {rank}")

        coords = [0] * len(self._dims)
        r = rank
        for i in range(len(self._dims) - 1, -1, -1):
            dim = self._dims[i]
            coords[i] = r % dim
            r //= dim
        return coords
