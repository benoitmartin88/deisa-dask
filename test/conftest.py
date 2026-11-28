"""Test isolation and xdist scheduler hardening for deisa-dask.

Restores ``dask.config["scheduler"]`` after each test so a leaked default Client cannot
hand its scheduler config to later tests on the same xdist worker.

Also makes the ``--dist loadgroup``/``--dist loadscope`` scheduler recover from a lost
worker instead of deadlocking the whole run (see ``_patch_xdist_loadscope_scheduler``).
"""

import dask.config
import pytest


@pytest.fixture(autouse=True, scope="function")
def reset_dask_scheduler():
    """Restore ``dask.config['scheduler']`` to its pre-test value after each test.

    Guards against a leaked default ``Client`` holding ``dask.config["scheduler"]`` at
    ``"dask.distributed"``, which makes later tests on the same xdist worker resolve bare
    ``.compute()`` against a dead client. The restore is a plain ``dask.config.set``: a
    ``with dask.config.set(...)`` block would put the leaked value back on exit. The key is
    absent in some dask versions, so a missing value is restored by ``pop``.
    """
    _missing = object()
    previous = dask.config.get("scheduler", _missing)

    yield

    if previous is _missing:
        dask.config.pop("scheduler", None)
    elif dask.config.get("scheduler", _missing) != previous:
        dask.config.set({"scheduler": previous})


def _patch_xdist_loadscope_scheduler() -> None:
    """Stop the loadscope/loadgroup scheduler from deadlocking after a worker is lost.

    This is a *separate* hazard from the hung-worker stall fixed in ``test/utils.py``: that one freezes a live worker
    mid-test, this one only triggers when a worker process actually dies (OOM kill, segfault, a killed dask process
    taking its parent with it). Keep both: neither can stand in for the other.

    Mechanism (pytest-xdist 3.8.0 ``xdist/scheduler/loadscope.py``)::

        remove_node() -> workqueue.update(workload)     # the whole workload
        _assign_work_unit() -> node.send_runtest_some(nodeids_indexes)

    ``remove_node`` re-queues every work unit the departed worker held, *including the
    units it had already completed*. ``_assign_work_unit`` then pops such a fully
    completed unit, is left with an empty index list, and dispatches ``runtest_some([])``:
    the worker runs nothing, reports nothing, so ``mark_test_complete``/``_reschedule``
    never fire again. The controller keeps waiting for results (``DSession.loop_once`` ->
    ``Queue.get``) while every worker is idle and the remaining units are never
    dispatched -- an unbounded hang, with no crash or INTERNALERROR to point at.

    A worker can leave with pending work simply because it died. Reproduced with a
    400-test suite plus one ``os._exit`` in a worker: ``--dist loadgroup`` hangs forever,
    ``--dist load`` finishes.

    The fix is the upstream one (pytest-xdist #1328/#1363, landed after 3.8.0): re-queue
    only work units that still have pending items, and fail loudly instead of dispatching
    an empty unit. A lost worker then costs a re-run of its unstarted tests, not the run.

    Remove this patch once the required pytest-xdist ships the fix (it is unpinned, so any
    release newer than 3.8.0 makes this dead code).
    """
    if getattr(LoadScopeScheduling, "_deisa_lost_worker_fix", False):
        return

    def remove_node(self, node):
        """Remove a node; re-queue only work units that still have pending items."""
        workload = self.assigned_work.pop(node)
        if not self._pending_of(workload):
            return None

        crashitem = None
        for work_unit in workload.values():
            for nodeid, completed in work_unit.items():
                if not completed:
                    crashitem = nodeid
                    break
            else:
                continue
            break
        else:
            raise RuntimeError("Unable to identify crashitem on a workload with pending items")

        # Only uncompleted work units are made available again: re-queueing a completed
        # unit would hand a later worker an empty work unit (see the docstring above).
        for scope, work_unit in workload.items():
            if any(not completed for completed in work_unit.values()):
                self.workqueue[scope] = work_unit

        for other in self.assigned_work:
            self._reschedule(other)

        return crashitem

    def _assign_work_unit(self, node):
        """Assign a work unit, refusing to dispatch an empty one.

        An empty assignment is unrecoverable -- the worker has nothing to run and nothing
        to report -- so turn it into a visible error instead of an endless wait. Bodies
        follow pytest-xdist 3.8.0 ``LoadScopeScheduling._assign_work_unit``.
        """
        assert self.workqueue
        scope, work_unit = self.workqueue.popitem(last=False)
        self.assigned_work.setdefault(node, {})[scope] = work_unit

        worker_collection = self.registered_collections[node]
        nodeids_indexes = [worker_collection.index(nodeid) for nodeid, completed in work_unit.items() if not completed]
        if not nodeids_indexes:
            raise RuntimeError(f"Trying to assign the completed work unit {scope!r} to {node.gateway.id}")

        node.send_runtest_some(nodeids_indexes)

    LoadScopeScheduling.remove_node = remove_node
    LoadScopeScheduling._assign_work_unit = _assign_work_unit
    LoadScopeScheduling._deisa_lost_worker_fix = True


try:  # xdist is a test extra of this project; keep the conftest importable without it.
    from xdist.scheduler.loadscope import LoadScopeScheduling
except ImportError:  # pragma: no cover - exercised only when pytest-xdist is absent
    pass
else:
    _patch_xdist_loadscope_scheduler()
