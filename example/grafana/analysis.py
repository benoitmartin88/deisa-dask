"""Analysis side of the Grafana export example.

Two ordinary Deisa callbacks reduce the incoming fields and publish their
results through :meth:`Deisa.export`:

- ``temperature_callback`` is registered on a sliding window of
  ``WINDOW`` timesteps (``Window("temperature", WINDOW)``), so each invocation
  receives the last ``WINDOW`` delivered frames, oldest first. It exports a
  per-frame ``temperature_sum`` sample for the newest frame, and a
  ``temperature_window_mean`` sample for the mean over *every* frame in the
  received window, explicitly attributed to the window's newest timestep. A
  value spanning t-2..t must not be reported under a timestep Deisa guessed:
  the caller states it (here t, the newest one).
- ``pressure_callback`` exports ``pressure_sum`` and ``pressure_max`` for the
  latest timestep.

The two callbacks also show the two Deisa delivery paths: ``pressure_callback``
keeps the default ``precompute=True``, so its reductions run on the bridges and
only partials travel to Dask; ``temperature_callback`` reads *every* frame of
its window, which the precompute analyzer cannot model (it models a window read
as ``window[-1]`` and refuses a loop over the window at registration time), so
it is registered with ``precompute=False`` and takes the full-chunk path.

Everything else on the dashboard (timesteps, lag, callback duration and
exceptions, chunks received) is recorded by Deisa itself. Dask scheduler/worker
metrics are scraped straight from Dask's own ``/metrics`` endpoints, not
re-exposed here.

Export is transparent to the callbacks: with ``--export none`` the same analysis
runs unmodified, ``deisa.export`` is inert and nothing listens for samples.

The analysis also owns the end of the run. ``temperature_callback`` watches the
window mean and, once it has stopped moving, sends ``stop`` back to the
simulation with ``deisa.set``; the simulation's bounded loop stays as a safety
net for a run that never stabilizes.

Usage::

    # self-contained: start a LocalCluster in this process, then run the
    # simulation against the address printed below (see README.md)
    python analysis.py --export prometheus --export-port 9100

    # attach to a scheduler started by launch.sh instead
    DEISA_DASK_SCHEDULER_ADDRESS=tcp://localhost:8786 python analysis.py
"""

import argparse
import os
import sys

from deisa.core import Window

from deisa.dask import Deisa
from deisa.dask.export import Influx, Prometheus

DEFAULT_PROMETHEUS_PORT = 9100
DEFAULT_INFLUX_PATH = "deisa-metrics.inp"
# Sliding-window size of the temperature callback: one callback invocation then sees the last three frames.
WINDOW = 3
# End-of-run detector: the window mean counts as stable once it moves by less than this fraction of its previous
# value on STOP_PATIENCE consecutive *full-window* invocations. Calibrated offline against the exact window-mean
# series of the cooling-hotspot simulation at the default 60-timestep envelope (analytically replayable, the shape
# is deterministic): the mean rises to a peak at t=45 and falls after it, and the per-step relative change
# bottoms out during the rise at 0.31% (t=40; the local shoulder at t=29-30 sits at 0.34%). The first values below
# 2e-3 are 0.165% (t=43) and 0.095% (t=44), so the detector cannot fire during the rise and fires on the peak
# turnaround, one step before the window mean peaks. A longer envelope needs a smaller delta: at 100 timesteps the
# mid-run shoulder sits at ~0.20% (t=47-49) and the approach to the peak falls to 0.053% at t=73 (peak t=74), so
# the 2e-3 default fires early at t=66 while ~1e-3 fires at t=73.
STOP_DELTA = 2e-3
STOP_PATIENCE = 2


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the example's command line.

    - ``:param argv:`` Argument list to parse; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--export",
        choices=("prometheus", "influx", "none"),
        default=os.getenv("DEISA_EXAMPLE_EXPORT", "prometheus"),
        help="metric backend (default: $DEISA_EXAMPLE_EXPORT or 'prometheus')",
    )
    parser.add_argument(
        "--export-port",
        type=int,
        default=int(os.getenv("DEISA_EXAMPLE_EXPORT_PORT", DEFAULT_PROMETHEUS_PORT)),
        help=f"Prometheus bind port of this analysis process (default: {DEFAULT_PROMETHEUS_PORT})",
    )
    parser.add_argument(
        "--export-path",
        default=os.getenv("DEISA_EXAMPLE_INFLUX_PATH", DEFAULT_INFLUX_PATH),
        help=f"Influx line-protocol file (default: {DEFAULT_INFLUX_PATH})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="number of Dask workers when this process starts its own LocalCluster (default: 2)",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8787,
        help="Dask dashboard port of the LocalCluster this process starts (default: 8787)",
    )
    parser.add_argument(
        "--no-local-cluster",
        action="store_true",
        help="never start a LocalCluster: require DEISA_DASK_SCHEDULER_ADDRESS to point at a running scheduler",
    )
    parser.add_argument(
        "--stop-delta",
        type=float,
        default=STOP_DELTA,
        help=(
            "relative change of the temperature window mean below which the mean counts as stable "
            f"(default: {STOP_DELTA})"
        ),
    )
    parser.add_argument(
        "--stop-patience",
        type=int,
        default=STOP_PATIENCE,
        help=(
            "consecutive stable full-window steps before ``stop`` is sent to the simulation "
            f"(default: {STOP_PATIENCE}; large values disable the early exit)"
        ),
    )
    return parser.parse_args(argv)


def start_local_cluster(args: argparse.Namespace):
    """Start a LocalCluster in this process and point Deisa at it.

    The address is exported through ``DEISA_DASK_SCHEDULER_ADDRESS`` *before*
    ``Deisa()`` is built, so the bridge of a simulation started afterwards picks
    up the same scheduler. Nothing here is specific to metric export; it only
    makes the example runnable without a separate scheduler process.

    - ``:param args:`` Parsed command line (``workers``, ``dashboard_port``).
    - ``:return:`` The started ``LocalCluster`` (keep it alive for the run).
    """
    from distributed import LocalCluster

    cluster = LocalCluster(
        n_workers=args.workers,
        threads_per_worker=2,
        processes=True,
        host="127.0.0.1",
        scheduler_port=0,
        dashboard_address=f":{args.dashboard_port}",
    )
    os.environ["DEISA_DASK_SCHEDULER_ADDRESS"] = cluster.scheduler_address
    print(f"[analysis] started a LocalCluster: {cluster}", flush=True)
    print(f"[analysis] Dask dashboard: http://127.0.0.1:{args.dashboard_port}", flush=True)
    print(
        "[analysis] start the simulation with: "
        f"DEISA_DASK_SCHEDULER_ADDRESS={cluster.scheduler_address} mpirun -np 4 python simulation.py",
        flush=True,
    )
    return cluster


def build_deisa(args: argparse.Namespace) -> Deisa:
    """Build the ``Deisa`` client with the metric backend selected on the command line.

    The backend is configured on its own constructor: ``Deisa`` only takes the built exporter.

    - ``:param args:`` Parsed command line (``export``, ``export_port``, ``export_path``).
    """
    if args.export == "prometheus":
        return Deisa(export=Prometheus(host="0.0.0.0", port=args.export_port))
    if args.export == "influx":
        # ``flush_every=1`` keeps the example's ILP file readable while it runs (tail -f). It is a latency knob:
        # every received event then writes and flushes the buffer, so a production run should use the default (16)
        # or more.
        return Deisa(export=Influx(path=args.export_path, flush_every=1))
    return Deisa()


def register_callbacks(deisa: Deisa, args: argparse.Namespace) -> None:
    """Register the two example callbacks and stream their results.

    - ``:param deisa:`` The analysis client the callbacks are registered on.
    - ``:param args:`` Parsed command line (``stop_delta``, ``stop_patience`` for the end-of-run detector).
    """

    # End-of-run detector state, local to this analysis process: the previous *full-window* mean, how many
    # consecutive full-window steps moved it by less than ``args.stop_delta``, and whether stop has been sent once.
    previous_window_mean = None
    stable_steps = 0
    stop_sent = False

    # ``Window("temperature", WINDOW)``: each invocation receives the last WINDOW frames of ``temperature``, oldest
    # first (one frame for the first two timesteps, then a full window). ``precompute=False``: the callback reduces
    # every frame of the window, which the precompute analyzer does not model -- it models a window read as
    # ``window[-1]`` and refuses a loop over the window at registration time -- so it takes the full-chunk path.
    @deisa.register(Window("temperature", WINDOW), precompute=False)
    def temperature_callback(temperatures):
        nonlocal previous_window_mean, stable_steps, stop_sent

        # One sum per frame in the window, oldest first. Only the newest frame is new: the older ones were already
        # exported by an earlier invocation, so they are reduced here for the window mean and not re-exported.
        frame_sums = [float(frame.sum().compute()) for frame in temperatures]
        latest = temperatures[-1]

        # Per-frame sample, stamped with the frame it was computed from.
        deisa.export("temperature_sum", frame_sums[-1], timestep=latest.timestep)

        # True window aggregate: the mean of the field over the whole received window. Frames all have the same
        # number of cells, so averaging the per-frame sums gives the window mean of the field. A value spanning
        # several timesteps is stamped with the timestep the caller says it belongs to (here the newest one).
        window_mean = sum(frame_sums) / len(frame_sums) / latest.size
        deisa.export("temperature_window_mean", window_mean, timestep=latest.timestep)
        print(
            f"[analysis] temperature t={latest.timestep} sum={frame_sums[-1]:.3f} "
            f"window_mean({len(frame_sums)} frames)={window_mean:.4f}",
            flush=True,
        )

        # End-of-run decision: the analysis decides when the workflow is done, not the simulation's loop counter.
        # Only full windows are comparable -- the mean of two frames is a different quantity from the mean of three --
        # so the ramp-up invocations only seed ``previous_window_mean``.
        if len(frame_sums) == WINDOW:
            if previous_window_mean is not None:
                relative_change = abs(window_mean - previous_window_mean) / abs(previous_window_mean)
                if relative_change < args.stop_delta:
                    stable_steps += 1
                else:
                    stable_steps = 0
                if stable_steps >= args.stop_patience and not stop_sent:
                    stop_sent = True
                    # Feedback, not a signal: the simulation polls ``stop`` after every send, breaks out of its
                    # bounded loop and closes the bridges, which is what unblocks ``execute_callbacks()`` below. The
                    # analysis stays in that call on purpose: draining the remaining callbacks is its job.
                    deisa.set("stop", True, timestep=latest.timestep)
                    print(
                        f"[analysis] window mean stabilized \u2014 sending stop at t={latest.timestep} "
                        f"(relative change {relative_change:.3%} < {args.stop_delta:.3%} "
                        f"for {stable_steps} full-window steps)",
                        flush=True,
                    )
            previous_window_mean = window_mean

    # Default window size (1) and the default ``precompute=True``: the reductions run on the bridges, so only their
    # partials reach Dask.
    @deisa.register("pressure")
    def pressure_callback(pressures):
        latest = pressures[-1]
        total = float(latest.sum().compute())
        maximum = float(latest.max().compute())
        deisa.export("pressure_sum", total, timestep=latest.timestep)
        deisa.export("pressure_max", maximum, timestep=latest.timestep)
        print(f"[analysis] pressure t={latest.timestep} sum={total:.3f} max={maximum:.3f}", flush=True)


def main(argv=None) -> int:
    """Run the analysis until the simulation closes.

    - ``:param argv:`` Argument list to parse; defaults to ``sys.argv[1:]``.
    """
    args = parse_args(argv)

    cluster = None
    deisa = None
    if not os.getenv("DEISA_DASK_SCHEDULER_ADDRESS") and not args.no_local_cluster:
        cluster = start_local_cluster(args)
    elif not os.getenv("DEISA_DASK_SCHEDULER_ADDRESS"):
        print(
            "[analysis] DEISA_DASK_SCHEDULER_ADDRESS is not set and --no-local-cluster was given",
            file=sys.stderr,
            flush=True,
        )
        return 2

    try:
        # May raise: a misconfigured exporter fails fast here, by design.
        deisa = build_deisa(args)
        print(f"[analysis] metric export: {args.export}", flush=True)
        if args.export == "prometheus":
            print(f"[analysis] scrape http://127.0.0.1:{args.export_port}/metrics", flush=True)
        register_callbacks(deisa, args)
        deisa.execute_callbacks()
    finally:
        # Close the client *before* the cluster it talks to: Deisa has no public
        # close(), so its client is only released in __del__, i.e. after this
        # point, and closing a client whose scheduler is already gone stalls.
        if deisa is not None:
            deisa.client.close()
        if cluster is not None:
            cluster.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
