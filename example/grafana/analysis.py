"""Analysis side of the Grafana export example.

Two ordinary Deisa callbacks reduce the incoming fields and publish their
results through :meth:`Deisa.export`:

- ``temperature_callback`` exports one ``temperature_sum`` sample per received
  timestep, then keeps the last three sums and exports a
  ``temperature_window_mean`` sample for that window, explicitly attributed to
  the window's newest timestep. A value spanning t-2..t must not be reported
  under a timestep Deisa guessed: the caller states it (here t, the newest one).
- ``pressure_callback`` exports ``pressure_mean`` and ``pressure_max`` for the
  latest timestep.

Everything else on the dashboard (timesteps, lag, callback duration and
exceptions, chunks received) is recorded by Deisa itself. Dask scheduler/worker
metrics are scraped straight from Dask's own ``/metrics`` endpoints, not
re-exposed here.

Export is transparent to the callbacks: with ``--export none`` the same analysis
runs unmodified, ``deisa.export`` is inert and nothing listens for samples.

Usage::

    # self-contained: start a LocalCluster in this process, then run the
    # simulation against the address printed below (see README.md)
    python analysis.py --export prometheus --export-port 9100

    # attach to a scheduler started by launch.sh instead
    DEISA_DASK_SCHEDULER_ADDRESS=tcp://localhost:8786 python analysis.py
"""

import argparse
import collections
import os
import sys

from deisa.dask import Deisa
from deisa.dask.export import Influx, Prometheus

DEFAULT_PROMETHEUS_PORT = 9100
DEFAULT_INFLUX_PATH = "deisa-metrics.inp"
WINDOW = 3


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


def register_callbacks(deisa: Deisa) -> None:
    """Register the two example callbacks and stream their results.

    - ``:param deisa:`` The analysis client the callbacks are registered on.
    """
    # The last ``WINDOW`` per-timestep sums; only the exported window mean reads it.
    recent_sums: collections.deque = collections.deque(maxlen=WINDOW)

    @deisa.register("temperature")
    def temperature_callback(temperatures):
        latest = temperatures[-1]
        value = float(latest.sum().compute())
        # One sample per received timestep, stamped with that timestep.
        deisa.export("temperature_sum", value, timestep=latest.timestep)

        recent_sums.append(value)
        window_mean = sum(recent_sums) / len(recent_sums)
        # A window aggregate spans several timesteps: the user states which one
        # it belongs to (here, the newest timestep of the window).
        deisa.export("temperature_window_mean", window_mean, timestep=latest.timestep)
        print(
            f"[analysis] temperature t={latest.timestep} sum={value:.3f} "
            f"window_mean(last {len(recent_sums)})={window_mean:.3f}",
            flush=True,
        )

    @deisa.register("pressure")
    def pressure_callback(pressures):
        latest = pressures[-1]
        mean = float(latest.mean().compute())
        maximum = float(latest.max().compute())
        deisa.export("pressure_mean", mean, timestep=latest.timestep)
        deisa.export("pressure_max", maximum, timestep=latest.timestep)
        print(f"[analysis] pressure t={latest.timestep} mean={mean:.3f} max={maximum:.3f}", flush=True)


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
        register_callbacks(deisa)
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
