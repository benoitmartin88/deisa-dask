#!/usr/bin/env bash
#
# Local launcher for the Grafana export example: a Dask scheduler, one worker,
# the analysis process (which owns the metric exporter) and the 4-rank MPI
# simulation, in that order.
#
#   ./launch.sh                          # Prometheus backend, /metrics on :9100
#   DEISA_EXAMPLE_EXPORT=influx ./launch.sh
#   DEISA_EXAMPLE_EXPORT=none ./launch.sh
#
# For the dashboards, start the stack first (Prometheus + Grafana, both
# provisioned, host networking): `docker compose up -d` or `podman-compose up -d`,
# then open http://localhost:3000.
#
# This mirrors example/getting-started/launch.sh; see README.md for the
# environment-specific variants (user cluster, restricted supercomputer).

set -u

export DEISA_DASK_SCHEDULER_ADDRESS="tcp://localhost:8786"
export DEISA_EXAMPLE_EXPORT="${DEISA_EXAMPLE_EXPORT:-prometheus}"
export DEISA_EXAMPLE_EXPORT_PORT="${DEISA_EXAMPLE_EXPORT_PORT:-9100}"
export DEISA_EXAMPLE_INFLUX_PATH="${DEISA_EXAMPLE_INFLUX_PATH:-deisa-metrics.inp}"
export DEISA_EXAMPLE_TIMESTEPS="${DEISA_EXAMPLE_TIMESTEPS:-12}"

mpirun -np 1 dask scheduler --scheduler-file scheduler.json --protocol tcp --host localhost --port '8786' &
scheduler_pid=$!

sleep 5

# The worker's dashboard port (default 8788) is also its /metrics port, which is
# what prometheus.yml scrapes.
mpirun -np 1 dask worker --scheduler-file scheduler.json --nthreads 2 &
worker_pid=$!

sleep 2

mpirun -np 1 python3 analysis.py &
analysis_pid=$!

mpirun -np 4 python3 simulation.py &
simulation_pid=$!

# The simulation drives the run: wait for it explicitly, then retire the worker and let the analysis finish.
wait "$simulation_pid"

echo "kill worker PID: $worker_pid"
kill "$worker_pid"
echo "waiting for worker and analysis PIDs to finish"
wait "$worker_pid" "$analysis_pid"
echo "kill scheduler PID: $scheduler_pid"
kill "$scheduler_pid"

echo "launcher is done."
if [ "$DEISA_EXAMPLE_EXPORT" = "influx" ]; then
    echo "Influx line protocol written to: $DEISA_EXAMPLE_INFLUX_PATH (ingest with ./ingest-influx.sh)"
fi
