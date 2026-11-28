"""Simulation side of the Grafana export example.

A 4-rank MPI simulation on a 2x2 Cartesian grid. Each rank owns one quarter of a
64x64 global grid and sends two fields per timestep:

- ``temperature``: a diffusing Gaussian (its global sum grows with time),
- ``pressure``: a travelling wave.

The fields exist only to give the analysis something to reduce and export; the
interesting half of this example is ``analysis.py``, which streams reduction
results into Prometheus or an Influx line-protocol file. Run it through
``launch.sh`` (or read ``README.md`` here) rather than directly: it needs a
running Dask scheduler whose address is in ``DEISA_DASK_SCHEDULER_ADDRESS``.
"""

import os
import time

import numpy as np
from mpi4py import MPI

from deisa.dask import Bridge

nb_timesteps = int(os.getenv("DEISA_EXAMPLE_TIMESTEPS", "20"))  # max number of iterations
global_grid_size = (64, 64)
mpi_parallelism = (2, 2)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

assert size == 4, "This example requires 4 ranks"

print(f"[{rank}] Hello from simulation. comm size={size}", flush=True)

dims = MPI.Compute_dims(size, len(global_grid_size))
cart_comm = comm.Create_cart(dims)
rank_coords = cart_comm.Get_coords(rank)

nx_local = global_grid_size[0] // mpi_parallelism[0]
ny_local = global_grid_size[1] // mpi_parallelism[1]

# indices for this rank
x_start = rank_coords[0] * nx_local
x_end = (rank_coords[0] + 1) * nx_local
y_start = rank_coords[1] * ny_local
y_end = (rank_coords[1] + 1) * ny_local

x_full = np.linspace(-1, 1, global_grid_size[0])
y_full = np.linspace(-1, 1, global_grid_size[1])

x_local = x_full[x_start:x_end]
y_local = y_full[y_start:y_end]

X, Y = np.meshgrid(x_local, y_local, indexing="ij")

# One metadata entry per array: the bridge only accepts arrays declared here.
arrays_metadata = {
    name: {
        "global_shape": global_grid_size,
        "chunk_shape": tuple(g // p for g, p in zip(global_grid_size, mpi_parallelism)),
        "chunk_position": rank_coords,
    }
    for name in ("temperature", "pressure")
}

bridge = Bridge(comm=comm, arrays_metadata=arrays_metadata)

for ts in range(nb_timesteps):
    print(f"[{rank}] Sending timestep {ts}", flush=True)

    sigma = 0.15 + ts * 0.05
    temperature = np.exp(-(X**2 + Y**2) / (2 * sigma**2))

    phase = 0.25 * ts
    pressure = 1.0 + 0.1 * np.sin(2.0 * np.pi * (X - phase)) * np.cos(np.pi * Y)

    bridge.send("temperature", temperature, timestep=ts)
    bridge.send("pressure", pressure, timestep=ts)

    # Retrieve the stop signal. When `timestep` is not provided, `get` returns the full dequeue.
    stop = bridge.get("stop")  # `get` is non-blocking.
    print(f"[{rank}] Received stop={stop} at timestep {ts}", flush=True)
    if any(stop):
        break
    time.sleep(0.1)

bridge.close(timestep=nb_timesteps)
