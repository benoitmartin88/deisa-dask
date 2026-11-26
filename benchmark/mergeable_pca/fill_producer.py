"""Producer-side fill rungs for Figure 5(b): volumes the committed producer sweep does not cover.

Extends ``producer_overhead.py`` (velocity-space 0.5/2/4 GiB full and capped, spatial 0.5 and 8 GiB)
with the ten rungs the figure needs but the committed sweep does not measure: velocity-space at 1 and
8 GiB (full and capped), spatial-box at 2 and 6 GiB (full), and the spatial-box cap-R=32 arm at all
four volumes. Each rung reuses ``producer_overhead.measure_chunk`` unchanged, so the timing policy
(warmup + timed repeats, median/min/max spread) is identical to the committed artifact.

Every rung writes its own ``results/fill_producer_{label}.json`` as soon as it completes, so a crash
loses at most one rung; re-running skips rungs whose artifact already exists.

Run: /opt/data/deisa-dask/.venv/bin/python benchmark/mergeable_pca/fill_producer.py [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from producer_overhead import measure_chunk  # noqa: E402

RESULTS = Path(__file__).with_name("results")

#: (file label, row label, shape, feature axes, rank cap) per rung.
#: layoutA rows are velocity-space (features = velocity axes, d=512); layoutB rows are
#: spatial-box (features = spatial axes, d grows). Volumes fill the figure's ladder.
RUNGS = (
    ("1GiB", "layoutA_1GiB", (1024, 2, 128, 32, 16), (3, 4), None),  # n=262144, d=512
    ("1GiB_cap32", "layoutA_1GiB_cap32", (1024, 2, 128, 32, 16), (3, 4), 32),
    ("8GiB", "layoutA_8GiB", (2048, 8, 128, 32, 16), (3, 4), None),  # n=2097152, d=512
    ("8GiB_cap32", "layoutA_8GiB_cap32", (2048, 8, 128, 32, 16), (3, 4), 32),
    ("2GiB_spx", "layoutB_2GiB", (64, 64, 32, 32, 64), (0, 1, 2), None),  # d=131072, n=2048
    ("6GiB_spx", "layoutB_6GiB", (96, 128, 32, 32, 63), (0, 1, 2), None),  # d=393216, n=2016
    ("512MiB_cap32", "layoutB_512MiB_cap32", (32, 64, 32, 64, 16), (0, 1, 2), 32),  # d=65536
    ("2GiB_cap32", "layoutB_2GiB_cap32", (64, 64, 32, 32, 64), (0, 1, 2), 32),
    ("4GiB_cap32", "layoutB_4GiB_cap32", (96, 128, 32, 42, 32), (0, 1, 2), 32),  # d=393216, n=1344
    # file label differs from the velocity-space cap rung of the same volume (resume check is by file)
    ("8GiB_spx_cap32", "layoutB_8GiB_cap32", (128, 64, 64, 32, 64), (0, 1, 2), 32),  # d=524288, n=2048
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for label, row_label, shape, feature_axes, rank in RUNGS:
        artifact = RESULTS / f"fill_producer_{label}.json"
        if artifact.exists():
            print(f"=== rung {label}: artifact exists, skipping", flush=True)
            continue
        print(f"=== rung {label}: {row_label} shape {shape} axes {feature_axes} rank {rank} ===", flush=True)
        row = measure_chunk(row_label, shape, feature_axes, rank, repeats=args.repeats)
        payload = {
            "script": "fill_producer",
            "results": [row],
            "note": (
                f"producer fill rung {row_label}: same measurement as producer_overhead.py, "
                f"timed repeats {args.repeats}"
            ),
        }
        artifact.write_text(json.dumps(payload, indent=2))
        print(f"    artifact written: {artifact}", flush=True)
        print(
            f"    chunk {row['chunk_GiB']:.2f} GiB | pca {row['local_pca_seconds']['seconds_median']:.1f}s", flush=True
        )


if __name__ == "__main__":
    main()
