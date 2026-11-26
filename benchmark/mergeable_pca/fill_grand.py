"""Fill rungs for Figure 5(a): grand-scale volumes the committed sweeps do not cover.

Extends ``grand_scale_transfer.py`` (full order, 1/2/4 GiB) and
``grand_scale_extended.py`` (cap R=32, 8/16/32 GiB) with the five rungs the figure needs but
neither committed sweep measured: full-order 16/32 GiB, and cap R=32 at 1/2/4 GiB. Each rung is
measured the same way as ``grand_scale_transfer.py``: 16 MiB blocks at d=512 built sequentially in
the parent process, one ``merge_tree`` pass, wire bytes from the serialized payloads.

Every rung writes its own ``results/fill_rung_{label}.json`` as soon as it completes, so a crash
loses at most one rung; re-running skips rungs whose artifact already exists.

Run: /opt/data/deisa-dask/.venv/bin/python benchmark/mergeable_pca/fill_grand.py
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measurement_common import serialized_nbytes  # noqa: E402

from deisa.dask.mergeable_pca import local_pca, merge_tree  # noqa: E402

RESULTS = Path(__file__).with_name("results")

#: (label, blocks, d, rows-per-block, rank-cap); 16 MiB blocks each, seeds follow grand_scale.
RUNGS = (
    ("1", 64, 512, 4096, 32),
    ("2", 128, 512, 4096, 32),
    ("4", 256, 512, 4096, 32),
    ("16full", 1024, 512, 4096, None),
    ("32full", 2048, 512, 4096, None),
)


def measure_rung(blocks: int, d: int, rows_per_block: int, rank: int | None) -> dict:
    """Build ``blocks`` summaries sequentially at the given rank, merge once, and account bytes."""
    summaries: list = []
    wire: list[tuple[int, int]] = []
    t0 = time.perf_counter()
    for i in range(blocks):
        block = np.random.default_rng(1000 + i).standard_normal((rows_per_block, d))
        summary = local_pca(block, rank=rank)
        wire.append((serialized_nbytes(block), serialized_nbytes(summary)))
        del block
        summaries.append(summary)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    root = merge_tree(summaries)
    t_merge = time.perf_counter() - t0
    legacy_total = sum(b for b, _ in wire)
    summary_total = sum(s for _, s in wire)
    return {
        "label_blocks_d_rank": (blocks, d, rows_per_block, rank),
        "total_data_GiB": legacy_total / 2**30,
        "blocks": blocks,
        "d": d,
        "rows_per_block": rows_per_block,
        "rank_cap": rank,
        "per_block_bytes": rows_per_block * d * 8,
        "total_summary_bytes": summary_total,
        "summary_compression_ratio": legacy_total / summary_total,
        "leaf_build_seconds": t_build,
        "merge_tree_seconds": t_merge,
        "root_rank": int(root.rank),
        "peak_rss_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for label, blocks, d, rows, rank in RUNGS:
        artifact = RESULTS / f"fill_rung_{label}.json"
        if artifact.exists():
            print(f"=== rung {label}: artifact exists, skipping", flush=True)
            continue
        print(f"=== rung {label}: {blocks} blocks x 16 MiB, d={d}, cap={rank} ===", flush=True)
        row = measure_rung(blocks, d, rows, rank)
        payload = {
            "script": "fill_grand",
            "results": [row],
            "note": (
                f"fill rung {label}: {blocks} blocks x 16 MiB at d={d}, rank_cap={rank}; "
                "same measurement as grand_scale_transfer.py (sequential builds, one merge)"
            ),
        }
        artifact.write_text(json.dumps(payload, indent=2))
        print(f"    artifact written: {artifact}", flush=True)
        print(
            f"    ratio={row['summary_compression_ratio']:.2f} "
            f"build={row['leaf_build_seconds']:.1f}s merge={row['merge_tree_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
