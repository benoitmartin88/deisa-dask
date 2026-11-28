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
"""Thread-safe sample store shared by every export backend."""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    """One recorded metric sample.

    - ``:param key:`` Metric name, e.g. ``"temperature_sum"``. Keys are validated by ``Deisa.export`` to
      ``[a-zA-Z_][a-zA-Z0-9_]*`` so they are legal as a Prometheus metric name and as an Influx measurement.
    - ``:param value:`` Numeric value. Always a ``float``: the recorder coerces int/float/bool/numpy scalars.
    - ``:param timestep:`` Simulation timestep the value belongs to (explicit, never inferred).
    - ``:param timestamp:`` Wall-clock time (``time.time()``) at which the value was recorded.
    - ``:param tags:`` Label set attached by the recorder (``callback`` and/or ``array``); never user data.
    """

    key: str
    value: float
    timestep: int
    timestamp: float
    tags: Mapping[str, str] = field(default_factory=dict)


class SampleStore:
    """Thread-safe store of metric samples, keyed by ``(key, timestep)``.

    This is the single write target of the export path: ``Deisa.export`` and the built-in metrics only write
    here, exporters drain it (see :class:`~deisa.dask.export.base.Exporter`). The store keeps the latest value
    per ``(key, timestep)`` pair (a duplicate is last-write-wins, logged at debug level) plus a wall-clock
    timestamp per record, and a change-ordered view of the records written since the last drain, which is what
    push-style backends (Influx) append.

    - ``:param duplicate_count:`` Number of duplicate writes seen so far (a metric, exposed for tests and
      diagnostics; not exported itself).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: Dict[Tuple[str, int], Sample] = {}
        # Change-ordered pending records: a re-write of an existing (key, timestep) moves to the end.
        self._pending: "collections.OrderedDict[Tuple[str, int], Sample]" = collections.OrderedDict()
        self.duplicate_count = 0

    def write(
        self,
        key: str,
        value: float,
        *,
        timestep: int,
        tags: Optional[Mapping[str, str]] = None,
        timestamp: Optional[float] = None,
    ) -> Sample:
        """Record one sample, replacing any previous sample for the same ``(key, timestep)``.

        - ``:param key:`` Metric name.
        - ``:param value:`` Numeric value; stored as ``float``.
        - ``:param timestep:`` Simulation timestep the value belongs to (keyword-only).
        - ``:param tags:`` Optional label set (``callback``, ``array``).
        - ``:param timestamp:`` Wall-clock time to stamp; defaults to ``time.time()`` (injectable for tests).
        - ``:return:`` The stored :class:`Sample`.
        """
        sample = Sample(
            key=key,
            value=float(value),
            timestep=int(timestep),
            timestamp=time.time() if timestamp is None else float(timestamp),
            tags=dict(tags or {}),
        )
        slot = (sample.key, sample.timestep)
        with self._lock:
            if slot in self._samples:
                self.duplicate_count += 1
                logger.debug(
                    f"SampleStore.write: duplicate sample key={sample.key!r} timestep={sample.timestep} "
                    f"— last write wins (previous value={self._samples[slot].value!r})"
                )
                # Re-insert so the pending view stays change-ordered.
                self._pending.pop(slot, None)
            self._samples[slot] = sample
            self._pending[slot] = sample
        return sample

    def drain(self, limit: Optional[int] = None) -> List[Sample]:
        """Remove and return the samples written since the previous drain, oldest change first.

        - ``:param limit:`` Maximum number of records to remove; ``None`` drains everything pending.
        """
        drained: List[Sample] = []
        with self._lock:
            while self._pending and (limit is None or len(drained) < limit):
                _, sample = self._pending.popitem(last=False)
                drained.append(sample)
        return drained

    def snapshot(self) -> List[Sample]:
        """Return a copy of the current samples, ordered by ``(key, timestep)``.

        Used by pull-style backends (Prometheus), which re-render the latest value of everything at scrape time
        and must not consume the samples.
        """
        with self._lock:
            return [self._samples[slot] for slot in sorted(self._samples)]

    def get(self, key: str, timestep: int) -> Optional[Sample]:
        """Return the stored sample for ``(key, timestep)``, or ``None``.

        - ``:param key:`` Metric name.
        - ``:param timestep:`` Simulation timestep.
        """
        with self._lock:
            return self._samples.get((key, timestep))

    def pending(self) -> int:
        """Number of samples written since the last drain."""
        with self._lock:
            return len(self._pending)

    def clear(self) -> None:
        """Drop every stored and pending sample (the duplicate counter is kept)."""
        with self._lock:
            self._samples.clear()
            self._pending.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    def __repr__(self) -> str:
        return f"SampleStore(samples={len(self)}, pending={self.pending()}, duplicates={self.duplicate_count})"
