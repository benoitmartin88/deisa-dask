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
"""Metric export backends for the Deisa client.

Metrics recorded in the Deisa client process (user callbacks via ``Deisa.export``, plus the built-in
simulation-flow metrics) are written to a :class:`~deisa.dask.export.store.SampleStore` and drained by exactly
one :class:`~deisa.dask.export.base.Exporter`:

- :class:`~deisa.dask.export.prometheus.PrometheusExporter` — pull: a ``/metrics`` endpoint in the client
  process, scraped by Prometheus (needs the optional ``prometheus_client`` dependency).
- :class:`~deisa.dask.export.influx.InfluxExporter` — push to a file: InfluxDB line-protocol lines appended to
  a path, ingested after the run (zero dependencies; the restricted-supercomputer answer).

``Deisa(export=...)`` accepts ``None`` (default, fully inert), the string sugar ``"prometheus"``/``"influx"``,
or an exporter instance; :func:`make_exporter` maps the sugar to a default backend.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from deisa.dask.export.base import Exporter
from deisa.dask.export.influx import DEFAULT_INFLUX_FLUSH_EVERY, DEFAULT_INFLUX_PATH, InfluxExporter
from deisa.dask.export.prometheus import DEFAULT_PROMETHEUS_HOST, DEFAULT_PROMETHEUS_PORT, PrometheusExporter
from deisa.dask.export.store import Sample, SampleStore

__all__ = [
    "Exporter",
    "InfluxExporter",
    "PrometheusExporter",
    "Sample",
    "SampleStore",
    "make_exporter",
]


def _build_prometheus(
    *, host: Optional[str], port: Optional[int], path: Optional[str], flush_every: Optional[int]
) -> Exporter:
    """Build the default :class:`PrometheusExporter` for ``Deisa(export="prometheus")``."""
    if path is not None or flush_every is not None:
        raise ValueError(
            "export_path/export_flush_every do not apply to export='prometheus' "
            "(they configure the Influx file backend). Use export_host/export_port, or pass a "
            "PrometheusExporter instance for full control."
        )
    return PrometheusExporter(
        host=DEFAULT_PROMETHEUS_HOST if host is None else host,
        port=DEFAULT_PROMETHEUS_PORT if port is None else port,
    )


def _build_influx(
    *, host: Optional[str], port: Optional[int], path: Optional[str], flush_every: Optional[int]
) -> Exporter:
    """Build the default :class:`InfluxExporter` for ``Deisa(export="influx")``."""
    if host is not None or port is not None:
        raise ValueError(
            "export_host/export_port do not apply to export='influx' (the file backend serves no port). "
            "Use export_path/export_flush_every, or pass an InfluxExporter instance for full control."
        )
    return InfluxExporter(
        path=DEFAULT_INFLUX_PATH if path is None else path,
        flush_every=DEFAULT_INFLUX_FLUSH_EVERY if flush_every is None else flush_every,
    )


# String sugar -> default-backend builder. Add a backend by adding one entry here.
_EXPORT_SUGAR: Dict[str, Callable[..., Exporter]] = {
    "influx": _build_influx,
    "prometheus": _build_prometheus,
}

_EXPORTER_METHODS = ("start", "stop", "export")


def make_exporter(
    export: Any,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    path: Optional[str] = None,
    flush_every: Optional[int] = None,
) -> Exporter:
    """Resolve the ``Deisa(export=...)`` value into an :class:`Exporter`.

    - ``:param export:`` ``"prometheus"``/``"influx"`` (sugar for a default backend) or an
      :class:`Exporter` (duck-typed: anything exposing ``start()``/``stop()``/``export()``, for full control).
    - ``:param host:`` Exporter host for the sugar form (Prometheus only).
    - ``:param port:`` Exporter port for the sugar form (Prometheus only).
    - ``:param path:`` Output path for the sugar form (Influx only).
    - ``:param flush_every:`` Batch size for the sugar form (Influx only).
    - ``:return:`` The exporter instance to start.
    - ``:raises ValueError:`` Unknown sugar name, or a sugar kwarg that does not apply to that backend.
    - ``:raises TypeError:`` ``export`` is neither a known string nor an exporter-like object.
    """
    if isinstance(export, str):
        builder = _EXPORT_SUGAR.get(export)
        if builder is None:
            known = ", ".join(repr(name) for name in sorted(_EXPORT_SUGAR))
            raise ValueError(
                f"unknown export backend {export!r}: expected one of {known}, or an Exporter instance "
                f"(e.g. PrometheusExporter(...) / InfluxExporter(...)), or None to disable export"
            )
        return builder(host=host, port=port, path=path, flush_every=flush_every)

    missing = [name for name in _EXPORTER_METHODS if not callable(getattr(export, name, None))]
    if missing:
        raise TypeError(
            f"export= must be None, 'prometheus', 'influx' or an Exporter instance, got {type(export).__name__} "
            f"(missing callable(s): {', '.join(missing)})"
        )
    if host is not None or port is not None or path is not None or flush_every is not None:
        raise ValueError(
            "export_host/export_port/export_path/export_flush_every only apply to the string sugar form "
            "(export='prometheus' / export='influx'); configure the Exporter instance directly instead."
        )
    return export
