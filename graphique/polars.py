"""Polars helpers."""

from ibis.backends import polars


class Backend(polars.Backend):
    """Polars backend whose Arrow materialization uses the default Polars engine."""

    def _to_pyarrow_table(self, expr, params=None, limit=None, engine="auto", **kwargs):
        return super()._to_pyarrow_table(expr, params=params, limit=limit, engine=engine, **kwargs)


def connect(tables=None) -> Backend:  # ibis-project/ibis#12278
    """Connect a Polars backend that collects `to_pyarrow` results with `engine="auto"`."""
    con = Backend()
    con.do_connect(tables)
    return con
