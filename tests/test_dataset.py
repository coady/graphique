import asyncio
import json

import ibis
import pytest

from graphique import middleware
from graphique.interface import cached

from .conftest import load


def test_extensions():
    ext = middleware.MetricsExtension(execution_context=type("", (), {"context": {}}))
    for name in ("operation", "parse", "validate"):
        assert list(getattr(ext, "on_" + name)()) == [None]
    assert set(ext.get_results()["metrics"]) == {"duration", "execution"}


def test_schema(client):
    schema = client.execute("{ schema { type backend names types } }")["schema"]
    assert schema["type"] == "Table"
    assert schema["backend"] == "duckdb"
    assert len(schema["names"]) == 6
    assert set(schema["types"]) == {"float64", "int32", "string"}
    data = client.execute(" { slice { count optional { schema { type } } } }")
    assert data == {"slice": {"count": 41700, "optional": {"schema": {"type": "CachedTable"}}}}
    data = client.execute(" { slice { __typename optional { schema { type } } } }")
    assert data == {"slice": {"__typename": "Table", "optional": {"schema": {"type": "Table"}}}}


def test_cache(client, monkeypatch):
    data = client.execute("{ cache { schema { backend type } } }")
    assert data == {"cache": {"schema": {"backend": "duckdb", "type": "CachedTable"}}}
    data = client.execute("{ materialize { schema { backend type } } }")
    assert data == {"materialize": {"schema": {"backend": "duckdb", "type": "Table"}}}
    table = client.root_value.table[:1]
    monkeypatch.delattr(ibis.Table, "cache")
    with pytest.raises(AttributeError, match="cache"):
        cached(table, "backend")
    assert cached(table, "memory") is not table
    assert cached(table, "off") is table


def test_rank_over(client):
    data = client.execute('{ first(over: "state", by: "-zipcode") { count } }')
    assert data == {"first": {"count": 52}}
    data = client.execute('{ first(over: "state", by: "-zipcode", rank: 2) { count } }')
    assert data == {"first": {"count": 104}}
    data = client.execute('{ order(over: "state", by: "-zipcode", limit: 2) { count } }')
    assert data == {"order": {"count": 104}}


def test_first(client):
    data = client.execute('{ first(by: "state") { count } }')
    assert data == {"first": {"count": 273}}
    data = client.execute('{ first(by: "state", rank: 2) { count } }')
    assert data == {"first": {"count": 273}}
    data = client.execute('{ first(by: "state", rank: 2, dense: true) { count } }')
    assert data == {"first": {"count": 1111}}
    data = client.execute('{ first(by: ["state", "-county"]) { count } }')
    assert data == {"first": {"count": 30}}
    data = client.execute('{ first(by: ["state", "-county"], rank: 2) { count } }')
    assert data == {"first": {"count": 30}}
    data = client.execute('{ first(by: ["state", "-county"], rank: 2, dense: true) { count } }')
    assert data == {"first": {"count": 31}}


def test_root():
    app = load("flights", NAME="test")
    assert asyncio.run(app.get_root_value(None)) is app.root_value
    assert app.root_value.test
    with pytest.warns(UserWarning):
        assert load("nofields.parquet", NAME="test")
    app = load("zipcodes.parquet", COLUMNS=json.dumps(["state"]))
    assert app.root_value.schema().names == ("state",)
    app = load("zipcodes.parquet", COLUMNS=json.dumps({"zipCode": "zipcode"}))
    assert app.root_value.schema().names == ("zipCode",)


def test_federation(fedclient):
    data = fedclient.execute(
        "{ _service { sdl } airlines { __typename carrier count } flights { __typename count } }"
    )
    sdl = data["_service"]["sdl"]
    assert 'type Airlines implements Dataset @key(fields: "carrier")' in sdl
    assert "carrier: String" in sdl
    assert data["airlines"] == {"__typename": "Airlines", "carrier": None, "count": 16}
    assert data["flights"] == {"__typename": "Flights", "count": 336776}

    data = fedclient.execute("""{ _entities(representations: {__typename: "Airlines", carrier: "AA"}) {
        ... on Airlines { carrier count row { name } } } }""")
    assert data == {
        "_entities": [{"carrier": "AA", "count": 1, "row": {"name": "American Airlines Inc."}}]
    }
    data = fedclient.execute("""{ airlines { project(columns: {alias: "indices", window: {rowNumber: null}}) {
        filter(carrier: {eq: "AA"}) { column(name: "indices") { ... on BigIntColumn {
        takeFrom(field: "airlines") { __typename column(name: "name") { count } } } } } } } }""")
    table = data["airlines"]["project"]["filter"]["column"]["takeFrom"]
    assert table == {"__typename": "Airlines", "column": {"count": 1}}


def test_join(fedclient):
    with pytest.raises(ValueError):
        fedclient.execute("""{ flights { join(right: "airlines", keys: "origin") { any } } }""")
    data = fedclient.execute("""{ flights { join(right: "airlines", keys: "carrier")
        { count schema { names } } } }""")
    table = data["flights"]["join"]
    assert table["count"] == 336776
    assert set(table["schema"]["names"]) > {"carrier", "name", "origin"}
    data = fedclient.execute("""{ flights { join(right: "airlines", keys: "carrier", rkeys: "carrier", how: "right")
        { count schema { names } } } }""")
    table = data["flights"]["join"]
    assert table["count"] == 336776
    assert set(table["schema"]["names"]) > {"carrier", "name", "origin"}
    data = fedclient.execute(
        '{ flights { slice(limit: 10) { asofJoin(right: "flights", on: "distance", tolerance: 1) { count } } } }'
    )
    assert data == {"flights": {"slice": {"asofJoin": {"count": 82}}}}
    with pytest.raises(ValueError):
        fedclient.execute(
            '{ flights { slice(limit: 10) { asofJoin(right: "flights", on: "distance", scalar: {duration: "PT1S"}) { count } } } }'
        )
    data = fedclient.execute(
        '{ flights { slice(limit: 10) { asofJoin(right: "flights", on: "distance", keys: "carrier", rkeys: "carrier") { count } } } }'
    )
    assert data == {"flights": {"slice": {"asofJoin": {"count": 10}}}}
    data = fedclient.execute('{ airlines { crossJoin(right: "airlines") { count } } }')
    assert data == {"airlines": {"crossJoin": {"count": 256}}}


def test_sets(fedclient):
    data = fedclient.execute('{ airlines { difference(table: "airlines") { count } } }')
    assert data == {"airlines": {"difference": {"count": 0}}}
    data = fedclient.execute('{ airlines { intersect(table: "airlines") { count } } }')
    assert data == {"airlines": {"intersect": {"count": 16}}}
    data = fedclient.execute('{ airlines { union(table: "airlines") { count } } }')
    assert data == {"airlines": {"union": {"count": 32}}}
