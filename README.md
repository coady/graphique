[![image](https://img.shields.io/pypi/v/graphique.svg)](https://pypi.org/project/graphique/)
![image](https://img.shields.io/pypi/pyversions/graphique.svg)
[![image](https://pepy.tech/badge/graphique)](https://pepy.tech/project/graphique)
![image](https://img.shields.io/pypi/status/graphique.svg)
[![build](https://github.com/coady/graphique/actions/workflows/build.yml/badge.svg)](https://github.com/coady/graphique/actions/workflows/build.yml)
[![image](https://codecov.io/gh/coady/graphique/branch/main/graph/badge.svg)](https://codecov.io/gh/coady/graphique/)
[![CodeQL](https://github.com/coady/graphique/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/coady/graphique/actions/workflows/github-code-scanning/codeql)
[![image](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)

[GraphQL](https://graphql.org) service for Python dataframes and [Parquet](https://parquet.apache.org) datasets, built on [Ibis](https://ibis-project.org) and [Strawberry](https://strawberry.rocks). The schema is derived from the tables, queries run on any of ibis's [20+ backends](https://ibis-project.org/why#how-does-ibis-work) — DuckDB, PostgreSQL, Polars, BigQuery, etc. — and services are ready to join a [federated](https://www.apollographql.com/docs/graphos/schema-design/federated-schemas/federation) supergraph. Examples and utilities facilitate using [DuckDB](https://duckdb.org/) - the default backend - and partitioned parquet datasets.

## Usage
An app is configured in Python: attach tables to a `Query` type.
```python
import ibis
from graphique import GraphQL


class Query:
    flights = ibis.read_parquet("flights.parquet")
    airlines = ibis.read_parquet("airlines.parquet")


app = GraphQL(Query)
```

Start like any [ASGI](https://asgi.readthedocs.io/en/latest/index.html) app.
```console
uvicorn <module>:app
```

### Quickstart
The example app serves any parquet file or directory. If no `NAME` is specified, table is the root query type.
```console
env PARQUET_PATH=... uvicorn graphique.service:app
```

Open http://localhost:8000/ to try out the API in [GraphiQL](https://github.com/graphql/graphiql/tree/main/packages/graphiql#readme). There are test fixtures at `./tests/fixtures/`. Configuration options are in the `./graphique/service.py` example, which is also a starting point for a custom app.

```console
env PARQUET_PATH=... strawberry export-schema graphique.service:app.schema
```
outputs the graphql schema.

### Customize
Datasets are federated by default; use `typed` to add keys. Additionally subclass `Dataset` to add fields, and opt in to the schema-typed fields with `TypedFields`.
```python
import strawberry
from graphique import Dataset, TypedFields, typed

flights = ibis.read_parquet("flights.parquet")


@strawberry.type
class Flights(Dataset):
    filter, columns, row = TypedFields.from_schema(flights.schema(), "Flights")

    @strawberry.field
    def carriers(self) -> list[str]:
        return self.table.select("carrier").distinct()["carrier"].to_list()


class Query:
    flights = Flights(table=flights)
    airlines = typed(ibis.read_parquet("airlines.parquet"), name="airlines", keys=["carrier"])
```

### Features
* **Derived schema**: typed `filter` arguments, `columns`, and `row` fields from the table schema, with a `Column` type for every ibis data type.
* **Any backend**: queries compile to lazy ibis expressions, with no Python loops. Scalars do not become Python types until serialized, and tables are cached automatically when multiple fields are requested. `toSql` shows the compiled query.
* **Federation**: named tables are federation types; `keys` make them entities resolved by equality. Tables can also return entity stubs from ID columns, linking to types in other subgraphs.
* **Extensible**: subclass `Dataset` and add fields with Strawberry.
* **Safe defaults**: raw `sql` is denied unless permissions are opted in.
* **Operations**: `MetricsExtension` reports per-resolver timings. For partitioned parquet, [DuckLake](https://ducklake.select) (`graphique.ducklake.register` / `attach`) keeps partition metadata in a catalog, so DuckDB can prune and count without scanning footers; `attach` opens it read-only for multiple workers. `python -m graphique.partition` in `graphique[cli]` writes hive-layout parquet out-of-core.

### API
Each table implements the `Dataset` interface, with fields for:

* selection: `filter`, `slice`, `take`, `dropNull`, joins, and set operations
* projection: `project`, `columns`, `column`, `row`, `cast`, `unpack`, `fillNull`
* aggregation: `group`, `distinct`, `runs`, `unnest`, `count`, `any`
* ordering: `order`, `first`
* reflection: `schema`, `optional`, `toSql`

Columns implement the `Column` interface, with a type for each data type: Boolean, Int, BigInt, Float, Decimal, Date, Datetime, Time, Duration, Base64, String, Array, Struct. All columns have a `values` field; additional fields vary by type.

Tables are column-oriented, and graphique encourages that usage for performance. A single `row` field is provided for convenience, but a field for a list of rows is not; requesting parallel columns is far more efficient.

## Installation
```console
pip install graphique[server,cli]
```

## Dependencies
* ibis-framework (with duckdb or other backend)
* strawberry-graphql[asgi,cli]
* pyarrow
* isodate
* uvicorn (or other [ASGI server](https://asgi.readthedocs.io/en/latest/implementations.html))

## Tests
100% branch coverage.

```console
pytest [--cov]
```
