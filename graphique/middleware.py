"""
ASGI GraphQL utilities.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
from typing import ClassVar, NamedTuple, Self

import ibis
import strawberry.asgi
import strawberry.schema.config
from strawberry import UNSET, Info
from strawberry.extensions import tracing
from strawberry.types.field import StrawberryField
from strawberry.utils.str_converters import to_camel_case

from .inputs import Filter
from .interface import Dataset
from .models import Column, doc_field
from .scalars import Array, BigInt, scalar_map, schema_types


class MetricsExtension(tracing.ApolloTracingExtension):
    """Human-readable metrics from apollo tracing."""

    def get_results(self) -> dict:
        tracing = super().get_results()["tracing"]
        metrics = self.execution_context.context.get("metrics", {})
        resolvers = []
        for resolver in tracing["execution"]["resolvers"]:  # pragma: no cover
            path = tuple(resolver["path"])
            resolvers.append({"path": path, "duration": self.duration(resolver)})
            resolvers[-1].update(metrics.get(path, {}))
        metrics = {"duration": self.duration(tracing), "execution": {"resolvers": resolvers}}
        return {"metrics": metrics}

    @staticmethod
    def duration(data: dict) -> str | None:
        return data["duration"] and str(timedelta(microseconds=data["duration"] / 1e3))


class GraphQL(strawberry.asgi.GraphQL):
    """ASGI GraphQL app with root value(s).

    Args:
        root: root table, Query type, or instance to attach as the Query root
        extensions: additional extensions to enable
        **kwargs: additional `asgi.GraphQL` options
    """

    options: ClassVar[dict] = {
        "types": Column.registry.values(),
        "config": strawberry.schema.config.StrawberryConfig(scalar_map=scalar_map),
    }

    def __init__(self, root: ibis.Table | type | object, extensions: Iterable = (), **kwargs):
        self.root_value, Schema = root, strawberry.federation.Schema
        if isinstance(root, ibis.Table):
            self.root_value, Schema = typed(root), strawberry.Schema
        elif isinstance(root, type):  # pragma: no branch
            self.root_value = root_value(root)
        schema = Schema(type(self.root_value), extensions=extensions, **self.options)
        super().__init__(schema, **kwargs)

    async def get_root_value(self, request):
        return self.root_value


def root_value(cls: type):
    """Convert a `Query` class to be a root value instance with typed fields.

    ```python
    class Query:
        name = source
        ...

    @strawberry.type
    class Query:
        name: Table
        ...

    Query(name=Table(table=source), ...)
    ```
    """
    data = {}
    for name, value in vars(cls).items():
        if isinstance(value, (ibis.Table, Dataset)):
            data[name] = typed(value, name) if isinstance(value, ibis.Table) else value
    annotations = {name: type(data[name]) for name in data}
    cls = type(cls.__name__, cls.__bases__, {"__annotations__": annotations})
    return strawberry.type(cls)(**data)


def typed(table: ibis.Table, name: str = "", keys: Sequence[str] = ()) -> Dataset:
    """Return schema-derived `Dataset` instance for `table`.

    Args:
        table: ibis table
        name: optional prefix for the type names
        keys: keys for federation
    """
    return implement(table.schema(), name, keys)(table=table)


class TypedFields(NamedTuple):
    """Schema-typed `Dataset` fields, which replace the dynamic methods of the same name."""

    filter: StrawberryField
    """filter with typed arguments"""
    columns: StrawberryField
    """columns with typed objects"""
    row: StrawberryField
    """row with typed scalars"""

    @classmethod
    def from_schema(cls, schema: ibis.Schema, prefix: str = "") -> Self:
        """Return typed fields derived from an ibis schema.

        Args:
            schema: ibis schema
            prefix: prefix for the type names
        """
        types = dict(schema_types(schema))
        Columns, Row = columns_type(types, prefix), row_type(types, prefix)
        filter = doc_field(Dataset.filter)
        filter.arguments = list(Filter.resolve_args(dict(schema_types(schema, filters=True))))

        def columns(self, info: Info) -> Columns:  # type: ignore
            """fields for each column"""
            return Columns(**Dataset.columns(self, info))

        def row(self, info: Info, index: BigInt = 0) -> Row | None:  # type: ignore
            """Return scalar values at index."""
            values = Dataset.row(self, info, index)
            for field, value in values.items():
                if isinstance(value, Column) and types[field] is not Array:
                    raise TypeError(f"Field `{field}` cannot represent `Column` value")
            return Row(**values)

        return cls(filter, doc_field(columns), doc_field(row))


def implement(schema: ibis.Schema, name: str = "", keys: Sequence[str] = ()) -> type[Dataset]:
    """Create `Table` type which implements `Dataset` interface with schema-aware fields.

    Args:
        schema: ibis schema
        name: optional prefix for the type names
        keys: keys for federation
    """
    types = dict(schema_types(schema))
    prefix = to_camel_case(name.title())

    class Table(Dataset):
        if types:  # empty generated types would be invalid
            filter, columns, row = TypedFields.from_schema(schema, prefix)

    for key in keys:
        Table.__annotations__[key] = types[key] | None
        setattr(Table, key, strawberry.field(default=None))
    options = {"name": prefix or "Table", "description": "a dataset with a derived schema"}
    return strawberry.federation.type(Table, keys=keys, **options)


def row_type(types: Mapping, prefix: str = "") -> type:
    """Return typed `Row`."""
    namespace = {name: strawberry.field(default=UNSET, name=name) for name in types}
    annotations = {name: (Column if cls is Array else cls) | None for name, cls in types.items()}
    cls = type(prefix + "Row", (), dict(namespace, __annotations__=annotations))
    return strawberry.type(cls, description="scalar fields")


def columns_type(types: Mapping, prefix: str = "") -> type:
    """Return typed `Columns`."""
    namespace = {name: strawberry.field(default=UNSET, name=name) for name in types}
    annotations = {name: Column.registry[types[name]] | None for name in types}
    cls = type(prefix + "Columns", (), dict(namespace, __annotations__=annotations))
    return strawberry.type(cls, description="fields for each column")
