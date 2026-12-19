---
title: API
---

## Types
A typed schema is automatically generated from the table and its columns. However, advanced usage of tables often creates new columns - or changes the type of existing ones - and therefore falls outside the schema. Fields which create columns also allow aliasing, otherwise the column is replaced.

### Output
A column within the schema can be accessed by `Table.columns`.
```
{
    columns {
        <name> { ... }
    }
}
```

Any column can be accessed by name using `Dataset.column` and [inline fragments](https://graphql.org/learn/queries/#inline-fragments).
```
{
    column(name: "...") {
        ... on <Type>Column { ... }
    }
}
```

### Input
Input types don't have the equivalent of inline fragments, but GraphQL does has the [OneOf input](https://graphql.org/blog/2025-09-04-multioption-inputs-with-oneof/) pattern. Effectively the type of the field becomes the name of the field.


`Table.filter` provides simple queries for columns within the schema, and a `where` arguments for complex expressions.
```
{
    filter(<name>: { ... }, ..., where: { ... })  { ... }
}
```

`Table.project` also supports complex expressions with aliased column names.
```
{
    project(columns: [{ ... }])  { ... }
}
```

Note list inputs allow passing a single value, [coercing the input](https://spec.graphql.org/October2021/#sec-List.Input-Coercion) to a list of 1.

The versatility of expressions can become complicated and unreadable. Consider applying expected projections to the root at startup, making `filter` and `project` simpler without performance penalty. Fields are not automatically camel-cased for the same reason; it's simpler to project first.

## Partitions
Partitioned parquet datasets may be registered with [DuckLake](https://ducklake.select/) so DuckDB can prune files and answer `count` from catalog metadata.

* `graphique.ducklake.register` — attach a catalog and add files (default catalog is in-memory)
* `graphique.ducklake.attach` — open an existing catalog read-only (suitable for multi-worker services)

`graphique.polars.connect` provides a custom [Polars](https://pola.rs) backend which defaults to `engine="auto"` for streaming arrow tables.

## Roots
A single root can be attached directly. This is not common - but perfectly valid - GraphQL usage. The resolvers receive the [table object](https://graphql.org/learn/execution/#root-fields-and-resolvers) as the first argument, just as with nested fields.

Alternatively multiple named roots can be attached. This also enables federation, which can be ignored if not needed. Optionally keys can also be specified, which are translated into matching equality queries.

To expose parquet IDs as federated entity stubs from another subgraph, [subclass the table](customize.qmd) and add a list field.

`IntColumn.takeFrom` enables using one table as an index into another. Whether there is a performance benefit over `filter` will of course vary by backend, but there is potential to be orders of magnitude faster than a scan.

## Column selection
Each field resolver transforms a table or column as needed. Ibis is [lazily executed](https://ibis-project.org/tutorials/basics), so there is no `select` field because it's handled automatically. Conversely if multiple table fields are requested, the [table selection is cached](https://ibis-project.org/reference/expression-tables#ibis.expr.types.relations.Table.cache) for performance and consistency.

This can have varying results in the few fields which implicitly reference "all" columns: `distinct(on: null)` and `dropNull`.

Some backends cache on the server, and may not have permissions to do so, e.g., a read-only PostgreSQL connection. The `Dataset.caching` policy configures the behavior per type:

* `backend` (default): built-in `Table.cache`
* `memory`: an in-memory table on the default backend
* `off`: disable caching

Clients can also cache explicitly with the `cache` field, optionally forcing an in-memory table.

## Arrays
Ibis [Array columns](https://ibis-project.org/reference/expression-collections#ibis.expr.types.arrays.ArrayValue) are supported. `unnest` flattens arrays back to scalars, and `group: {aggregate: {collect: ...}}` also creates arrays.

## Nulls
GraphQL continues the long tradition of confusing ["optional" with "nullable"](https://github.com/graphql/graphql-spec/issues/872). Graphique strives to be explicit regarding what may be omitted versus what may be null.

### Output
Ibis has first-class support for nulls, so array scalars are nullable. Non-null scalars are used where relevant.

Columns and rows are nullable to allow partial query results. `Dataset.optional` provides the same for tables. Subject to change pending GraphQL's [semantic nullability](https://github.com/graphql/graphql-wg/blob/main/rfcs/SemanticNullability.md).

### Input
Default values and non-null types are used wherever possible. When an input is optional and has no natural default, there are two cases to distinguish:

* if null is expected and semantically different, the input's description explains null behavior
* otherwise the input has an `@optional` directive, and explicit null behavior is undefined
