from pathlib import Path

import ibis

from graphique import typed

from .conftest import TestClient

fixtures = Path(__file__).parent / "fixtures"
airlines = ibis.read_parquet(fixtures / "airlines.parquet")


class Query:
    airlines = typed(airlines, name="airlines", keys=["carrier"])
    flights = ibis.read_parquet(fixtures / "flights")


app = TestClient(Query)
