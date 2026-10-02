"""Model-aware routing: capability profiles in SQL, decisions in code.

The store (store.py, schema.sql) is the single source of truth about engines;
the router (router.py) queries it and never names one. seed.py registers what
this machine can actually reach.
"""
from forge.routing.router import (Decision, NoEligibleEngine, Router,   # noqa: F401
                                  TaskSpec, complexity_of, EFFORT)
from forge.routing.store import RoutingStore, DB_PATH                   # noqa: F401
