# Mem0 Benchmark Test-Set Licenses (`benchmarks/mem0/`)

The two frozen test sets in this directory have distinct license scopes:

1. **`cases_v1.json`** (154 eval + 10 dev = 164 cases total) is a mixed test set:
   - **99 Open Food Facts-derived cases** (`"source": "off"`): Contains
     information from **Open Food Facts** (<https://world.openfoodfacts.org>),
     made available under the **Open Database License (ODbL) v1.0**
     (<https://opendatacommons.org/licenses/odbl/1-0/>). These entries are
     distributed under **ODbL v1.0**, not the repository's top-level MIT
     License. See `../openfoodfacts/LICENSE.md`.
   - **65 synthetic cases** (`"source": "synthetic"`): Licensed under the
     **MIT License** (see `../../LICENSE`).

2. **`stress_cases_v1.json`** (60 eval + 5 dev = 65 profiles total):
   - All 65 profiles (`"source": "synthetic_stress"`) are original synthetic
     data licensed under the **MIT License** (see `../../LICENSE`).
