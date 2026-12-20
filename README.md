# AgentForgetBench

**AgentForgetBench: A Benchmark for Deletion Granularity in Agent Memory**

AgentForgetBench evaluates how **deletion granularity** — removing obsolete agent memories at the **object** (atomic fact), **event** (source bundle / episode), or **association** (skill / group) unit, or through **compaction** (`refuse`, `expand`, `rewrite`) and **native memory-system ontologies** (Mem0, Graphiti, MemMachine) — trades off **stale-evidence suppression** against **collateral deletion of still-valid sibling memories**.

This repository ships:
- All frozen benchmark test sets (`benchmarks/`) needed to evaluate your own **LLM**, **forgetting policy**, **retriever**, or **memory system**.
- A unified CLI (`agentforgetbench`) for integrity verification, fast CPU smoke testing, running any benchmark panel, and offline verification of all paper tables.
- Compact frozen summary receipts (`results/`) reproducing Tables 2–4 and Appendices B–E offline with zero API keys.

---

## 5-Minute Quickstart

Requires **Python 3.11+**.

```bash
git clone https://github.com/QCLyu/agentforgetbench.git
cd agentforgetbench
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. List all benchmark panels, test sets, granularities, and licenses
agentforgetbench list

# 2. Verify SHA-256 checksums of every frozen test set
agentforgetbench verify

# 3. Run a fast (<10s, CPU-only, 0 API keys) end-to-end check across all panels
agentforgetbench smoke

# 4. Reproduce the paper's frozen tables offline from results/
agentforgetbench score
```

---

## Benchmark Suite (`benchmarks/`)

| Panel | Test Set Path | Scale | Granularities / Interventions | License |
|---|---|---|---|---|
| **Synthetic Worlds** | `benchmarks/synthetic/` | Factual, Region Remap, API (`10` seeds each) | `token` (object), `episode` (event), `skill` (association) | MIT |
| **Lichess Board State** | `benchmarks/lichess/september-2026-sample.json.gz` | 200 games / 17,425 updates (398 decoder cases) | `record` (object) vs. `source_bundle` (event) | CC0 1.0 |
| **Open Food Facts & Compaction** | `benchmarks/openfoodfacts/revision-sample-v1.json` | 52 accounts / 750 updates (252 products) | `none`, `atom`, `episode` + compaction (`refuse`, `expand`, `rewrite`) | ODbL v1.0 |
| **Pokémon Showdown** | `benchmarks/showdown/evaluation-cases-v1.json` | 43 natural + 43 renamed-twin cases (6 formats) | `record` (object) vs. `native_group` (association) | MIT |
| **Mem0 Prompt & Stress** | `benchmarks/mem0/{cases_v1,stress_cases_v1}.json` | 154 single-update eval + 60 dense 3-update eval | `default`, `fact_level`, `whole_memory` | MIT / ODbL v1.0 |
| **Native Ontology (Graphiti & MemMachine)** | `benchmarks/native/` | 157 pooled cases (ConvoMem + LongMemEval manifests) | Native narrow vs. native coarse deletion | Manifests MIT / CC BY-NC 4.0 |

> **External datasets:** Raw conversation text for `LongMemEval-S cleaned` and `Salesforce/ConvoMem` is not vendored in git. Download and checksum-verify them on demand with:
> ```bash
> python scripts/fetch_external_data.py --dataset longmemeval
> python scripts/fetch_external_data.py --dataset convomem
> ```

---

## Running Benchmarks on Your Own LLM or Policy

### 1. Run Structural Evaluations (CPU-only, no API keys)

```bash
# Synthetic worlds (factual / remap / api)
agentforgetbench run synthetic --world factual --seeds 0,1 --out runs/factual.json
agentforgetbench run synthetic --world remap --seeds 0,1 --out runs/remap.json

# Lichess (transparently reads .json.gz)
agentforgetbench run lichess --structural-only --limit 20 --out runs/lichess.json

# Open Food Facts uncompacted & compaction ablation (threshold 24, span 2)
agentforgetbench run off --structural-only --out runs/off_raw.json
agentforgetbench run off --structural-only --compaction --threshold 24 --retriever bm25 --out runs/off_compact.json

# Pokémon Showdown stateful policy comparison
agentforgetbench run showdown --structural-only --out runs/showdown.json
```

### 2. Evaluate Any OpenAI-Compatible or Local Ollama LLM

Configure credentials via environment variables (works with OpenAI, OpenRouter, vLLM, Ollama, etc.):

```bash
# Example A: Local Ollama (no API key needed)
export AGENTFORGETBENCH_BASE_URL="http://localhost:11434/v1"
agentforgetbench run lichess --model qwen3.5:9b --limit 10 --out runs/lichess_qwen.json
agentforgetbench run off --model qwen3.5:9b --compaction --threshold 24 --limit 5 --out runs/off_qwen.json

# Example B: Any OpenAI-compatible API
export AGENTFORGETBENCH_BASE_URL="https://api.openai.com/v1"
export AGENTFORGETBENCH_API_KEY="your-key"
agentforgetbench run synthetic --world factual --answerer llm --model gpt-4o-mini --seeds 0
```

### 3. Benchmark Your Own `ForgettingPolicy`

Subclass `agentforgetbench.baselines.policies.ForgettingPolicy` (see `examples/custom_policy.py`):

```bash
# Run the standalone Python example
python examples/custom_policy.py

# Or load any module:Class directly from the CLI
agentforgetbench run synthetic --world factual \
    --custom-policy examples.custom_policy:RecencyCapPolicy \
    --policies no_forget,keyed_revoke,recency_cap \
    --granularities token,episode,skill --seeds 0,1
```

### 4. Evaluate External Memory Systems (Mem0, Graphiti, MemMachine)

```bash
# Mem0 1.0.x prompt-granularity & dense stress (install optional extra `[mem0]`)
pip install -e ".[mem0]"
agentforgetbench run mem0 --suite single --model qwen3.5:9b --storage bundled --arm fact_level --limit 20
agentforgetbench run mem0 --suite stress --model qwen3.5:9b --arm whole_memory --limit 10

# Native ontology interventions (Graphiti / MemMachine; see docs/native_ontology_protocol.md)
agentforgetbench run native --system memmachine --help
agentforgetbench run native --system graphiti --help
```

---

## Reproducing Paper Tables & Running Tests

```bash
# Verify all frozen paper summary tables offline
agentforgetbench score
agentforgetbench score --panel off
agentforgetbench score --panel mem0

# Run the full unit & golden test suite
pytest

# Export an anonymous supplementary ZIP archive (for double-blind review)
python scripts/export_anonymous_zip.py --out /tmp/agentforgetbench-anonymous.zip
```

---

## Repository Layout

```text
agentforgetbench/     Core Python package (worlds, adapters, harness, policies, compaction, metrics, CLI)
benchmarks/           Frozen test sets and manifests (+ MANIFEST.sha256)
results/              Compact frozen paper summary JSONs (reproduces Tables 2-4 offline)
scripts/              Full evaluation, Mem0/native runners, external data fetcher, anonymous packager
examples/             Minimal custom ForgettingPolicy example
docs/                 Frozen protocol specifications and reproducibility guides
tests/                Unit tests, schema checks, and golden-metric regression tests
LICENSE               Top-level MIT License for original code and artifacts
NOTICE                Third-party dataset licenses, scope boundaries, and upstream attributions
```

---

## Licenses

Original code, synthetic worlds, Showdown cases, and aggregate summary receipts are released under the **MIT License** ([`LICENSE`](LICENSE)). Derived benchmark data carry their upstream open licenses and are **not** re-licensed under MIT:

- **Lichess** (`benchmarks/lichess/`): **CC0 1.0 Universal**
- **Open Food Facts** (`benchmarks/openfoodfacts/`): **ODbL v1.0** (see [`benchmarks/openfoodfacts/LICENSE.md`](benchmarks/openfoodfacts/LICENSE.md))
- **Mem0 test sets** (`benchmarks/mem0/`): **ODbL v1.0** for `"source": "off"` entries in `cases_v1.json`; **MIT** for synthetic entries and `stress_cases_v1.json` (see [`benchmarks/mem0/LICENSE.md`](benchmarks/mem0/LICENSE.md))
- **Pokémon Showdown** (`benchmarks/showdown/`): **MIT** (`smogon/pokemon-showdown`; excludes AGPL client)
- **LongMemEval** (`benchmarks/native/longmemeval_*.json`): **MIT** (`xiaowu0162/LongMemEval`; excerpts/adjudication only, full haystacks fetched on demand)
- **Salesforce/ConvoMem** (`benchmarks/native/convomem_sample_v1.json`): **CC BY-NC 4.0** (non-commercial; IDs/hashes only, no raw conversation text vendored)

See [`NOTICE`](NOTICE) for full third-party attribution, upstream license texts, and scope details.
