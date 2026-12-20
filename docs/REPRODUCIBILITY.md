# Reproducing the ForgetBench paper

This guide holds the machine provenance and exact commands behind the paper.
The manuscript appendix describes what was run in prose; this file says where
each artifact lives and how to regenerate it.

`tmlr-submission/` and `arxiv-submission/` are generated from `manuscript/`
by `scripts/export_manuscript.py`; edit `manuscript/` only.

## Grain names in code

The paper's grain names map to the code's identifiers as follows.

| Paper | Code (`granularity`) | Showdown / Lichess runners |
| --- | --- | --- |
| atom | `token` | `record` |
| episode | `episode` | `source_bundle` (Lichess move) |
| cluster | `skill` | `native_group` (Showdown format) |

## Symbolic freeze

- Aggregate: `results/v06/combined.json` (1,728 rows / 207 cells), released
  compressed as `results/v06/combined.json.gz`; statistics in
  `results/v06/statistics.json`. `release-manifest.json` records compressed
  and uncompressed SHA-256 digests.
- All symbolic rows were regenerated without resume from clean commit
  `33423afe20b2ed43abac49dd61b502304838d9ed`; every row records that SHA and
  `git_dirty=false`. The strict validator passes without `--allow-dirty`.
- `combined.json` is a metrics-only slim of the cell archive; `timestep_logs`
  remain in `results/v06/cells/` and are not needed to regenerate figures,
  numbers, or tables.

```bash
python scripts/run_v06.py --dry-run            # inspect the matrix
python scripts/run_v06.py --workers 8 --resume # run or resume
python scripts/report_stats_v06.py             # statistics
python scripts/validate_v06_freeze.py          # freeze validation
python scripts/package_v06_release.py          # package the aggregate
python scripts/generate_v06_figures.py --final
python scripts/generate_v06_numbers.py
python scripts/generate_v06_tables.py
python scripts/generate_v06_runtime.py         # runtime provenance
```

The matrix is declared in `configs/v06_freeze_manifest.json`.
`scripts/run_publication_v06.sh` chains resume, statistics, freeze validation,
and `manuscript_sync.py --require-complete` before export.

## LongMemEval reference slice

- Source: `longmemeval_s_cleaned.json` from the Hugging Face dataset
  `xiaowu0162/longmemeval-cleaned` (MIT), revision
  `98d7416c24c778c2fee6e6f3006e7a073259d48f`, file SHA-256
  `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
  Downloaded into the ignored `data/raw/` cache; not vendored.
- Reviewed include/exclude decisions and evidence aliases: `data/audits/`;
  the adjudication file is applied after the three first-pass batches.
- Clean Qwen decoder panel: `results/v06-qwen-longmemeval/` (`combined.json`,
  `statistics.json`, `response-cache.json.gz` with 132 unique responses).
  Run from clean commit `82e469442644793758a3478130068aee07719fc2`; analysis
  from clean commit `c8d3de960ae383deaae61953a113d9227bb174fc`. The dedicated
  cache was initialized empty because the older shared cache key did not pin
  the local model blob digest.
- Cluster-answer echo audit: `scripts/audit_longmemeval_skill_echoes.py`
  writes `results/v07-longmemeval-skill-echo-audit.json`.

## Matched-support design check

Frozen before outcomes in `configs/v06_construction_dependence_gate.json` and
`docs/CONSTRUCTION_DEPENDENCE_GATE.md`; results in
`results/v06-construction-dependence/` (400 symbolic and 12 decoder condition
rows; 129 unique local-model responses).

## Mem0 supplementary audit

`results/v06-mem0-day2/` (native, legacy, and explicit-ID contracts) and
`results/v06-mem0-e2e/` (full-retrieval fixed-decoder gate);
`docs/MEM0_DAY2_AUDIT.md` records package versions, model digests, prompts,
and raw responses.

## Native-ontology track (Graphiti, MemMachine, ConvoMem)

| Component | Version | Revision |
| --- | --- | --- |
| Graphiti | 0.29.3 | `021d3a57d511f21b10adaf7fa923bd5c1fce5e9d` |
| MemMachine | 0.3.9 | `1d3e0ce2782b83571e1974198c4d317e601cb263` |
| ConvoMem (Salesforce/ConvoMem, CC BY-NC 4.0) | — | `e3e9b39115b02346824c70d349350de738f8be41` |

Freezes: `docs/audits/v07-native-*.json`, `docs/audits/v07-graphiti-*.json`.
Released derived artifacts: `results/v07-native-ontology/` (`release-manifest.json`,
`annotations/unit_mappings.json`, `graphiti_baseline_verification.json`,
`outcomes.json`, `analysis.json`). Hashes of nonredistributed baseline
archives, raw captures, and decoder receipts are frozen in
`docs/audits/v07-native-baseline-snapshot.json` and
`docs/audits/v07-native-outcomes-freeze.json`. Protocol and results:
`docs/NATIVE_ONTOLOGY_PREREGISTRATION.md`, `docs/NATIVE_ONTOLOGY_RESULTS.md`.

With the pinned source packet reconstructed:

```bash
python scripts/build_native_unit_annotation_packet.py \
  --source-packet .audit_tmp/native_annotation_packet.json \
  --source-labels results/v07-native-ontology/annotations/source_labels.json \
  --graphiti .audit_tmp/native_graphiti_units.jsonl \
  --memmachine .audit_tmp/native_memmachine_units.jsonl \
  --output .audit_tmp/unit_mapping_packet.json

python -m scripts.verify_native_graphiti_baseline \
  --packet .audit_tmp/unit_mapping_packet.json \
  --mappings results/v07-native-ontology/annotations/unit_mappings.json \
  --output results/v07-native-ontology/graphiti_baseline_verification.json \
  --url http://127.0.0.1:8011/mcp/

python -m scripts.run_native_memmachine_condition \
  --condition narrow --packet .audit_tmp/unit_mapping_packet.json \
  --mappings results/v07-native-ontology/annotations/unit_mappings.json \
  --output .audit_tmp/memmachine_narrow_capture.json

# Restore the frozen Postgres and Neo4j archives before the coarse arm.
python -m scripts.run_native_memmachine_condition \
  --condition coarse --packet .audit_tmp/unit_mapping_packet.json \
  --mappings results/v07-native-ontology/annotations/unit_mappings.json \
  --output .audit_tmp/memmachine_coarse_capture.json

python -m scripts.finalize_native_ontology_outcomes \
  --source-labels results/v07-native-ontology/annotations/source_labels.json \
  --packet .audit_tmp/unit_mapping_packet.json \
  --mappings results/v07-native-ontology/annotations/unit_mappings.json \
  --memmachine-narrow .audit_tmp/memmachine_narrow_capture.json \
  --memmachine-coarse .audit_tmp/memmachine_coarse_capture.json \
  --graphiti-failure results/v07-native-ontology/graphiti_baseline_verification.json \
  --decoder-receipts .audit_tmp/memmachine_decoder_receipts.jsonl \
  --output results/v07-native-ontology/outcomes.json

python scripts/analyze_native_ontology.py \
  --outcomes results/v07-native-ontology/outcomes.json \
  --output results/v07-native-ontology/analysis.json
```

The condition runner verifies the frozen native inventory before deletion and
aborts on a mismatch. The narrow and coarse arms must run against independent
restores of the archives hashed in `docs/audits/v07-native-baseline-snapshot.json`;
replay or re-extraction is not a substitute.

## Public-history case studies

Frozen in `data/natural_history_case_studies.json`, built by
`python scripts/build_natural_case_studies.py`. Candidate manifests, review
sheets, exclusion reasons, and third-pass decisions are under `data/` and
`data/audits/`. Source licenses are recorded in
`configs/openapi_history_sources.json` and `configs/openapi_diversity_sources.json`.

## Pokémon Showdown

Frozen configs: `configs/showdown/history_census_v1.json`,
`contamination_v1.json`, `contamination_llama31_v1.json`,
`contamination_positive_controls_v1.json`, `stateful_eval_v1.json`,
`decoder_controls_v1.json`, `decoder_controls_v2.json`. The Llama 3.1 8B blob
SHA-256 is `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`.
The positive control uses `data/formats-data.ts` at the last commit before
2023-07-01.

Given an MIT server checkout containing the frozen commits:

```bash
python scripts/census_showdown_history.py --repo PATH_TO_SHOWDOWN \
  --output data/audits/showdown/history-census-v1.json
python scripts/build_showdown_history_candidates.py --repo PATH_TO_SHOWDOWN
python scripts/audit_showdown_history_candidates.py \
  --repo PATH_TO_SHOWDOWN --node PATH_TO_NODE_22
python scripts/build_showdown_evaluation.py
python scripts/run_showdown_contamination_probes.py
python scripts/classify_showdown_contamination.py \
  --responses data/audits/showdown/contamination-responses-v1.json
python scripts/run_showdown_contamination_probes.py \
  --freeze configs/showdown/contamination_llama31_v1.json \
  --output data/audits/showdown/contamination-responses-llama31-v1.json
python scripts/classify_showdown_contamination.py \
  --freeze configs/showdown/contamination_llama31_v1.json \
  --responses data/audits/showdown/contamination-responses-llama31-v1.json \
  --output data/audits/showdown/contamination-probes-llama31-v1.json
PYTHONPATH=scripts python scripts/run_showdown_positive_controls.py
python scripts/run_showdown_memory_check.py
python scripts/run_showdown_memory_check.py \
  --config configs/showdown/evaluation_llama31_v1.json \
  --output results/v07-showdown-memory-check-llama31.json
python scripts/run_showdown_stateful_eval.py
python scripts/report_showdown_stateful.py
PYTHONPATH=scripts python scripts/run_showdown_decoder_controls.py
PYTHONPATH=scripts python scripts/run_showdown_decoder_controls.py \
  --config configs/showdown/decoder_controls_v2.json \
  --output results/v07-showdown-decoder-controls-v2.json
python scripts/package_showdown_release.py
```

Results: `results/v07-showdown-stateful.json`,
`results/v07-showdown-memory-check-llama31.json`,
`results/v07-showdown-positive-controls.json`,
`results/v07-showdown-decoder-controls.json`,
`results/v07-showdown-decoder-controls-v2.json`. The per-case list of
cluster-grain target-answer errors (25 of 54 cases) is in the decoder-control
summaries.

## Lichess

Source: `lichess_db_standard_rated_2026-09.pgn.zst` (CC0), SHA-256
`1de8eb64fed443f4be310c779e8d60a13e6fc6e3b104bcb39a018eb056edec89`.
Frozen evaluation: `configs/lichess/evaluation_v1.json`; admitted cases:
`data/audits/lichess/decoder-cases-v1.json`; receipts:
`docs/audits/v07-lichess-natural-run.json`,
`docs/audits/v07-lichess-statistics.json`.

```bash
zstd -dc lichess_db_standard_rated_2026-09.pgn.zst | \
  python scripts/build_lichess_trace_sample.py --input - \
  --source-url https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst \
  --archive-sha256 1de8eb64fed443f4be310c779e8d60a13e6fc6e3b104bcb39a018eb056edec89 \
  --output data/audits/lichess/september-2026-sample.json
python scripts/freeze_lichess_decoder_cases.py
python scripts/run_lichess_natural_eval.py --approve-hosted-cap-usd 16.69
python scripts/report_lichess_natural.py
```

## Operational canaries

`docs/audits/v07-external-clean-repeat.json` (OpenClaw–MemU) and
`docs/audits/v07-hermes-anchor-v2.json` (Hermes–Qwen).

## Runtime and environment

- Runtime record: `manuscript/model-runtime.json`, validated by
  `manuscript/model-runtime.schema.json`. It lists every displayed decoder and
  a separate annotation-model section.
- Dependencies: `requirements/reproducibility.txt`;
  `scripts/generate_v06_runtime.py` writes
  `manuscript/generated/environment.freeze.txt` from `pip freeze --all`.
- Each result row records the Git SHA, dirty-tree flag, metrics version,
  configuration path and hash, policy coordinate, seed, and model/runtime
  metadata.
- Historical response caches under `results/llm_cache/` are excluded from
  release artifacts; the clean Qwen cache is packaged separately.

## Case studies and figures

Case studies: `results/v06-case-studies/case_studies.json`, generated by
`scripts/generate_v06_case_studies.py` (hashes all 24 source cells and stores
selected record IDs). Raster-redrawn figures are produced by the scripts in
`figures-slides-gen/`; `figures-slides-gen/raster_relabel.py` applies the
atom/episode/cluster labels to the redraws.
