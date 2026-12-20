# Grain taxonomy for protocol v0.7

The v0.6 result artifacts retain their serialized values
`token`, `episode`, and `skill`. Protocol v0.7 uses mechanism-neutral names:

![Record, source-bundle, and native-group definitions with Lichess, tool-evolution, conversation, and external-harness instances.](figures/paper/grain_taxonomy_instances.png)

| v0.7 grain | Meaning | v0.6 alias |
|---|---|---|
| `record` | One independently addressable memory assertion | `token` |
| `source_bundle` | Records captured from one native observation or source event | `episode` |
| `native_group` | A coarser unit defined outside the benchmark by the system or source | `skill` |

`token` was never an LLM tokenizer token. Renaming it to `record` removes that
ambiguity. `source_bundle` includes a conversation session, filing, release
observation, or chess move. `native_group` includes an upstream operation, tool,
skill file, or system-native semantic unit; it does not authorize the benchmark
to invent a group merely to fill a matrix cell.

## Eligibility rule

Each dataset is evaluated only at grains it naturally supports:

- Lichess: square or piece-state `record`; move `source_bundle`.
- Pokémon Showdown: banned species/item/ability/move `record`; format-file
  commit `source_bundle`; ladder format `native_group`.
- Versioned executable tools: parameter or instruction `record`; release
  observation `source_bundle`; upstream operation/tool `native_group`.
- Conversations: evidence `record`; source session `source_bundle`; a
  `native_group` only when the evaluated system exposes one.
- External memory systems: their own enumerated units, with no relabeling as a
  ForgetBench skill.

Unsupported coordinates are absent, not scored as failures and not synthesized
from benchmark-only metadata.

## Comparability

Comparisons are primarily within source and system. Cross-source summaries may
compare the same abstract grain kind, but must retain each native label and
must not imply that a chess move, conversation session, and software release
have identical semantics.

The compatibility mapping is implemented in `forgetbench/schema/v07.py`.
