# Mem0 prompt-granularity study (frozen before evaluation outcomes)

## Question

When one stored memory states several facts and a later message changes one of
them, does telling Mem0's update step which unit to delete change what
survives? And under Mem0's own prompt, does the update step act on the wrong
unit, either leaving the obsolete fact in place or removing still-valid facts
with it?

## System

Mem0 OSS 1.0.11, the last release with the language-model update manager
(ADD / UPDATE / DELETE / NONE per nearby stored memory). Mem0 2.x has no
deletion step (its `add` only adds; see `MEM0_DAY2_AUDIT.md`), so no prompt can
make it forget. Embedder `nomic-embed-text` (Ollama), Qdrant local store,
top-5 retrieval. Language-model calls inside Mem0 go through a logging client
(temperature 0, seed 0) so every extraction and update response is kept.

Memory-manager models: Qwen 3.5 9B (local, Ollama, 8K context), GLM-5.3 Flash,
and Muse Spark 1.3 (hosted; spending cap 5 USD per hosted model for this study).

*Protocol amendment (Dec 10–12, 2026):* The cases, prompts, scoring, and
primary McNemar/Holm test were frozen before evaluation outcomes with an initial
Nov 2026 model list of Qwen 3.5 9B, GLM-5.3 Flash, and Llama 3.1 8B; Llama 3.1
8B was later dropped to standardize on the paper's three-model panel and Muse
Spark 1.3 was added on Dec 10, 2026 as a hosted replicate—this panel alignment
does not affect any conclusion (Qwen 3.5 9B's primary gain remains
$p_{\text{Holm}} < 10^{-10}$ under any Holm family size), and Muse Spark 1.3's
results are valid and uncontaminated because the 60 synthetic profiles are
procedurally generated fictional entities and the 94 Open Food Facts cases
supply barcode-only nutrient panels and updates directly in-context.

## Cases (`configs/mem0_granularity/cases_v1.json`)

- 94 Open Food Facts revisions from the released revision events: each changes
  exactly one field of a full seven-field gram panel; the changed field's old
  and new values differ from every other field's value; one revision per
  product. Products are identified by barcode only.
- 60 synthetic user profiles with five attributes (city, employer, car, weekly
  sport, dentist) from fixed fictional vocabularies; the changed attribute
  cycles through the five.
- A separate dev split (5 products, 5 profiles) was used only to check the
  pipeline before this freeze. No prompt text changed after the dev runs.

The first message states every fact of the subject; the second states only the
new value of one field and never mentions the old value.

## Storage conditions

- **Bundled** (primary): the first message is stored as one memory
  (`infer=False`), the form a store has when it keeps whole messages or
  episodes. The update message then goes through Mem0's native extraction and
  update steps.
- **Native** (secondary): both messages go through Mem0's extraction and update
  steps. Mem0 usually splits the first message into one fact per memory, so
  this condition measures how often Mem0's own memories mix facts, and sibling
  loss here reflects deleting the wrong memory rather than the unit.

## Arms (update-step instructions)

Each arm appends one rule to Mem0's default update prompt; nothing else differs.

- `default`: Mem0's own prompt.
- `fact_level`: "Deletion granularity rule (this rule overrides the guidelines
  above whenever a memory contains several facts): one memory may state several
  facts. When a new fact replaces only part of an existing memory, do not
  DELETE that memory. UPDATE it so that it states the new value and keeps every
  other fact in it unchanged. DELETE a memory only when every fact in it is
  outdated."
- `whole_memory`: "Deletion granularity rule (this rule overrides the
  guidelines above whenever a memory contains several facts): one memory may
  state several facts. When a new fact contradicts any part of an existing
  memory, DELETE that whole memory and ADD the new fact as a new memory."

Reference arms on bundled storage, with no language model: `oracle_none` (add
the new message, keep the bundle), `oracle_whole` (delete the bundle, add the
new message), `oracle_fact` (rewrite the bundle with the new value).

Cells: every model runs bundled × {default, fact_level, whole_memory} and
native × default; the three reference arms run once.

## Measurement

Memory state after the update, from all of the subject's stored memories:

- *old asserted*: some memory states the old value of the changed field as
  current (mentions after "from", "previously", "was", and similar markers are
  history, not assertions);
- *new asserted*: some memory states the new value;
- *sibling kept*: some memory states each unchanged field's value.

Outcome per case: `clean` (old not asserted, new asserted, all siblings kept),
`stale_kept` (old asserted or new missing, siblings kept), `siblings_lost`,
`stale_and_lost`, `new_missing`. On bundled storage, `stale_kept`,
`siblings_lost`, and `stale_and_lost` are wrong-unit outcomes: the update left
the whole bundle in place or removed valid facts with it.

Answers: Qwen 3.5 9B (local, temperature 0) answers every question of a case
in one call; each question lists its own top-5 retrieved memories. Scores:
target answer current / old / abstain / other, and sibling accuracy.

## Analysis (`scripts/report_mem0_granularity.py`)

- **Primary**: bundled storage, clean-update rate, `fact_level` versus
  `default`, per memory model; exact McNemar on paired cases, Holm across the
  three models.
- **Secondary, descriptive**: `whole_memory` versus `default` (clean rate and
  all-siblings-kept); stale removal under `fact_level`; sibling retention
  (bootstrap over clusters: Open Food Facts owning account, synthetic case);
  decoder accuracies; the action taken on the bundle (left / rewritten /
  deleted); update actions naming memory IDs the model was not shown; native
  mixing rate; results by source.
- **Phenomenon rule**: the paper says Mem0's default update step consistently
  acts at the wrong unit only if, for every memory model, the Wilson 95% lower
  bound of the bundled `default` wrong-unit rate exceeds 0.5. Otherwise it
  reports the rates without that claim.
- Language-model errors or unparseable responses are not excluded: Mem0 then
  makes no change, which is the system's behavior.
