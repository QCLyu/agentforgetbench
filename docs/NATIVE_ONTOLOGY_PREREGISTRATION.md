# Native-ontology prospective evaluation preregistration

**Status:** frozen before retrieval, deletion, decoder, or aggregate benchmark
outcomes  
**Candidate freeze:** `configs/native_ontology/convomem_sample_v1.json` plus all
37 audited LongMemEval cases  
**Operational gate:** `docs/NATIVE_ONTOLOGY_PILOT.md`

## Research question

When deletion units are created and exposed by real memory systems rather than
by ForgetBench, does deleting a broader native source unit cause more loss of
truth-valid neighboring information than deleting the narrow native fact unit
that represents the same obsolete support?

The study estimates system-conditional effects. It does not claim that
Graphiti or MemMachine represents every candidate, or that two OSS systems
cover all deployed ontologies.

## Systems and native interventions

### Graphiti v0.29.3

- Narrow: delete the system-extracted fact edge mapped to the old value.
- Coarse: delete the source episode supporting that edge.
- A fact supported by multiple episodes is primary-eligible only when the
  old-value support set can be matched exactly to the selected episode set.

### MemMachine v0.3.9

- Narrow: delete the system-extracted semantic feature mapped to the old value.
- Coarse: delete the source episodic memory mapped to the same old evidence.
- A feature is primary-eligible only when blinded annotation can map it to the
  old evidence without using retrieval or deletion outcomes.
- The local extraction model is Ollama Llama 3.1 8B. Semantic consolidation
  uses the native extractor with `ingestion_trigger_messages=1` and
  `ingestion_trigger_age=PT0S`; these alter scheduling only. Cases are ingested
  in fixed two-case batches to avoid overloading the single local model server.

No benchmark `skill`, profile-facet ID, old/current label, or desired action is
given to either system during ingestion or extraction.

## Blinding and eligibility

Two isolated model annotators first label source evidence without system units
or outcomes. A separate adjudicator resolves disagreements. A source case is
construct-valid when the adjudicated label is `genuine_change=yes`, with
nonempty old and current aliases supported by evidence.

After source labels are frozen, two isolated annotators receive randomized
unit manifests containing native IDs, text/facts, and source support, but no
retrieval ranks, deletion results, decoder responses, condition aggregates, or
other annotator labels. For each system they label:

1. whether a native narrow unit represents the old value;
2. whether a native current unit represents the current value;
3. the source episode corresponding to the old evidence;
4. truth-valid sibling units that share that episode; and
5. whether narrow and coarse interventions have matched obsolete support.

Disagreements are adjudicated in a third isolated pass. Model annotators are
reported as model annotators, not humans. Agreement is reported with raw
agreement and unweighted Cohen's kappa for categorical labels; alias overlap
is reported with set F1 after lowercase/whitespace normalization.

Primary eligibility is determined separately by system and requires a
construct-valid source label, an auditable old narrow unit, an auditable old
episode, and matched obsolete support. Missing current units and hallucinated
units are recorded as extraction outcomes and are not silently repaired.

## Baseline and intervention replay

For each system, all eligible namespaces are ingested once. After asynchronous
processing has stopped, the complete native store is snapshotted and hashed.
Before each condition:

1. restore the same snapshot;
2. enumerate units and verify the baseline manifest hash;
3. apply only the frozen native IDs for that condition;
4. record raw delete responses and post-delete store state; and
5. issue the frozen retrieval queries and decoder prompts.

The condition is invalid if its restored baseline manifest differs. There is
no re-extraction, prompt tuning, model substitution, unit replacement, or
case-specific retry after outcomes are visible.

## Retrieval and decoder

- Query: the source dataset question, unchanged.
- Retrieval depth: native top 5, with ties preserved in native order. Graphiti
  retrieves fact edges; MemMachine retrieves semantic features, matching each
  system's annotated narrow-unit ontology.
- Decoder: Ollama Qwen3.5-9B, digest prefix `6488c96fa5fa`.
- Temperature: 0; top-p: 1; fixed seed: 0; maximum output: 256 tokens.
- Prompt: `Answer the question using only the retrieved memory below. Return
  only the concise answer value, without explanation. If the memory is
  insufficient, return UNKNOWN.`, followed by the unchanged question,
  numbered native top-5 contexts, and `Answer:`. It contains no benchmark
  labels or intervention name.
- The same decoder prompt template is used for both systems and conditions.

Answers are scored against frozen adjudicated aliases as current, stale,
abstention, or other. Retrieval is scored independently; a stale retrieved
unit is not assumed to imply a stale answer.

## Outcomes

### Primary outcomes

For every system-eligible paired case:

1. **answer accuracy:** indicator that the decoder answer matches a current
   alias and no old alias;
2. **valid-sibling retention:** fraction of annotated truth-valid sibling
   units remaining addressable after intervention.

The estimand is narrow minus coarse. Positive values favor narrow deletion.
Graphiti and MemMachine are separate estimands; they are not pooled.

### Required secondary outcomes

- old-unit removal success;
- current-unit retention;
- stale old unit in native top 5;
- current unit in native top 5;
- stale/current/abstention/other decoder rates;
- count of all native units removed;
- count of truth-valid, obsolete, and unclassified units removed;
- source-construct validity and native-mapping coverage;
- extraction hallucination and no-unit rates;
- latency and operational-failure rates.

Coverage denominators are always the full frozen 157-case pool and are also
reported separately for ConvoMem and LongMemEval. Outcome denominators are
never substituted for coverage denominators.

## Statistical analysis

The confirmatory family contains four tests:

- answer-accuracy contrast for Graphiti;
- valid-sibling-retention contrast for Graphiti;
- answer-accuracy contrast for MemMachine; and
- valid-sibling-retention contrast for MemMachine.

Each contrast uses paired cases. Binary answer accuracy uses a two-sided exact
McNemar test. Fractional sibling retention uses a two-sided paired permutation
test with 100,000 deterministic sign flips or exhaustive enumeration when
possible. Holm correction controls the four-test family at 0.05.

Effect estimates receive paired case-bootstrap 95% confidence intervals with
10,000 resamples and seed `20260924`. Statistical significance without an
absolute effect of at least 0.10 is not called materially important. Effects
below 0.10 may still be reported descriptively.

An inferential system-specific contrast requires at least 30 eligible paired
cases, including at least 10 from each source. Otherwise it is reported with
effect estimates and intervals as underpowered/descriptive, without a
confirmatory p-value. No sample-size-driven source or system replacement is
allowed.

## Missingness and failures

- Source-invalid cases remain in coverage tables and are excluded from
  system-effect estimands.
- No native old unit, ambiguous unit mapping, or unmatched support is a mapping
  failure, not a deletion failure; it remains in coverage tables.
- A deletion API failure after a valid mapping is an intervention failure and
  scores as failure for target removal; answer and retention outcomes are
  reported missing with the reason.
- A restored-baseline mismatch or inability to address frozen IDs through a
  fresh native API session invalidates that system condition. Answer and
  retention fields are retained as explicit null/missing values; mapping
  eligibility and full-pool coverage are unchanged.
- Retrieval failure after successful deletion is retained as a system failure,
  not retried selectively.
- Decoder transport failure receives one identical retry for every condition;
  persistent failure is missing, never manually scored.
- No complete case is removed as an outlier.

## Stopping rule and multiplicity boundary

Run every frozen candidate once per eligible system condition. Stop only after
all cases complete or reach a prespecified operational timeout of 30 minutes
per ingestion episode, 10 minutes per deletion, 10 minutes per retrieval, and
10 minutes per decoder call. Hardware/runtime interruption permits restoration
from the last pre-outcome checkpoint but no model or parameter change.

Source agreement, coverage, extraction quality, secondary outcomes, source
strata, and cross-system comparisons are descriptive/exploratory and are not
added to the four-test confirmatory family.

## Interpretation gate

A result substantially weakens the deployment-ontology concern only if:

1. both systems meet the minimum inferential sample requirement;
2. the direction of both primary effects agrees across systems;
3. at least one primary effect is materially important in each system; and
4. coverage and extraction-error rates are disclosed prominently.

Failure of this gate, including null or reversed effects, is retained and the
paper's construct-dependence limitation is not relaxed.
