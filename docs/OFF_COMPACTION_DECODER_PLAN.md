# Open Food Facts compaction: decoder arm analysis plan

**Status:** frozen before any compaction-condition answer was generated. The
freeze record (`results/v09-off-compaction/freeze.json`) pins this file, the
compaction decoder requests, and the v1 Open Food Facts freeze record by
SHA-256, and the runner refuses a final run if any of them changes.

**Motivation, stated plainly:** this arm was designed after the memory-state
compaction results were seen (Appendix, "Compaction (exploratory)"). It is
exploratory and descriptive. Nothing in it is confirmatory.

## Question

When older memory has been compacted into summaries, what does each way of
handling a stale record inside a summary cost at the answer level?

## Data and memory

- Cases: the 750 included Open Food Facts cases from the frozen v1 sample,
  replayed per owning account in revision order, exactly as in the main run.
- Compaction: the existing deterministic, extractive compactor. Whenever an
  account's store holds more than 24 unsummarized records (`threshold=24`),
  the 12 oldest (`span=12`) are replaced by one summary that restates all of
  their assertions. The compactor is lossless, so a rewrite that drops one
  assertion cannot lose anything else; this is a property of the simulation,
  not of model-written summaries.
- Grain: atom. The proposal is every newly obsolete record, as in the main run.

## Conditions

For each case, three compaction conditions:

1. `refuse`: a proposal that names a compacted record is not executed, so the
   stale assertion stays inside its summary;
2. `expand`: the executor deletes every summary that asserts a proposed
   record, together with that summary's still-valid assertions;
3. `rewrite`: each such summary is replaced by one that omits only the
   proposed records.

The no-compaction reference is the frozen main-run atom condition for the
same cases, probes, and decoder. It comes from a different request file, so
comparisons with it are descriptive only.

## Probes and decoders

- Probes: target, still-valid sibling, and bystander, with the same questions,
  prompt template, retrieval (BM25 top 5), and answer classes as the main run.
- Decoders: local Qwen3.5 9B (pinned by model digest) first. GLM-5.3 Flash and
  Muse Spark 1.3 run only after the hosted cost is approved, with the same
  settings as the main run: fresh session per request, temperature 0, tools off.

## Outcomes and contrasts

Primary outcome: current-answer rate, per probe, per editor group, per decoder.
Secondary: old-answer rate on target probes; abstention rate.

Three planned contrasts, each a paired difference over the same cases:

1. target current-answer rate, `rewrite` minus `refuse`
   (what leaving the stale assertion in the summary costs);
2. sibling current-answer rate, `rewrite` minus `expand`
   (what deleting the whole summary costs);
3. bystander current-answer rate, `rewrite` minus `expand`.

Intervals: 10,000-draw bootstrap resampling owning accounts (seed 20261018),
reported with the naive interval beside it, as in the main run. No p-values are
treated as tests.

Sensitivity: every result is repeated without the cases whose forced
closed-book guess equaled the new value, using the frozen v1 forced-probe files.

## Separate memory-state sweep

A decoder-free sweep over `threshold` in {12, 24, 48} and `span` in {6, 12, 24}
reports, for each setting, the share of targets still addressable as their own
record and sibling and bystander retention under `expand`. It is CPU only and
descriptive.

## What will not be claimed

- Nothing about summaries written by a model or by a deployed agent.
- Nothing about other sources: this is one catalog.
- No ranking of decoders.
