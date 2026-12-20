# Prospective native-ontology results

**Status:** complete, frozen, and retained regardless of direction  
**Outcome freeze:** 2026-09-27  
**Contrast:** native narrow deletion minus native coarse deletion

## Coverage

The frozen pool contains 157 cases: 120 ConvoMem and 37 LongMemEval. Blinded
source annotation accepted 140 as genuine changes. Blinded native-unit mapping
made 56 cases primary-eligible for Graphiti and 56 for MemMachine.

- Graphiti: 56 ConvoMem, 0 LongMemEval.
- MemMachine: 45 ConvoMem, 11 LongMemEval.
- System overlap: 28 cases.

The equal totals are coincidental; the systems cover different cases.

### Extraction and mapping quality

Coverage is selective. Each system is eligible on 56/157 frozen candidates
(35.7%). MemMachine extraction produced at least one adjudicated hallucinated
unit in 119/140 source-valid cases (549 units), including 44/56 eligible cases
(177 units). Graphiti had hallucinated units in 2/140 source-valid cases
(6 units), including 1/56 eligible cases (5 units).

Mapping-status agreement was strong for Graphiti (raw 0.893,
\(\kappa=0.838\)) and lower for MemMachine (raw 0.807,
\(\kappa=0.639\)). MemMachine set agreement was particularly weak for old
episodes (F1 0.298) and valid siblings (F1 0.449), which is why a third blinded
pass adjudicated disagreements. These are model annotations, not human
annotations.

## Graphiti: retained operational failure

Graphiti did not produce a valid intervention estimate. After restoring the
frozen FalkorDB image, a fresh MCP session reproduced exactly 0/56 eligible
manifests through the native `get_episodes` and `search_memory_facts` APIs.
Fifty-four cases returned no episodes or facts; two returned partial,
nonmatching inventories. Direct database inspection showed that records still
existed, so this is an addressability/restart failure rather than evidence that
the records vanished.

The preregistered baseline gate therefore invalidated both Graphiti
conditions. We did not bypass the native API, re-ingest cases, remap IDs, or
retry until success. All 56 mapping-eligible rows remain in the outcome file
with explicit missing operational outcomes.

## MemMachine: complete paired result

Both restored MemMachine conditions exactly matched the frozen manifests
before intervention. All 56 paired cases completed.

### Confirmatory system-conditional outcomes

- **Answer accuracy:** narrow 23/56 (41.1%) versus coarse 14/56 (25.0%);
  difference +16.1 percentage points, paired-bootstrap 95% CI
  [+7.1, +26.8], exact McNemar raw \(p=0.003906\), fixed-family Holm
  \(p=0.015625\). Six ConvoMem conversations contribute two cases each, so
  case independence is imperfect. A post-outcome conversation-cluster
  sensitivity over 50 clusters remains favorable (cluster sign-flip
  \(p=0.0078125\); cluster bootstrap 95% CI [+6.6, +27.3]) but is not part of
  the confirmatory family.
- **Valid-sibling retention:** 100% under both conditions. The preregistered
  case-level analysis includes all 56 pairs, assigning retention 1 to an empty
  sibling set. Only 41 cases are informative about collateral; they contain
  110 annotated valid sibling units, and none was removed. Difference 0.0,
  paired-permutation \(p=1.0\). The degenerate bootstrap interval [0.0, 0.0]
  describes this selected mapped sample and is not an equivalence bound or
  evidence that collateral is absent in the deployment population.

Source-stratified estimates are descriptive. ConvoMem current-answer accuracy
was 19/45 (42.2%) narrow versus 11/45 (24.4%) coarse, a +17.8-point
difference; 32 cases contained 67 siblings. LongMemEval was 4/11 (36.4%)
versus 3/11 (27.3%), a +9.1-point difference; 9 cases contained 43 siblings.
All 110 siblings were retained in both arms.

### Descriptive mechanism outcomes

- Narrow semantic-feature deletion removed every mapped old feature (56/56
  cases; 69 old feature IDs in total), left all annotated truth-valid units
  intact, and returned a stale old feature in top-5 retrieval for 0/56 cases.
- Coarse episodic deletion removed the 56 mapped source episodes but removed
  none of the consolidated old semantic features (0/56 target-removal
  success). A stale old feature remained in top-5 retrieval for 43/56 cases
  (76.8%).
- Where a mapped current feature existed, it remained stored in both
  conditions (44/44).
- Decoder classes were:
  - narrow: 23 current, 1 stale, 19 abstention, 13 other;
  - coarse: 14 current, 15 stale, 15 abstention, 12 other.

## Interpretation

The preregistered deployment-relevance gate fails because Graphiti has no valid
paired intervention estimate. MemMachine meets the prespecified minimum
sample and source-count thresholds for a multi-source
estimate, but its result does **not** reproduce the synthetic benchmark's
coarse-collateral mechanism: episodic deletion preserved every annotated valid
sibling. Instead, it exposes a different native-grain failure. Deleting a
source episode does not propagate to semantic features consolidated from that
episode, so stale derived memory survives.

This result strengthens the narrower claim that deletion-unit and dependency
semantics materially affect forgetting. It does not establish that deployed
coarse groups generally cause collateral deletion, and it does not eliminate
the paper's construct-dependence limitation.
