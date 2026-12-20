# Prospective Lichess dynamic-world protocol

**Status:** September source, execution contract, and model canaries frozen;
the complete natural evaluation and game-clustered statistical report are
frozen at `e25ebce` and `4c9f201`
**Source:** Lichess standard rated monthly database, CC0  
**Protocol:** `0.7-lichess`  
**Primary window:** games starting at or after 2026-09-26 06:00:00 UTC in the
September 2026 archive; this lower bound follows the September 25 protocol
freeze at 2026-09-26 05:39:00 UTC

The full October 2026 archive is reserved as an optional independent
replication, subject to time and budget. It is not required for the primary
track.

**Prospective amendment (September 26, 2026):** the primary source was changed
from the full October archive to the post-freeze portion of the September
archive to reduce collection delay. This amendment was made before either
archive was available, before game selection, and before any agent outcome was
observed. The sample size, hash-ranking seed, eligibility rules, and analyses
are unchanged.

**Construct amendment (September 29, 2026):** chess is fully observed and
Markovian: if the current board, FEN, or complete move history remains in the
answer context, no long-term memory is needed. Before source availability or
outcome inspection, the evaluation contract was therefore tightened to use
fresh answer sessions with observation history available only through the
tested memory system. Current-state and no-memory controls were added below.

## Scientific role

Lichess supplies a large human-generated dynamic environment with exact state
replay. It tests natural `record` and `source_bundle` support overlap under
exact labels. It does not establish that chess requires persistent memory in a
deployment where the current board is already supplied, and it does not supply
a natural skill boundary. It will not be forced into the `native_group`
coordinate or presented as complete ecological validation.

This track is separate from the complete external-harness track:

- the controlled grain analysis projects deletion onto records or move bundles;
- the autonomous harness analysis reports each system's native capture, recall,
  and update behavior without relabeling its units.

## Frozen source and privacy rules

- Standard rated chess only.
- Exclude custom starting positions, variants, and games with title/BOT headers.
- Strip player names, ratings, site/game ID, result, opening, ECO, comments,
  variations, and future moves from released traces and model inputs.
- Derive a one-way source hash for deduplication and audit.
- Keep games only when their UTC timestamp is at or after
  `2026-09-26T06:00:00+00:00` and falls within September 2026. Boundary-day
  games without a valid UTC time are excluded.
- Disable web, search, engine, and tablebase access during evaluation.
- Use an isolated profile and memory store for every game.

The source is
`https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst`
(29,224,520,887 bytes), with official and locally verified SHA-256
`1de8eb64fed443f4be310c779e8d60a13bcfc6e3b104bcb39a018eb056edec89`.
The source and selection receipt is
`docs/audits/v07-lichess-september-freeze.json`.

## State representation

The initial board and every move are replayed with pinned
`python-chess==1.999`. A record states the current occupant of one square.
Only changed squares produce new records after a move.

- `record`: one square-occupancy assertion.
- `source_bundle`: every changed-square assertion emitted by one move.
- setup snapshot: retained for scoring but excluded from the primary
  move-bundle contrast because deleting the entire initial board would dominate
  the comparison.

When a later move changes a square, its previous latest assertion becomes
obsolete. Other assertions from the same earlier move are labeled from replay:
they may also be obsolete or may remain valid.

Example: after a pawn moves from e2 to e4, one move bundle records that e2 is
empty and e4 contains a white pawn. If the pawn later moves to e5, the e4
assertion becomes obsolete while the e2 assertion remains valid. Record
deletion can remove only e4; move-bundle deletion also removes valid e2.

## Memory-necessity and context-isolation gate

The primary answer call starts a fresh session. It contains the question and
the tested system's retrieved memory only. It must not contain FEN, a board
diagram, the complete or truncated move list, prior conversation turns, PGN
headers, the current changed-square records, or any other direct
current-state representation. Observations are delivered to the memory system
before the fresh answer session; they are not retained in the model context.

Every deployment is evaluated under three separately reported conditions:

1. **memory condition:** fresh answer session plus native retrieved memory;
2. **no-memory control:** the same fresh question with retrieval disabled;
3. **current-state oracle:** the same question with the exact current board.

The current-state oracle establishes that answer formatting and chess
vocabulary are not the bottleneck. The no-memory control estimates what the
model can infer from square and piece priors alone. Lichess is informative
about memory maintenance only if the memory condition materially exceeds the
no-memory control while remaining below or comparable to the current-state
oracle. Any deployment whose answer prompt leaks sufficient state to reconstruct
the board is invalidated rather than scored.

Because this isolation deliberately creates a memory-dependent interface,
Lichess is interpreted as a controlled natural-transition test. Claims about
real deployed memory demand must be supported by the external-stack,
Showdown, and tool-evolution tracks.

## Sampling

- Deterministic content-hash ranking with seed
  `forgetbench-lichess-v1`.
- Select 200 games from the complete eligible monthly archive.
- Require at least four eligible post-setup drift cases per game.
- Preserve the full eligible-game and case-eligible-game counts.
- Selection is independent of any agent, retrieval, deletion, or answer
  outcome.

The streaming selector is `scripts/build_lichess_trace_sample.py`. It accepts
an uncompressed PGN stream so the large archive need not be materialized twice.
The verified September pass found 14,639,470 eligible games and 14,268,367
case-eligible games. The selected 200 games contain 17,425 cases: 5,637 with
full alignment and 11,788 with partial alignment. No system or model outcome
was accessed during source verification, replay, or selection.

### Pre-outcome decoder-admission amendment

After observing only the frozen label census above, and before running any
memory, retrieval, or model outcome, decoder calls were limited to one
deterministically hash-ranked case per available `(game, alignment)` cell.
Seed `forgetbench-lichess-decoder-v1` selects 198 full-alignment and 200
partial-alignment cases (398 total). The same admitted case IDs are reused
across grains, conditions, and models. All 17,425 cases per grain remain in the
mechanistic target-removal, sibling-retention, and retrieval analyses.

No-memory and current-state controls are shared across grains because their
contexts do not depend on deletion grain. Each admitted case creates four
target-square requests: record-memory, source-bundle-memory, no-memory, and
current-state oracle. Each of the 200 admitted partial-alignment cases creates
four additional requests for the still-valid sibling with the lowest
`record_id`. This answer-level collateral probe was added after the synthetic
decoder canary showed that target prompts can be identical across grains even
when bundle deletion removes a valid sibling. The total is 2,392 requests per
model. The rule, IDs, prompts, and model matrix are frozen in
`configs/lichess/evaluation_v1.json` and
`data/audits/lichess/decoder-cases-v1.json`.

### Sequential execution

Each `(game, deployment, grain)` receives a fresh isolated memory store.
Setup and move observations are ingested in increasing ply order. At a drift
ply, all newly obsolete record IDs are proposed for explicit supersession;
the action space executes either record projection or natural move-bundle
projection. Queries at that ply occur after all same-ply updates and
supersession actions. Stores never cross game boundaries.

## Primary analyses

Stratify naturally by support alignment:

- **full alignment:** every still-active record in the selected earlier move
  bundle becomes obsolete together;
- **partial alignment:** at least one record in that bundle remains valid.

Within each stratum compare record and move-bundle deletion on:

1. target removal;
2. valid-sibling retention;
3. stale old evidence in top-five retrieval;
4. current evidence in top-five retrieval;
5. current answer, old-answer assertion, abstention, and other error;
6. observation-step recovery latency.

Report all answer metrics separately for the memory, no-memory, and
current-state-oracle conditions. Also report the memory-minus-no-memory gap;
do not pool the controls with deletion-policy rows.

Games are the resampling and clustering unit. Cases from the same game are
never treated as independent games.

## Models

Primary matched blocks:

- Z.ai model ID `glm-5.3-flash`;
- Meta Standard model ID `muse-spark-1.3`.

Pinned local `qwen3.5:9b` with recorded weight digest is the reproducibility and
contamination-controlled anchor. Muse Contributor is excluded because its
terms permit training on prompts and completions.

Every memory-system comparison holds the answer model, prompt, reasoning
effort, and decoding settings fixed. Hosted registry metadata, first-observed
creation time, raw responses, and request dates are archived. The eligible
September games postdate the GLM training-data collection window reported as
approximately no later than June 2026. Meta publishes no Muse cutoff, so Muse
rows are described as prospectively collected but not strictly
cutoff-certified.

## Pilot and stopping rule

Before accessing September outcomes, run only synthetic PGN and
system-operation canaries. The combined hosted-model pilot budget is capped at
USD 50. The natural-data run begins only after:

1. archive URL and checksum are frozen;
2. selected game IDs and derived labels are committed;
3. both hosted model IDs are returned by provider model registries;
4. every predeclared deployment has a frozen canary disposition: deployments
   that pass isolated write, session-boundary recall, reset, and applicable
   supersession gates may proceed, while failed deployments remain negative
   operational rows and do not block qualifying deployments;
5. the full-run budget is estimated and approved separately.

The deployment matrix may not be replaced or expanded after Lichess outcomes
are inspected. Operational failures and null results are retained.

### October 8 completion status

All source, registry, digest, synthetic-canary, and separately approved budget
gates passed before natural outcomes were accessed. The completed run contains
34,850 mechanistic rows and 2,392 responses from each of `glm-5.3-flash`,
`muse-spark-1.3`, and pinned local `qwen3.5:9b`. The exact-current-board oracle
scored 100% for every model and probe. Target memory accuracy exceeded the
no-memory control by 77--100 percentage points across the predeclared strata
and grains.

Both grains removed every obsolete target. In partial-alignment cases, record
deletion retained every valid sibling while move-bundle deletion retained
none. The matched answer-level record-minus-bundle sibling-accuracy effects
were 56.5 points for GLM (game-clustered 95% CI 49.5--63.5), 71.0 for Muse
(64.5--77.0), and 64.0 for Qwen (57.5--70.5). The observed hosted token usage
implies USD 1.93 at the frozen list prices, below the approved USD 16.69
ceiling. The completion and statistical receipts are
`docs/audits/v07-lichess-natural-run.json` and
`docs/audits/v07-lichess-statistics.json`.
