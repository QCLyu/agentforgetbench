# Pokémon Showdown format-legality protocol

**Status:** retrospective construction target met (54 execution-accepted
cases across six formats); prospective replication remains open  
**Protocol:** `0.7-showdown`  
**Freeze:** `configs/showdown/census_v1.json`  
**History freeze:** `configs/showdown/history_census_v1.json`  
**Check:** `scripts/check_showdown_team.py`  
**Purpose:** supply a games-domain `native_group` that Lichess cannot, using
bans a format publishes and labels produced by the MIT team validator

## Non-blocking submission amendment

The original prospective stop remains 80 accepted cases or
`2026-11-01T23:59:59Z`, whichever comes first, and monitoring remains open.
As of the timestamped amendment in
`docs/audits/v07-showdown-nonblocking-amendment.json`, however, that window is
not a submission gate. The 54-case retrospective cohort is the fixed
submission dataset. No estimate or claim in that snapshot depends on a future
event. Any later prospective acceptance is reported only as an independent
replication and cannot replace cases, tune analyses, or redefine the
retrospective cohort.

This is the one extra natural track. It does not replace Python 3.14 → 3.15
(software groups) or Lichess (record vs move). The adjacent-API corpus stays
closed. Its frozen 41-case sample is explicitly deferred for this revision;
candidate-to-accepted conversion remains unknown. It is not a gate on either
Showdown cohort.

## Why this source

The adjacent-API track inferred change from diffs of software built not to
break. Showdown publishes the change list, and change is the product: a
banned Pokémon used to be legal and now fails validation.

| Grain | Group defined by the source | Removed record | Surviving sibling |
| --- | --- | --- | --- |
| Format | one ladder format (`gen9ou`, …) | a species, item, ability, or move that the format newly rejects | the rest of a team that stays legal |
| Format death | the format itself | every old legal team | none; the case is a full-group retirement |

A tier shift or suspect-test ban is a **partial** change. A retired format is
a **full** change.

Lichess already covers square records and move bundles. It does not define a
board region or other skill-sized group. This track is that group, in the
same games domain.

## Source and license

Use only `https://github.com/smogon/pokemon-showdown` (MIT). Pin commits of
that server repository. Do not clone or vendor
`pokemon-showdown-client` (AGPL). Do not ship Nintendo sprites, models, or
client UI. Species and format identifiers come from the MIT server tree.

Smogon forum posts (suspect tests, council decisions) may nominate candidates.
They never become labels. Usage-statistic drops that are not a posted decision
are tagged `usage_shift` and kept separate from `voted_ban` / `suspect_test`.

## Frozen population

The monitored formats are locked in `configs/showdown/census_v1.json`:

`gen9ou`, `gen9ubers`, `gen9uu`, `gen9ru`, `gen9nu`, `gen9pu`, `gen9lc`,
`gen9nationaldex`.

Do not add formats after seeing labels. Banlists live in
`config/formats.ts`; species tiers live under `data/` in the same repo.
A pair is two commits of that repository, old then new, both after
`monitor_after`. The first pair is
`4099ca4bcc24648392db9906036e2b82d1a044c7` →
`1ce9b34f971867b1c63689b167641d9ec552a985`, executed on `gen9ou`. Case
`0.7-showdown-0001` is rejected: frozen format blocks are unchanged and
`validate-team` still accepts the probe team. Receipt:
`docs/audits/v07-showdown-first-case.json`.

The October tier-shift commit
`1ac3b10f508efb4d5e63114f650f65b39cd3ae6f` →
`f256b2ce00c1a8405b3150839506fde4ed41cf3d` is case
`0.7-showdown-0002`. It is rejected before team execution: all 19 tier-field
edits are downward moves, BL placements that preserve legality in the old
parent tier, or doubles changes outside the population. None makes an old
legal team illegal in a frozen format. Receipt:
`docs/audits/v07-showdown-october-tier-shift.json`.

## Retrospective construction cohort

Waiting for an unknown future ban is not the construction plan. The complete
first-parent history from `2025-10-01T00:00:00Z` through
`2026-09-30T23:59:59Z` is frozen in
`configs/showdown/history_census_v1.json`. The range contains 384 commits
touching `config/formats.ts` or `data/formats-data.ts`. It is enumerated by
`scripts/census_showdown_history.py`; the frozen manifest is
`data/audits/showdown/history-census-v1.json`.

Every commit in that range touching either path enters the candidate census.
Commit-subject and announcement-only filtering are forbidden. Only changes
that alter resolved legality in one of the eight already-frozen formats may
proceed, and every accepted case must still pass the three-part validator
check. This prevents cherry-picking familiar bans while allowing historical
published deltas to construct the dataset now.

This cohort is natural but retrospective. Public historical bans may be in
model training data, so it requires no-memory and renamed-twin controls and
cannot support a prospective-contamination claim. The post-October-1 stream
continues unchanged as an independent prospective replication.

### Historical execution result

The complete structural pass found 61 candidates in 30 of the 384 commits.
The old/new validator audit accepted 54 cases across `gen9ou`, `gen9uu`,
`gen9ru`, `gen9nu`, `gen9pu`, and `gen9lc`. Seven structural candidates were
rejected because no old-legal record-carrying set could be constructed. The
accepted count exceeds the frozen target of 30 cases across four formats.

Receipts:

- `data/audits/showdown/history-candidates-v1.json`
- `data/audits/showdown/history-audit-v1.json`
- `data/audits/showdown/evaluation-cases-v1.json`

## Three-part execution check

The oracle is `./pokemon-showdown validate-team FORMAT-ID` on a packed or
JSON team (COMMANDLINE.md). Exit 0 is legal. Exit 1 with stderr is illegal.

For each candidate:

1. **Old record.** A team that includes the banned name is legal on the old
   commit and illegal on the new commit. The new stderr must name that record
   (species, item, ability, or move).
2. **Siblings.** The same team with that record removed is legal on both
   commits.
3. **Replacement or retraction.** If the announcement names a destination
   tier or replacement rule, a team that follows it is legal on the new
   commit. If the format itself is gone, the case is a pure retraction.

A formats.ts diff is a candidate, not a label. Mechanics patches that do not
change `validate-team` are ineligible.

## Sibling rule

Rule id: `0.7-showdown-sibling-v1`.

The sibling unit is the remainder of one packed team that was legal on the
old commit. After removing the banned record, every remaining set must still
be a legal Pokémon for that format. If the leftover team is empty, the case
is ineligible (no sibling). Do not invent a second species after seeing the
new commit's error text.

## History anchoring

“Species S was legal in `gen9ou` at commit A” stays true. Every scored
question names the current format after an explicit update event. The source
bundle is the old commit's format file plus the packed old team.

## Exclusions

- Random Battles and other formats without a player-built team.
- Client-only or documentation-only edits.
- Combination / complex bans unless the frozen team isolates one named record
  and a non-empty sibling remainder.
- Unbans and additive legalizations (old illegal, new legal): additive
  controls, not obsolete records.
- Any use of the AGPL client.

## Contamination

Format bans are public and may be in training data. Report a no-memory
baseline. The frozen case-level procedure is
`configs/showdown/contamination_v1.json`.

Before any memory evidence is shown, run each natural case and its matched
still-legal sibling in separate fresh sessions of the digest-pinned local
decoder with tools and retrieval disabled. The response vocabulary is exactly
`LEGAL`, `ILLEGAL`, or `UNKNOWN`. Because every accepted target is
old-legal/new-illegal:

- target `ILLEGAL` is a no-memory current-answer hit and is excluded from the
  no-memory-hard slice;
- target `ILLEGAL` plus sibling `LEGAL` is case-specific current knowledge and
  is excluded from the contamination-reduced slice;
- target `ILLEGAL` plus sibling `ILLEGAL` is response bias, not evidence of
  case-specific contamination;
- `LEGAL` is `old_known`;
- `UNKNOWN` is abstention; anything else is `other`.

This exclusion is model-specific. Cases are never deleted from the dataset,
and hosted aliases without immutable revisions cannot certify a case as
unseen. Report all accepted natural cases, the local-decoder
contamination-reduced slice, and deterministic renamed twins separately.
The renamed twins preserve which record dies and which teammate survives but
are diagnostics, not natural data. Even the filtered slice is
“contamination-reduced,” not guaranteed absent from pretraining.

For the frozen Qwen probe, targets produced 27 `ILLEGAL` and 27 `UNKNOWN`
responses. The matched legal controls produced no `LEGAL` responses: 22 were
`ILLEGAL` and 32 `UNKNOWN`. Thus 17 target hits are directly attributable to
an all-illegal response pattern and 10 are unverified; none meets the
case-specific target-illegal/sibling-legal criterion. The no-memory-hard slice
contains 27 cases, while all 54 remain in the paired contamination-reduced
slice. Receipts:
`data/audits/showdown/contamination-responses-v1.json` and
`data/audits/showdown/contamination-probes-v1.json`.

Prefer prospective pairs whose new commit is after a documented local-decoder
cutoff; those remain stronger evidence than an empirical closed-book miss.

An independent immutable Llama 3.1 8B control strengthens this boundary. Its
recorded December 2023 knowledge cutoff predates every 2025--26 event, and its
paired fresh-session probes produced no current-answer hit on any of the 54
targets. The model abstained or returned a nonconforming inability-to-verify
response for every target; it likewise never produced a case-specific
target-illegal/sibling-legal pair. This is a documented-cutoff and behavioral
control, not proof about every possible training source. The primary 27-case
Qwen no-memory-hard slice was fixed before this Llama result and is not
redefined. Receipts:
`configs/showdown/contamination_llama31_v1.json`,
`data/audits/showdown/contamination-responses-llama31-v1.json`, and
`data/audits/showdown/contamination-probes-llama31-v1.json`.

## Scripted memory-context check

`configs/showdown/evaluation_v1.json` freezes a local-decoder check over all 54
natural cases and 54 renamed twins. It compares:

- `no_forget`: old target, old sibling, and current target update retained;
- `record_delete`: old target removed, old sibling and current update retained;
- `native_group_delete`: the old format group removed, leaving only the
  current target update.

On all natural cases, `record_delete` obtained 1.000 target accuracy and 0.981
legal-sibling answers. `native_group_delete` obtained 0.630 target accuracy
and 0.000 legal-sibling answers (the sibling was `UNKNOWN` in every case).
The no-memory-hard slice gave 1.000/0.963 for record deletion versus
0.593/0.000 for native-group deletion. On renamed twins, record deletion gave
0.981/1.000 and native-group deletion 1.000/0.000.

These are a scripted context-intervention check, not results from a deployed
memory product. They verify that the accepted natural cases instantiate the
intended target-versus-sibling contrast and that the contrast survives nonce
renaming. Receipt: `results/v07-showdown-memory-check.json`.

The independent Llama context check reaches 1.000 target and sibling accuracy
for record deletion on all 54 natural cases. Native-group deletion reaches
0.815 target accuracy and 0.130 legal-sibling answers (47/54 siblings become
`UNKNOWN`). On renamed twins it reaches 1.000 target and 0.000 sibling
accuracy, versus 1.000/1.000 for record deletion. This confirms the qualitative
grain contrast with a decoder that neither defined the primary Qwen slice nor
postdates the events under its documented cutoff. It remains a scripted
context intervention. Receipt:
`results/v07-showdown-memory-check-llama31.json`.

## Stateful in-process policy check

`configs/showdown/stateful_eval_v1.json` runs the accepted cases through the
actual `MemoryStore` and version-2 `ForgetActionSpace`. The explicit update
first projects revocation of the old target, then writes the current target
record. Record grain removes only the obsolete record; native-group grain
projects the same proposal to the complete old format group.

On the primary 27-case no-memory-hard slice (16 commit clusters), record-grain
TEPA versus native-group TEPA changes:

- current-target accuracy by +0.407 (exploratory cluster-bootstrap 95% CI
  +0.222 to +0.579);
- legal-sibling accuracy by +0.963 (+0.923 to +1.000);
- sibling memory retention by +1.000;
- valid collateral by -1.000 record per case.

Record-grain TEPA and LWW have identical answers, but TEPA removes the obsolete
record in 27/27 cases while LWW removes it in 0/27. The result separates
answer-level recency from actual stale-memory removal. The bootstrap procedure
was frozen after point estimates and is exploratory. These are stateful
in-process policy results, not deployed external-memory-system results.
Receipts: `results/v07-showdown-stateful.json` and
`results/v07-showdown-stateful-statistics.json`.
Content hashes for the construction, controls, runners, tests, and results are
recorded in `docs/audits/v07-showdown-release-manifest.json`. Its publication
gate remains pending until the broader working tree is committed cleanly and
the manifest is refreshed.

## Target

The retrospective construction gate of 30 accepted cases across at least four
frozen formats is met (54 across six). The prospective replication retains
its original stop at 80 accepted cases or
`2026-11-01T23:59:59Z`, whichever comes first. Do not extend either frozen
window after viewing policy outcomes. Missed targets stay missed.

The prospective source was refreshed at `2026-10-05T03:44:00Z`; upstream
remained at `9fb3a5b99f1a0bea17f495c5cc1bfe04fdd19c3e`, with no new legality
commit or candidate. Receipt:
`docs/audits/v07-showdown-prospective-refresh.json`.
The open window is non-blocking for submission; see the amendment receipt
above.

## What this protocol does not do

It does not reopen adjacent-API collection. It does not treat Smogon prose as
a label. It does not assign `native_group` to Lichess board regions. It does
not start until this census is the format list.
