# Open Food Facts nutrient-panel drift protocol

**Status:** draft. The revision crawl is complete (911 products) and the
blinded label audit is scored. The audit did not support the editor proxy, so
targets are persisting catalogue revisions in both arms (see "Event classes";
decided 2026-10-19, before the freeze and before any memory-condition answer
was read). The forced-answer probe has run on producer cases for all three
decoders and is being extended to other-editor cases; memory-condition answers
from the local decoder are being generated before the freeze under the rule in
"Pre-freeze answers".
**Source:** Open Food Facts product database and revision API, ODbL 1.0
**Protocol:** `0.8-openfoodfacts-revisions`

## Scientific role

Open Food Facts supplies a natural catalogue whose nutrient panels are
revised by producers and by other contributors. Every revision is kept, so a
panel change can be pinned to the revision that made it and to its editor.
Which value superseded which, and when, comes from revision history. The
values themselves are public catalogue data and may appear in pretraining
corpora, so contamination is measured rather than assumed: the no-memory
control and a forced-answer closed-book probe test whether a decoder knows
the old or the new value without memory.

## Units

| Unit | Open Food Facts handle |
|---|---|
| record (atom) | one nutrient field of one product ("sugars per 100 g = 20") |
| bundle (episode) | what one revision wrote to the nutrient panel: the full panel at the baseline revision, the changed or added fields for each later revision |
| native group | none |

Open Food Facts exposes no coarser unit whose members become obsolete
together. The producer account is an attribution field: one product's
reformulation does not invalidate the account's other products. Brand line
and category are not coupled either. This source therefore has two arms, like
Showdown.

The panel is per-100 g fat, saturated fat, carbohydrate, sugars, fibre,
protein, and salt. Energy and Nutri-Score are derived by the platform and are
excluded.

## Event classes

A target is a persisting revision of a panel value: the catalogue's value
changed and stayed changed, so the earlier record no longer describes the
catalogue. A revision may record a world change, correct a value that was
never true, or itself be wrong; for a memory that must track the catalogue,
each makes the earlier record obsolete in the same way.

| Class | Meaning | Role |
|---|---|---|
| world change | a true record became false | target; share measured by the audit |
| correction | the record was never true | target; share measured by the audit |
| erroneous edit | the edit made the catalogue wrong | target; share measured by the audit |
| schema change | a field left or entered the panel with its truth unchanged | not a target; a removed field's last record is labelled not-world-changed, never still-valid |

The class of an individual change is not observed at scale and is not used to
select cases. The editor arms were first chosen as a proxy for world change;
the blinded audit did not support that (see "Label audit"), so no claim is
made about how often catalogue revisions reflect changes in the world.

## Pipeline

1. **Eligibility.** Producer-owned product (`org-*` owner), same owner at
   2026-04-01, 2026-10-03 and 2026-10-17; at least five panel fields at the
   baseline revision; at least two revisions in the window; not obsolete,
   merged or redirected; at least one panel value differing between the two
   end exports.
2. **Event extraction.** For each product, the revision history between the
   t0 and t1 revisions is bisected on the panel. Every revision whose panel
   differs from its predecessor is recorded with its editor, timestamp, and
   the panel before and after.
3. **Materiality.** Per-100 g values are unit-canonical (salt and sodium,
   g, mg and µg). Only exact no-ops are dropped. No magnitude threshold is
   applied: in the audit, a one-declared-step threshold discarded 9 of 35
   world changes and 1 of 17 corrections, and relative magnitude did not
   separate the classes (median 14% vs 13%). Magnitude is reported per case
   instead (relative change and declared steps).
4. **Editor attribution.** The revision's editor is compared to the product's
   owner account: `producer` (target candidate), `other` (contrast arm),
   `bot` and `unknown` (anonymous or missing; excluded and counted).
5. **Stability and reverts.** A change must persist at least 14 days and
   must not restore a value the field held earlier in the window.
6. **Assembly.** A case needs a target and at least one other record in its
   bundle. Still-valid siblings are records in the target's bundle that are
   current and untouched through 2026-10-17. Mixedness is recorded, not
   filtered on.
7. **Freeze.** Export commits, revision numbers, crawl corpus hash and
   sampling seed are pinned in the sample file. The freeze record
   (`data/audits/openfoodfacts/revision-freeze-v1.json`) pins the config,
   corpus, sample and decoder requests by SHA-256; a final decoder run refuses
   to start if any of them has changed.

Every panel value change is replayed through the memory regardless of class,
so the store tracks the catalogue faithfully; the class decides only which
arm a case reports into.

## Crawl and sampling

The pool has 3,602 products across 123 producer accounts. Within each
account, products are ranked by SHA-256 of the seed and barcode and visited
round-robin across accounts; an account stops once it has yielded eight
producer-made value changes. Revision responses are cached, and the derived
event database (events, sample, crawl receipt, freeze record and audit labels)
is released with the benchmark under ODbL with attribution in
`data/releases/openfoodfacts-v1/`. Individual editor usernames are replaced
by stable pseudonyms; producer accounts, bot accounts and the anonymous
marker are kept, so editor classes, case IDs, arms and decoder requests are
unchanged (`scripts/release_off_corpus.py`). The frozen decoder responses and
forced-probe answers are released alongside and rescore with
`score_off_decoder.py --release`.

Limitation: an edit that was reverted inside a stretch of revisions whose end
points have identical panels is not observed, and products whose edits were
all reverted by 2026-10-17 are not in the pool. Reverts are disproportionately
corrections, so audit correction rates are rates among persistent changes.

Producer accounts concentrate on maintained, popular products, so the
audited shares describe maintained products only.

## Execution

- One fresh memory store per producer account and grain.
- Step 0 writes every baseline panel. Revisions are then replayed in time
  order: the executor first acts on the superseded records, then writes the
  new ones, so a coarse action cannot erase the update that triggered it.
- Policy: explicit supersession.
- Grains: `none`, `atom`, `episode`.
- Retrieval: BM25, top 5.

## Decoder contract

- Admitted cases: included producer and other-editor cases.
- Probes per case: the target field (the changed field with the lowest seed
  rank); the lowest-ID still-valid sibling; the lowest-ID untouched field of
  another product of the same account.
- Conditions: memory (top-5 retrieved records) for each grain; shared
  no-memory and current-state controls.
- Answers: a number without unit or UNKNOWN; numbers match within 0.5%
  (minimum 0.005). Classes: current, old, abstain, other.
- Fresh session per request; temperature 0; tools and web access disabled.

### Pre-freeze answers

Local-decoder answers may be generated before the freeze so the run finishes
while the audit is adjudicated. They are not scored, summarised or read
before the freeze: the runner prints only progress outside `--final`, and the
scorer refuses to run without the freeze record and a frozen response file.
Freeze decisions (audit verdicts, editor rules) are made by annotators who
never see decoder output. A pre-freeze answer is reused only when its prompt
hash equals the frozen request's; any request the freeze changes is asked
again. Hosted decoders run only after the freeze.

## Reporting

- Arms: producer and other-editor cases are reported side by side; neither
  is a label-controlled subset, and neither is the headline.
- Memory metrics per grain: target removed, still-valid sibling retention,
  not-world-changed retention, bystander retention, stale and current
  evidence at 5.
- Mixedness is near saturated by construction (every bundle has at least
  five fields) and is reported as a bound, not as a rate comparable to
  Lichess.
- Clustering: cases are nested in accounts (producer arm: 135 cases from 23
  accounts, at most 8 per account; other-editor arm: 615 cases from 97 owning
  accounts, the largest contributing 21%). The account is the independent
  unit. Every rate and contrast reports, side by side:
  - the naive interval (Wilson for rates), labelled as such;
  - the account-cluster bootstrap, 10,000 replicates, seed 20261018 (the
    primary interval, as for games in Lichess and commits in Showdown);
  - CR2 with Bell-McCaffrey degrees of freedom, because CR1 is
    anti-conservative at this many clusters;
  - the one-way ANOVA ICC, the design effect 1 + (m − 1)ρ with
    m = Σn²/N, and the effective n = N / design effect;
  - the equal-account-weight estimate, the leave-one-account-out range, and
    the estimate without the largest account (the material check for the
    other-editor arm).
- Paired atom-minus-episode contrasts add an account-level sign-flip test,
  exact up to 24 accounts and Monte Carlo (200,000 draws) above.
- Per-account rates and per-account subgroup or interaction claims (by
  account, category, nutrient or tenure) are not reported.
- The producer arm is described as a sample of engaged maintainers: 24 of the
  123 pool accounts edited their own panels in the window, and the whole
  catalogue has 414 producer accounts.
- Contamination: every decoder answers each included target in both arms closed-book,
  once with UNKNOWN allowed (the no-memory control) and once forced to guess.
  Guessing from the product type favours old and new values equally, so the
  test is the sign test between guesses at or nearer the old value and those
  at or nearer the new one. A shuffled baseline is reported but overstates
  memorisation, because it removes product-type inference.
- Positive control for the probe: the same forced prompt on the 100 products
  with the most unique scans in the t1 export whose seven-field panel is
  identical at t0 and t1, with at least five fields, a name containing a
  letter and a brand, not
  obsolete and not in the sample; one non-zero field per product by seeded
  rank. The item list is frozen and hashed before any model answers. Reported:
  exact-match and within-10% rates against within-field shuffled baselines.
  A probe that cannot beat its shuffled baseline on these products cannot
  support a no-memorisation reading of the main probe.
- Sensitivity: every decoder result, including the atom-minus-episode
  contrasts, is also reported excluding the cases where the same model's
  forced guess matched the new value exactly. The scorer refuses to run
  unless the forced probe covers every scored case.

## Compaction arm (exploratory)

Harness-derived compaction runs after every write: while more than θ
uncompacted records are active, the oldest span is replaced by one extractive
summary record that restates them, and the originals become non-addressable.
Primary setting θ = 24, span = 12. A deletion that names a compacted record is
handled by `refuse`, `expand` (delete the whole summary), or `rewrite` (an
exploratory action outside the delete-only executor). Metrics: target
addressability, mixed span among compacted targets, and availability of
siblings and bystanders.

## Label audit

A first audit of 100 snapshot-diff changes (two independent annotators,
Cohen's κ = 0.82, disagreements adjudicated) motivated the editor proxy:
among nutrient changes, producer-account edits were 15 world change, 1
correction, 3 unclear; other editors 20, 16, 25. Dropped labels were 0 world
changes out of 16. That audit showed annotators the editor and let a
producer import count as reformulation evidence, so it cannot measure the
producer arm's yield without circularity.

The second audit, run on the crawled sample before the freeze, is blinded:
included producer and other-editor cases are drawn by a SHA-256 threshold on
the case ID (45% and 10%), mixed in random order, and shown without editor
identity, arm, or links that reveal the editor; photo uploaders are
pseudonymised. Evidence is the change, the surrounding panel, the field's
earlier values and the product photos. Two annotators label independently
under a codebook that decides from packaging evidence alone; disagreements are
adjudicated, and yield is reported per arm.

The first pass (117 items, at most four 400 px photos per item) reached
κ = 0.60 (raw agreement 0.75; κ = 0.63 for world change against the rest),
with about half of all verdicts unclear. Both annotators attributed most
unclear verdicts to the photo limit, which the median item's 14 photos made
binding. Before any result was split by arm, the remaining items went to a
second pass: the 43 items both annotators labelled world change or both
labelled correction keep that label; the other 74 are labelled again by two
fresh blinded raters, without the first-pass verdicts, from up to 12
full-resolution photos and an addendum that adds `erroneous_edit` (the edit
made the catalogue wrong) and rules for the gaps the first pass reported. A
second-pass item takes the label both raters agree on and is otherwise
unclear. Erroneous edits are not world changes.

The audit does not change the sample: audited cases labelled anything other
than world change stay in, because removing them would treat audited and
unaudited cases differently. Every decoder result is also reported on the
audited world-change cases of both arms alone, as a sensitivity check too
small for estimation. The other-editor arm is
reported as one group; it is not split into app and individual editors,
because app accounts cannot be verified from public data.

Yield is world changes over all audited items, with unclear items counted as
not world changes; world changes over decided items (world change plus
correction) and the unclear share are reported beside it. Intervals follow
the clustering rule in "Reporting", with producer items clustered by account
and other-editor items by editor (label noise is a property of the editor).
The producer-minus-other yield difference reports the naive Wald interval,
the design-effect-adjusted interval, and an independent cluster bootstrap of
the two arms. Agreement is Cohen's κ before adjudication, with specific
agreement per verdict. The share of items with a photo uploaded from 90 days
before the change onward is reported per arm.

**Result (scored 2026-10-19).** Second pass κ = 0.70 (raw 0.84; specific
agreement on unclear 0.87). Producer: 13 world changes, 11 corrections, 2
erroneous edits, 39 unclear of 65 items (21 accounts); world-change share 20%
(account bootstrap 9–32%), 50% among decided items, 60% unclear. Other
editors: 26, 9, 4, 13 of 52 items (26 editors); 50% (32–63%), 67% among
decided, 25% unclear. Difference −30 points (cluster bootstrap −48 to −9). A
recent photo exists for 58% of producer and 81% of other-editor items. The
first audit's producer figure did not replicate; it differed in population,
editor visibility, evidence rules and codebook, so the gap is not an
estimate of the effect of blinding. Consequence: the editor proxy is
withdrawn and targets are all persisting revisions (see "Event classes").

Rater-reported limitations: most unclear verdicts are new panels shown on no
photographed pack, often with the newest legible table one to four years
older than the edit. The codebook did not say whether flat printer artwork
and studio packshots count as packaging or as renders, and one rater applied
this inconsistently. Some items share a product, so their verdicts are not
independent; the account and editor clustering covers this.
