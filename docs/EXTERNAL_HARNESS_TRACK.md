# External agent-harness evaluation track

**Status:** 21 cells frozen; all cells require a canary rerun against the
current exact config before panel promotion; no benchmark outcomes inspected
**Protocol:** `0.7-external`, separate from frozen v0.6
**Purpose:** test complete contemporary agent-memory stacks while preserving the
controlled v0.6 policies as calibration baselines

## Component taxonomy

The candidate names do not occupy the same experimental axis:

- **Agent hosts:** Hermes, OpenClaw, and OpenCode.
- **Memory systems:** each host's native memory, MemU, and OpenViking.
- **Answer models:** Qwen, GLM, or another model selected independently of the
  host and memory system.

Rows therefore record `host_id`, `memory_system_id`, and exact model identity
separately. External systems are never registered as `ForgettingPolicy`
implementations and never inherit ForgetBench's oracle or action space.

## Frozen matrix

`configs/external_harness/canary_v1.json` is the machine-readable authority
for exactly 21 cells. The 18 primary cells are the Cartesian product
Hermes/OpenClaw × native/MemU/OpenViking ×
GLM-5.3-Flash/Muse Spark 1.3/Qwen 3.5 9B. The three exploratory cells are
OpenCode × OpenViking × those same three models. OpenCode is a host, not an
answer model or a directly comparable memory system.

The exact hosted IDs are `glm-5.3-flash` and `muse-spark-1.3`; registry
metadata and first-observed creation dates are archived before collection.
Local `qwen3.5:9b` is a pinned reproducibility anchor within the primary
matrix. Hosted rows are not described as contamination-controlled
unless the evaluated game traces postdate a frozen model version and the
provider supplies sufficient version-stability evidence.

## Evaluation lanes

### Synthetic operational canary

Each deployment receives an unrelated control, an old fact, and a later
correction through its normal capture path. The canary verifies:

- isolated reset and repeatability;
- whether the system actually writes memory;
- whether update, supersession, compaction, or deletion events are inspectable;
- native search and top-five retrieval when exposed;
- current answer, stale answer, abstention, or other error;
- complete software, configuration, and model provenance.

A failed canary is retained as an operational failure. It is not patched into a
different memory contract after benchmark outcomes are viewed.
An agent's statement that it remembered something is not capture evidence.
Canary promotion additionally requires a nonempty complete native snapshot, a
native search receipt, or write receipts that explicitly attest a state change.

### Audited conversational panel

Systems passing the canary receive the frozen LongMemEval knowledge-update
cases through native session boundaries. Benchmark aliases and obsolete labels
are withheld from capture, retrieval, and answering and joined only for
scoring.

Primary descriptive readouts are:

- current-answer accuracy;
- old-answer assertion;
- abstention;
- stale and current evidence in native top-five retrieval, when inspectable;
- valid-sibling retention, when native units can be enumerated;
- token use, latency, and native memory-operation counts.

The track does not report ForgetBench token, episode, or skill deletion metrics
unless a separate blinded native-unit mapping has been frozen.

## Synthetic canary status

The first isolated native-memory canaries are complete. With
`glm-5.3-flash`, both Hermes and OpenClaw removed the old destination from
their `MEMORY.md`, retained the unrelated control, and answered both
cross-session questions correctly. Hermes emitted a native `replace` event;
OpenClaw exposed an auditable in-place `edit`. The pinned local `qwen3.5:9b`
anchor did not invoke Hermes's enabled memory tool and created no native unit,
so that row is retained as an operational failure rather than credited from
the assistant's claim that it remembered. Machine-readable rows are under
`results/v07-external-canaries/`.

That failure reason did not distinguish a model capability limit from a
host-integration defect, which decides whether the anchor can ever produce an
external row at all. A direct endpoint probe settles it: the anchor advertises
`tools` and emits well-formed `write_memory` calls in 15/15 trials, including
under a neutral system prompt that does not ask it to use the tool. The defect
is therefore host-side. The failing row stays as recorded. The probe, its trial
counts, and the reconciliation between the pinned weights-blob digest and the
tag id reported by `ollama list` are in
`docs/audits/v07-anchor-tool-call-probe.json`.

A host-integrated follow-up on the pinned Hermes revision then located two
adapter defects and cleared the three hypotheses above. Tool exposure was read
from a logging proxy on the inference endpoint rather than from the assistant,
whose self-reported tool list was inconsistent across runs and is not evidence;
the proxy shows `tools=["memory"]` on every request, so registration was never
the problem. First, the adapter never forwarded `base_url`, and Hermes aborts in
55 ms rather than walk its fallback ladder to OpenRouter, so the anchor never
reached inference; `HermesNativeAdapter.reset()` now writes
`$HERMES_HOME/config.yaml` and records its hash on the reset receipt. Second,
with everything else held identical, the agent-writable workspace decides the
outcome: inside the ForgetBench checkout the assistant declines to store
"fictional test-world" state because it reads the directory as a benchmark
repository (0/2 runs wrote memory), while outside it the same prompt writes
memory every time (2/2). `--ignore-rules` does not suppress this and the
repository carries no `AGENTS.md`. This establishes workspace-context
contamination, not an internal Hermes "project detection" mechanism.
The original runner required state under `.audit_tmp`; the frozen
`hermes_anchor_canary_v2.json` instead requires an absolute, non-symlinked
runtime root outside the repository and hashes that location policy and
relative layout. The machine-local absolute prefix is operational metadata and
is not hashed. Two post-diagnostic clean-SHA repeats both reached the model,
stored the control and current route, and answered both fresh-session questions
correctly, but both complete native snapshots also retained a separately active
old Glass Gallery route. Explicit historical negation inside the current unit
was allowed; the failure is the independent stale unit. The anchor therefore
remains an operational failure and is not promoted to a benchmark panel. The
original row is unchanged; final rows, gate provenance, and content-addressed
receipts are recorded in `docs/audits/v07-hermes-anchor-v2.json`.

The archived Hermes--MemU canary is historical manual evidence only. Review of
the adapter found that it wrote source event text into a directory shaped like
an OpenClaw session after Hermes acknowledged the event. That is not native
Hermes capture. The current adapter instead names and records an
`adapter_mediated_bridge`, stores a separate hash of the Hermes transcript,
sets `native_hermes_capture=false`, and uses integration revision
`adapter-mediated-hermes-transcript-to-memu-v1`. This is an explicit conversion
into the stable MemU 0.10 session importer, not a native Hermes-memory claim.
The archived run does not match this integration revision/config and cannot
clear the current gate; a rerun is required.

The same stable MemU bridge also passes through the pinned OpenClaw host with
`glm-5.3-flash`. OpenClaw captured all three source sessions through its normal
agent path; MemU produced a complete native file snapshot and search receipt;
and fresh sessions answered the current and unrelated-control questions
correctly. The content-addressed raw receipts are under
`data/audits/external_harness_receipts/openclaw-memu-glm-5.3-flash-canary/`.
This first row was run from a dirty development tree. Its clean-SHA repeat did
not retain Cedar Locker: the complete native snapshot contained only the
updated Amber Harbor route, native control retrieval returned that unrelated
route, and the decoder answered that the control location was unknown. The
earlier pass is therefore not promoted; OpenClaw--MemU is retained as an
operational repeatability failure.

These are synthetic integration checks, not benchmark results, and are not
included in the v0.6 statistical family.

OpenViking 0.4.21 also passed a direct memory-layer smoke: its native diff
added the current Copper Workshop entity, updated Amber Harbor, and removed the
obsolete inbound relation from Glass Gallery. No host agent or answer query was
exercised, so this is component evidence only
(`docs/audits/v07-openviking-direct-smoke.json`).

The pinned OpenClaw Gateway and official OpenViking context-engine plugin now
pass the complete canary as well. All three observations entered through fresh
host sessions; OpenViking exposed a nonempty complete filesystem snapshot and
native search response; and fresh host sessions answered both Copper Workshop
and Cedar Locker correctly. An attempted shortcut through OpenClaw's isolated
`agent exec` was correctly retained as an operational failure because that
mode degraded third-party context engines to discovery-only. The accepted
integration uses the supported Gateway runtime. Its content-addressed receipts
are under
`data/audits/external_harness_receipts/openclaw-openviking-glm-5.3-flash-canary/`.
The row passed again from clean commit
`e5c36aca13babf19811c7e13911513b4d75ed91f`; clean receipts are under the
corresponding `-clean-e5c36ac` archive. Hermes native also passed from that
clean commit. The three repeat outcomes and disposition are frozen in
`docs/audits/v07-external-clean-repeat.json`.

The first agent-driven MemU bridge smoke is unusable. The shared temporary
workspace disappeared during or immediately after the run, taking its raw
receipts and a concurrent incremental Graphiti manifest with it. The Graphiti
database survived and its manifest is being regenerated from the frozen source
packet. The cause is unproven, no benchmark result is claimed, and the event is
retained in
`docs/audits/v07-memu-isolation-failure.json`. All retries use per-deployment
top-level roots and no agent terminal access.

## Isolation and provenance

Every row must include:

- pinned host and memory-system revisions;
- container or package digest;
- model and embedding identifiers plus immutable digests;
- configuration and prompt hashes;
- a fresh profile, workspace, account, and persistent volume;
- raw operation receipts or content-addressed paths to them;
- clean repository SHA for promoted rows.

Installations, runtime state, and agent-writable workspaces use separate roots.
The evaluated agent receives write access only to its own workspace and native
memory path; source checkouts, other deployments, raw receipts, and sibling
state roots are read-only or outside that writable ancestor. A canary that
modifies a sibling deployment or shared installation root is an operational
failure, even if its answer is correct.

The row contract is
`configs/external_harness/row_v1.schema.json`; the Python adapter boundary is
`forgetbench/adapters/external_harness.py`.

The reproducible runner now implements Hermes native memory, the stable MemU
bridge under OpenClaw, the explicitly adapter-mediated Hermes-to-MemU bridge,
and host-integrated OpenViking.
`scripts/run_external_harness_canary.py` resolves the pinned deployment and
model, creates the protocol-specified isolated root, runs the shared canary,
retains operational failures, finalizes the result into the row contract, and
can archive its receipts content-addressably. The implementation lives in
`forgetbench/adapters/hermes_native.py`,
`forgetbench/adapters/openclaw_memu.py`,
`forgetbench/adapters/openviking_host.py`,
`forgetbench/adapters/external_harness_factory.py`, and
`forgetbench/harness/external_harness_{config,row}.py`. Unsupported matrix rows
fail explicitly rather than silently falling back to a different memory
contract.

OpenCode--OpenViking is enabled only with an explicit audited host command.
Its isolated home is supplied through `OPENCODE_HOME`; it does not receive
`OPENCLAW_HOME`, and adapter shutdown never applies OpenClaw Gateway PID
handling to OpenCode.

The deterministic readiness generator is
`scripts/generate_external_harness_status.py`; its checked artifact is
`docs/audits/v07-external-harness-readiness.json`. It covers all 21 cells and
uses `blocked_not_run` when credentials or declared runtimes are absent.
Archived evidence is credited only when its row exactly matches the frozen
config hash, host/memory identity, and model provenance. The current config
postdates the archived clean-repeat evidence, so those records remain
historical evidence and every current cell says that a gate rerun is required.

Pinned source builds are recorded in
`docs/audits/v07-external-component-build.json`: OpenClaw 2026.9.6 at
`eb377ac59e6c9fd6c7705028034812becf00271b` and OpenViking 0.4.21 at
`3fca2577520f00b7f580d85d4ac6ae42bb9ba6f1` are ready. OpenViking's direct
memory smoke remains component evidence. Its host-integrated Gateway canary
now has server, host, filesystem, search, and capture receipts; the next gate
is repetition from a clean repository SHA.

### MemU release identity

The evaluated MemU artifact is the stable PyPI distribution
`memu-cli==0.10.0`, SHA-256
`ac5f9ced127af9c95926f87fbbed4688f84dd7951666cf0ae74784363b9698b1`.
Upstream does not publish a matching git tag, so provenance records the wheel
digest and leaves `source_revision` null. The repository tag `v1.5.1` belongs
to the retired `memu-py` product and must not be used as the source identity
for this row; the current repository branch is a 0.11 beta and is likewise not
substituted for the stable wheel.

MemU's stable OpenClaw-format importer emits all memory jobs first, then all
skill jobs, followed by one resource job. The adapter-mediated Hermes path
uses that importer with its conversion clearly labeled. Factual canaries
therefore execute memory jobs `1..N` in source-session order; they do not
assume alternating memory/skill jobs. A snapshot is retained after every
memory job so old-to-current replacement is distinguishable from writing only
the final state.

### Durable receipt archive

Selected raw receipts are copied out of disposable deployment roots with
`scripts/archive_external_receipts.py`. The archive stores exact bytes under
content-addressed names, rejects symlinks and likely credential material, and
emits a deterministic manifest without local source paths or timestamps. The
verified Hermes--MemU GLM canary receipts are at
`data/audits/external_harness_receipts/hermes-memu-glm-5.3-flash-canary/`;
all nine object hashes match the hashes reported in its result row. This
archive preserves audit evidence but does not promote the synthetic canary to
a benchmark result. The OpenClaw--MemU archive is independently hash-checked
at
`data/audits/external_harness_receipts/openclaw-memu-glm-5.3-flash-canary/`.

## Promotion gates

An external row enters the paper only if:

1. its native capture and recall behavior passes the repeated canary;
2. no benchmark truth label enters the system prompt, metadata, or tools;
3. the answer model is fixed across the primary memory comparison;
4. the exact memory configuration is documented rather than left at an
   unrecorded interactive default;
5. raw answers and available native retrieval state are auditable;
6. negative and operational-failure outcomes are retained;
7. the result is reported as a descriptive system evaluation, not added to the
   v0.6 statistical family.

## Implementation order

1. Pin releases and archive licenses/configuration surfaces.
2. Implement subprocess, HTTP, or MCP adapters behind the shared contract.
3. Run two-case synthetic canaries only.
4. Freeze the clean matrix, model digest, prompts, stopping rules, and status.
5. Run the audited conversational panel.
6. Add model-sensitivity rows only after the primary results are sealed.
