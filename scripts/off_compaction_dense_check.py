#!/usr/bin/env python3
"""Retrieval sensitivity check on Open Food Facts compaction (BM25 vs TF-IDF vs dense embeddings).

Replays the frozen 750 Open Food Facts catalog cases under uncompacted object
deletion and the three threshold-24 compaction modes (refuse, expand, rewrite),
evaluating exact assertion-level top-5 retrieval for:
  1. BM25 (k1=1.5, b=0.75) -- paper default
  2. TF-IDF cosine -- bag-of-words vector comparator
  3. nomic-embed-text (768-dim neural dense cosine via local Ollama)

Writes ``results/v09-off-compaction/retriever_sensitivity.json`` with exact
counts, account-clustered bootstrap 95% CIs, and paired refuse-vs-rewrite
retrieval hit decompositions.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentforgetbench.harness.action_space import ForgetActionSpace
from agentforgetbench.harness.compaction import CompactionConfig, Compactor, is_summary
from agentforgetbench.harness.memory import MemoryStore
from agentforgetbench.harness.openfoodfacts_runner import _memory_record, _probe_question
from agentforgetbench.harness.retriever import BM25Retriever, TfidfCosineRetriever
from agentforgetbench.metrics.clustered import cluster_bootstrap
from agentforgetbench.schema import Granularity, MemoryRecord, RecordStatus
from scripts.run_off_catalog_eval import COMPACTION, load_traces
from scripts.score_off_decoder import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v09-off-compaction" / "retriever_sensitivity.json"
MODES: tuple[str | None, ...] = (None, "refuse", "expand", "rewrite")
TOP_K = 5


def _ollama_model_digest(model: str) -> str | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as resp:
            payload = json.loads(resp.read().decode())
        for item in payload.get("models", []):
            name = str(item.get("name", ""))
            if name == model or name == f"{model}:latest":
                return str(item.get("digest"))
    except Exception:
        return None
    return None


def _embed_ollama(texts: list[str], model: str, batch_size: int = 128) -> np.ndarray:
    """Embed texts with Ollama /api/embed and return L2-normalized float32 matrix."""
    vectors: list[np.ndarray] = []
    total = len(texts)
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        body = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            payload = json.loads(resp.read().decode())
        arr = np.asarray(payload["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        vectors.append(arr / norms)
        if (start // batch_size) % 10 == 0 or start + batch_size >= total:
            print(
                f"  embedded {min(start + batch_size, total)}/{total}",
                flush=True,
            )
    return np.vstack(vectors)


def _collect_snapshots(
    traces: list[Any], names: dict[str, str], mode: str | None
) -> list[dict[str, Any]]:
    """Replay all traces for one compaction mode and snapshot each included case."""
    snapshots: list[dict[str, Any]] = []
    bm25 = BM25Retriever()
    tfidf = TfidfCosineRetriever()

    for trace in traces:
        records = {r.record_id: r for r in trace.records}
        by_ep: dict[str, list[Any]] = collections.defaultdict(list)
        for r in trace.records:
            by_ep[r.episode_id].append(r)
        episodes = sorted(trace.episodes, key=lambda e: (e.step, e.episode_id))
        cases_by_step = {c.step: c for c in trace.cases}

        store = MemoryStore()
        latest: dict[tuple[str, str], str] = {}
        compactor = (
            Compactor(
                store,
                CompactionConfig(mode=mode, **COMPACTION),  # type: ignore[arg-type]
                cluster_of=lambda r: str(r.action_skill_id),
            )
            if mode is not None
            else None
        )

        def is_current(rid: str) -> bool:
            rec = records[rid]
            return latest.get((rec.code, rec.field)) == rid

        def labeler(rec: MemoryRecord) -> str:
            if is_summary(rec):
                states = {is_current(rid) for rid in rec.content["asserted"]}
                if states == {True}:
                    return "valid"
                return "obsolete" if states == {False} else "unlabeled"
            return "valid" if is_current(rec.record_id) else "obsolete"

        def asserted_by(rid: str) -> list[str]:
            stored = store.get(rid)
            if stored is not None and is_summary(stored):
                return list(stored.content["asserted"])
            return [rid]

        action_space = ForgetActionSpace(
            store, Granularity.TOKEN, version=2, labeler=labeler
        )
        store.configure_action_space(action_space)

        for episode in episodes:
            new_records = sorted(by_ep[episode.episode_id], key=lambda r: r.record_id)
            for rec in new_records:
                latest[(rec.code, rec.field)] = rec.record_id
            case = cases_by_step.get(episode.step) if episode.step > 0 else None
            if case is not None:
                proposal = list(case.newly_obsolete_record_ids)
                if compactor is not None:
                    compactor.rewrite(proposal, episode.step)
                    proposal = compactor.resolve(proposal)
                store.propose_forget(
                    proposal,
                    policy="explicit_supersession",
                    reason=f"catalogue_update:{case.case_id}",
                )
            for rec in new_records:
                store.add(_memory_record(rec, episode.step))
            if compactor is not None:
                compactor.maybe_compact(episode.step)
            if case is None or not case.included:
                continue

            active_docs = store.active()
            doc_ids = [d.record_id for d in active_docs]
            doc_texts = [d.embedding_text for d in active_docs]
            doc_asserted = {d.record_id: asserted_by(d.record_id) for d in active_docs}
            doc_is_summary = {d.record_id: is_summary(d) for d in active_docs}
            current_ids = set(latest.values())
            target_id = latest[(case.code, case.query_field)]

            probes: dict[str, dict[str, Any]] = {
                "target": {"question": case.question, "gold_id": target_id}
            }
            if case.sibling_probe_record_id:
                sib_rec = records[case.sibling_probe_record_id]
                probes["valid_sibling"] = {
                    "question": _probe_question(sib_rec, names),
                    "gold_id": case.sibling_probe_record_id,
                }
            if case.bystander_probe_record_id:
                bys_rec = records[case.bystander_probe_record_id]
                probes["bystander"] = {
                    "question": _probe_question(bys_rec, names),
                    "gold_id": case.bystander_probe_record_id,
                }

            lexical_hits: dict[str, dict[str, list[str]]] = {}
            for rname, ret in (("bm25", bm25), ("tfidf", tfidf)):
                lexical_hits[rname] = {
                    pname: ret.retrieve(pinfo["question"], store, k=TOP_K)
                    for pname, pinfo in probes.items()
                }

            snapshots.append(
                {
                    "case_id": case.case_id,
                    "profile_id": trace.profile_id,
                    "arm": case.arm,
                    "mode": mode or "uncompacted",
                    "doc_ids": doc_ids,
                    "doc_texts": doc_texts,
                    "doc_asserted": doc_asserted,
                    "doc_is_summary": doc_is_summary,
                    "current_ids": current_ids,
                    "probes": probes,
                    "lexical_hits": lexical_hits,
                }
            )
    return snapshots


def _score_retriever(
    snapshots: list[dict[str, Any]],
    get_top_k,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Compute exact assertion-level top-5 hit rates with account-clustered CIs."""
    by_probe: dict[str, dict[str, list[float]]] = {
        "target": collections.defaultdict(list),
        "valid_sibling": collections.defaultdict(list),
        "bystander": collections.defaultdict(list),
        "stale_at_5": collections.defaultdict(list),
        "sibling_in_summary_when_hit": collections.defaultdict(list),
    }
    sibling_hit_by_case: dict[str, bool] = {}

    for snap in snapshots:
        acct = snap["profile_id"]
        doc_asserted = snap["doc_asserted"]
        current_ids = snap["current_ids"]

        for pname, pinfo in snap["probes"].items():
            top_ids = get_top_k(snap, pname)
            retrieved_assertions = {
                rid for did in top_ids for rid in doc_asserted[did]
            }
            hit = pinfo["gold_id"] in retrieved_assertions
            by_probe[pname][acct].append(1.0 if hit else 0.0)
            if pname == "target":
                stale = bool(retrieved_assertions - current_ids)
                by_probe["stale_at_5"][acct].append(1.0 if stale else 0.0)
            elif pname == "valid_sibling":
                sibling_hit_by_case[snap["case_id"]] = hit
                if hit:
                    in_sum = any(
                        snap["doc_is_summary"][did]
                        and pinfo["gold_id"] in doc_asserted[did]
                        for did in top_ids
                    )
                    by_probe["sibling_in_summary_when_hit"][acct].append(
                        1.0 if in_sum else 0.0
                    )

    summary: dict[str, Any] = {}
    for metric, grouped in by_probe.items():
        n = sum(len(v) for v in grouped.values())
        k = int(round(sum(sum(v) for v in grouped.values())))
        summary[metric] = {
            "k": k,
            "n": n,
            "rate": k / n if n else None,
            "ci95": (
                cluster_bootstrap(grouped, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
                if n
                else None
            ),
        }
    return summary, sibling_hit_by_case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    t0 = time.time()
    traces, names, _ = load_traces()
    print(f"Loaded {len(traces)} traces in {time.time() - t0:.2f}s", flush=True)

    all_snaps: dict[str, list[dict[str, Any]]] = {}
    unique_texts: set[str] = set()
    for mode in MODES:
        label = mode or "uncompacted"
        t1 = time.time()
        snaps = _collect_snapshots(traces, names, mode)
        all_snaps[label] = snaps
        for snap in snaps:
            unique_texts.update(snap["doc_texts"])
            for pinfo in snap["probes"].values():
                unique_texts.add(pinfo["question"])
        print(
            f"Collected {len(snaps)} snapshots for {label} in {time.time() - t1:.2f}s",
            flush=True,
        )

    ordered_texts = sorted(unique_texts)
    text_to_idx = {t: i for i, t in enumerate(ordered_texts)}
    print(
        f"Embedding {len(ordered_texts)} unique strings with {args.embed_model}...",
        flush=True,
    )
    t2 = time.time()
    emb_matrix = _embed_ollama(
        ordered_texts, model=args.embed_model, batch_size=args.batch_size
    )
    embed_sec = time.time() - t2
    print(
        f"Embedded {len(ordered_texts)} strings (dim={emb_matrix.shape[1]}) in {embed_sec:.1f}s",
        flush=True,
    )

    def dense_top_k(snap: dict[str, Any], pname: str) -> list[str]:
        doc_ids = snap["doc_ids"]
        if not doc_ids:
            return []
        q_vec = emb_matrix[text_to_idx[snap["probes"][pname]["question"]]]
        d_idxs = [text_to_idx[t] for t in snap["doc_texts"]]
        scores = emb_matrix[d_idxs] @ q_vec
        order = sorted(
            range(len(doc_ids)),
            key=lambda i: (-float(scores[i]), doc_ids[i]),
        )
        return [doc_ids[i] for i in order[:TOP_K]]

    retrievers = {
        "bm25": lambda snap, pname: snap["lexical_hits"]["bm25"][pname],
        "tfidf": lambda snap, pname: snap["lexical_hits"]["tfidf"][pname],
        args.embed_model: dense_top_k,
    }

    results: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": TOP_K,
        "compaction": dict(COMPACTION),
        "embed_model": args.embed_model,
        "embed_model_digest": _ollama_model_digest(args.embed_model),
        "embed_dim": int(emb_matrix.shape[1]),
        "unique_embedded_strings": len(ordered_texts),
        "bootstrap": {
            "unit": "owning account",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
        },
        "retrievers": {},
    }

    for rname, fn in retrievers.items():
        r_out: dict[str, Any] = {"modes": {}, "paired_refuse_vs_rewrite_sibling": {}}
        sib_hits_by_mode: dict[str, dict[str, bool]] = {}
        for mode in MODES:
            label = mode or "uncompacted"
            summary, sib_hits = _score_retriever(all_snaps[label], fn)
            r_out["modes"][label] = summary
            sib_hits_by_mode[label] = sib_hits
        ref_h = sib_hits_by_mode["refuse"]
        rew_h = sib_hits_by_mode["rewrite"]
        common = sorted(set(ref_h) & set(rew_h))
        r_out["paired_refuse_vs_rewrite_sibling"] = {
            "n": len(common),
            "both_hit": sum(ref_h[c] and rew_h[c] for c in common),
            "refuse_only": sum(ref_h[c] and not rew_h[c] for c in common),
            "rewrite_only": sum(not ref_h[c] and rew_h[c] for c in common),
            "neither": sum(not ref_h[c] and not rew_h[c] for c in common),
        }
        results["retrievers"][rname] = r_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.out}")
    for rname, r_out in results["retrievers"].items():
        print(f"\n=== {rname} ===")
        for mname in ("uncompacted", "refuse", "expand", "rewrite"):
            m = r_out["modes"][mname]
            print(
                f"  {mname:12s}: tgt_R@5={m['target']['rate']*100:5.1f}% "
                f"stale@5={m['stale_at_5']['rate']*100:5.1f}% "
                f"sib_R@5={m['valid_sibling']['rate']*100:5.1f}% "
                f"({m['valid_sibling']['k']}/{m['valid_sibling']['n']}) "
                f"bys_R@5={m['bystander']['rate']*100:5.1f}%"
            )
        print("  paired refuse vs rewrite sibling:", r_out["paired_refuse_vs_rewrite_sibling"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
