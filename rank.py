#!/usr/bin/env python3
"""
Redrob Hackathon — Candidate Ranker v3
Senior AI Engineer JD — maximising NDCG@10.

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv

Two-pass semantic strategy:
  Pass 1: all-MiniLM-L6-v2 on top-5000 by feature score (~25s, wide coverage)
  Pass 2: BAAI/bge-large-en-v1.5 on top-150 if cached AND time budget allows
          BGE scores blended 60/40 with MiniLM for final top-150

Constraints: CPU-only, no network during ranking, <=5 min, <=16 GB RAM.
"""

import argparse
import csv
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.jd_profile import JD_TEXT
from src.honeypot import detect_honeypot
from src.feature_scoring import compute_all_features
from src.composite_score import compute_composite
from src.reasoning import generate_reasoning
from src.semantic import compute_tfidf_similarities

PRESCREEN_TOP_N  = 2000   # MiniLM on top-2000 — fits in ~110s
BGE_RERANK_TOP_N = 0      # BGE disabled — too slow on CPU without GPU
TIME_BUDGET_S    = 270    # not used since BGE disabled
FINAL_TOP        = 100
MINILM_MODEL     = "all-MiniLM-L6-v2"
BGE_MODEL        = "BAAI/bge-large-en-v1.5"


def load_candidates(path):
    p = Path(path)
    opener = (lambda: gzip.open(p, "rt", encoding="utf-8")) if p.suffix == ".gz" \
             else (lambda: open(p, "r", encoding="utf-8"))
    with opener() as f:
        first = f.read(2).strip()
    if first.startswith("["):
        with opener() as f:
            return json.load(f)
    candidates = []
    with opener() as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def build_candidate_text(cand):
    p = cand.get("profile", {})
    parts = [p.get("headline",""), p.get("summary",""),
             p.get("current_title",""), p.get("current_industry","")]
    for job in cand.get("career_history", []):
        parts.append(job.get("title",""))
        parts.append(job.get("description","")[:500])
    for s in cand.get("skills", []):
        name = s["name"]
        prof = s.get("proficiency","")
        dur  = s.get("duration_months", 0)
        if prof in ("expert","advanced") and dur > 12:
            parts.extend([name, name, name])
        elif prof in ("expert","advanced"):
            parts.extend([name, name])
        else:
            parts.append(name)
    for c in cand.get("certifications", []):
        parts.append(c.get("name",""))
    return " ".join(filter(None, parts))[:2000]


def compute_similarities(model_id, texts, verbose, is_bge=False):
    """Load cached model and compute cosine similarities. Returns None on failure."""
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_id, device="cpu")
        batch = 64 if "large" in model_id else 256
        jd_text = f"Represent this sentence for searching relevant passages: {JD_TEXT}" \
                  if is_bge else JD_TEXT
        jd_emb  = model.encode([jd_text], batch_size=1, normalize_embeddings=True)[0]
        embs    = model.encode(texts, batch_size=batch,
                               normalize_embeddings=True, show_progress_bar=verbose)
        sims = np.dot(embs, jd_emb).tolist()
        mx = max(sims) if sims else 1.0
        return [s / mx for s in sims] if mx > 0 else sims
    except Exception as e:
        if verbose: print(f"  {model_id} unavailable: {e}")
        return None


def run(candidates_path, out_path, skip_bge=True, verbose=True):
    t0 = time.time()

    if verbose: print(f"Loading candidates from {candidates_path}...")
    candidates = load_candidates(candidates_path)
    if verbose: print(f"  Loaded {len(candidates):,} candidates in {time.time()-t0:.1f}s")

    # ── 1. Feature scoring + honeypot detection on all 100K ──────────────────
    if verbose: print("Computing feature scores and detecting honeypots...")
    results = []
    honeypot_count = 0

    for cand in candidates:
        cid = cand["candidate_id"]
        is_hp, _ = detect_honeypot(cand)
        if is_hp:
            honeypot_count += 1
            results.append({"candidate_id": cid, "feature_score": 0.0,
                             "final_score": 0.0, "semantic_sim": 0.0,
                             "is_honeypot": True, "features": {}, "cand": cand})
            continue
        features = compute_all_features(cand)
        fs = compute_composite(features, semantic_sim=0.5)
        results.append({"candidate_id": cid, "feature_score": fs, "final_score": fs,
                         "semantic_sim": 0.5, "is_honeypot": False,
                         "features": features, "cand": cand})

    if verbose:
        print(f"  {honeypot_count} honeypots detected ({honeypot_count/len(candidates)*100:.1f}%)")
        print(f"  Feature scoring done in {time.time()-t0:.1f}s")

    # ── 2. Pass 1 — MiniLM on top-5000 (fast, wide coverage) ────────────────
    non_hp = [r for r in results if not r["is_honeypot"]]
    non_hp.sort(key=lambda r: r["feature_score"], reverse=True)
    pass1_pool = non_hp[:PRESCREEN_TOP_N]

    if verbose: print(f"Pass 1: MiniLM on top {len(pass1_pool)} candidates...")
    pass1_texts = [build_candidate_text(r["cand"]) for r in pass1_pool]

    minilm_sims = compute_similarities(MINILM_MODEL, pass1_texts, verbose)
    if minilm_sims is None:
        if verbose: print("  MiniLM failed — using TF-IDF fallback")
        minilm_sims = compute_tfidf_similarities(pass1_texts)
    else:
        if verbose: print(f"  MiniLM done in {time.time()-t0:.1f}s")

    for r, sim in zip(pass1_pool, minilm_sims):
        r["semantic_sim"] = float(sim)
        r["final_score"] = compute_composite(r["features"], semantic_sim=float(sim))

    # ── 3. Pass 2 — BGE-large rerank top-150 (sharpens top-10) ──────────────
    if not skip_bge:
        pass1_pool.sort(key=lambda r: (-r["final_score"], r["candidate_id"]))
        pass2_pool = pass1_pool[:BGE_RERANK_TOP_N]
        elapsed = time.time() - t0
        time_left = TIME_BUDGET_S - elapsed

        if time_left > 55:
            if verbose:
                print(f"Pass 2: BGE-large reranking top {len(pass2_pool)} "
                      f"({time_left:.0f}s budget remaining)...")
            pass2_texts = [build_candidate_text(r["cand"]) for r in pass2_pool]
            bge_sims = compute_similarities(BGE_MODEL, pass2_texts, verbose, is_bge=True)
            if bge_sims is not None:
                if verbose: print(f"  BGE-large done in {time.time()-t0:.1f}s")
                for r, bge_sim in zip(pass2_pool, bge_sims):
                    blended = 0.40 * r["semantic_sim"] + 0.60 * float(bge_sim)
                    r["semantic_sim"] = blended
                    r["final_score"] = compute_composite(r["features"], semantic_sim=blended)
            else:
                if verbose: print("  BGE-large not cached — keeping MiniLM scores")
        else:
            if verbose: print(f"  Skipping BGE pass — only {time_left:.0f}s remaining")

    # ── 4. Select top 100 ────────────────────────────────────────────────────
    results.sort(key=lambda r: (-r["final_score"], r["candidate_id"]))
    top_100 = results[:FINAL_TOP]

    if verbose:
        scores = [r["final_score"] for r in top_100]
        print(f"\nTop 100 score range: {min(scores):.4f} – {max(scores):.4f}")
        print(f"Honeypots in top 100: {sum(1 for r in top_100 if r['is_honeypot'])}")

    # ── 5. Reasoning ─────────────────────────────────────────────────────────
    if verbose: print("Generating reasoning...")
    for rank_idx, r in enumerate(top_100, start=1):
        r["rank"] = rank_idx
        r["reasoning"] = generate_reasoning(
            r["cand"], rank_idx, r.get("features", {}), r.get("semantic_sim", 0.0)
        )

    # ── 6. Write CSV ──────────────────────────────────────────────────────────
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in top_100:
            writer.writerow([r["candidate_id"], r["rank"],
                             f"{r['final_score']:.6f}", r["reasoning"]])

    elapsed = time.time() - t0
    if verbose:
        print(f"\nDone. Written to {out_path}")
        print(f"Total runtime: {elapsed:.1f}s ({elapsed/60:.2f} min)")
    return top_100


def main():
    parser = argparse.ArgumentParser(description="Redrob candidate ranker v3")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--skip-bge", action="store_true",
                        help="Skip BGE-large pass (use if time is tight)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run(args.candidates, args.out, skip_bge=args.skip_bge, verbose=not args.quiet)


if __name__ == "__main__":
    main()