"""
Redrob Candidate Ranker — Streamlit Sandbox
Upload a sample JSON/JSONL of candidates → get ranked output instantly.
"""

import streamlit as st
import json
import csv
import io
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="Redrob AI Ranker — India Runs",
    page_icon="🎯",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.header-bar {
    background: #0a0a0a; color: white; padding: 16px 32px;
    display: flex; justify-content: space-between; align-items: center;
    margin: -1rem -1rem 2rem -1rem; border-bottom: 2px solid #7C3AED;
}
.header-team { font-style: italic; font-weight: 800; font-size: 1.1rem; color: #A78BFA; }
.stat-card {
    background: #F8F7FF; border: 1px solid #E5E2FF;
    border-radius: 12px; padding: 20px 24px; text-align: center;
}
.stat-number { font-size: 2rem; font-weight: 700; color: #7C3AED; line-height: 1; }
.stat-label { font-size: 0.75rem; color: #6B7280; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }
.rank-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 32px; height: 32px; border-radius: 50%;
    font-weight: 700; font-size: 0.8rem; margin-right: 10px; flex-shrink: 0;
}
.rank-top3 { background: #7C3AED; color: white; }
.rank-top10 { background: #EDE9FE; color: #7C3AED; }
.rank-rest { background: #F3F4F6; color: #374151; }
.pill {
    display: inline-block; background: #EDE9FE; color: #7C3AED;
    padding: 2px 9px; border-radius: 99px; font-size: 0.73rem;
    font-weight: 500; margin: 2px;
}
.pill-red { background: #FEE2E2; color: #DC2626; }
.pill-green { background: #D1FAE5; color: #059669; }
.reasoning-text { font-size: 0.82rem; color: #4B5563; margin-top: 8px; line-height: 1.5; }
.concern { color: #DC2626; }
.strength { color: #059669; }
.score-bar-bg { background: #F3F4F6; border-radius: 99px; height: 5px; margin-top: 10px; }
.score-bar-fill { background: linear-gradient(90deg, #7C3AED, #A78BFA); height: 5px; border-radius: 99px; }
.jd-box {
    background: #0f0f0f; color: #C4B5FD; padding: 16px 20px; border-radius: 10px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; line-height: 1.7;
}
</style>
<div class="header-bar">
    <div style="font-size:1rem;font-weight:700">⚡ redrob | H2S &nbsp;·&nbsp; AI Candidate Ranker</div>
    <div class="header-team">INDIA.RUNS</div>
</div>
""", unsafe_allow_html=True)


def load_candidates(uploaded_file):
    content = uploaded_file.read().decode("utf-8").strip()
    if content.startswith("["):
        return json.loads(content)
    candidates = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            candidates.append(json.loads(line))
    return candidates


def run_ranking(candidates):
    from src.honeypot import detect_honeypot
    from src.feature_scoring import compute_all_features
    from src.composite_score import compute_composite
    from src.reasoning import generate_reasoning
    from src.semantic import compute_tfidf_similarities

    results = []
    honeypot_count = 0
    total = len(candidates)
    progress = st.progress(0, text="Scoring candidates...")

    for i, cand in enumerate(candidates):
        cid = cand["candidate_id"]
        is_hp, _ = detect_honeypot(cand)
        if is_hp:
            honeypot_count += 1
            results.append({"candidate_id": cid, "feature_score": 0.0,
                             "final_score": 0.0, "semantic_sim": 0.0,
                             "is_honeypot": True, "features": {}, "cand": cand})
        else:
            features = compute_all_features(cand)
            fs = compute_composite(features, semantic_sim=0.5)
            results.append({"candidate_id": cid, "feature_score": fs, "final_score": fs,
                             "semantic_sim": 0.5, "is_honeypot": False,
                             "features": features, "cand": cand})
        if i % 5 == 0:
            progress.progress(min(0.55, (i+1)/total * 0.55), text=f"Feature scoring {i+1}/{total}...")

    progress.progress(0.6, text="Computing semantic similarity...")
    non_hp = [r for r in results if not r["is_honeypot"]]
    non_hp.sort(key=lambda r: r["feature_score"], reverse=True)

    def build_text(cand):
        p = cand.get("profile", {})
        parts = [p.get("headline",""), p.get("summary",""), p.get("current_title","")]
        for job in cand.get("career_history", [])[:3]:
            parts += [job.get("title",""), job.get("description","")[:200]]
        for s in cand.get("skills", []):
            name = s["name"]
            parts.extend([name, name] if s.get("proficiency") in ("expert","advanced") else [name])
        return " ".join(filter(None, parts))[:1000]

    try:
        texts = [build_text(r["cand"]) for r in non_hp]
        sims = compute_tfidf_similarities(texts)
        for r, sim in zip(non_hp, sims):
            r["semantic_sim"] = float(sim)
            r["final_score"] = compute_composite(r["features"], semantic_sim=float(sim))
    except Exception:
        pass

    progress.progress(0.85, text="Generating reasoning...")
    results.sort(key=lambda r: (-r["final_score"], r["candidate_id"]))
    top = results[:min(100, len(results))]
    for rank_idx, r in enumerate(top, start=1):
        r["rank"] = rank_idx
        r["reasoning"] = generate_reasoning(r["cand"], rank_idx, r.get("features", {}), r.get("semantic_sim", 0.0))

    progress.progress(1.0, text="Done!")
    time.sleep(0.3)
    progress.empty()
    return top, honeypot_count


def score_color(s):
    if s >= 0.90: return "#059669"
    if s >= 0.85: return "#7C3AED"
    if s >= 0.80: return "#D97706"
    return "#6B7280"


def fmt_reasoning(text):
    if "Concern:" in text:
        a, b = text.split("Concern:", 1)
        return f'{a}<span class="concern">⚠ Concern:{b}</span>'
    if "Strengths:" in text:
        a, b = text.split("Strengths:", 1)
        return f'{a}<span class="strength">✓ Strengths:{b}</span>'
    return text


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📋 Job Description")
    st.markdown("""<div class="jd-box">
<b>Senior AI Engineer</b><br>
Redrob AI · Series A · Pune/Noida<br><br>
<b>Must-have</b><br>
· Production embeddings (BGE, E5)<br>
· Vector DB (Pinecone, Qdrant, FAISS)<br>
· Evaluation (NDCG, MRR, A/B)<br>
· NLP/IR background · Python<br>
· 5–9 years experience<br><br>
<b>Preferred</b><br>
· LLM fine-tuning (LoRA, QLoRA)<br>
· Learning-to-rank · HR-tech<br><br>
<b>Disqualifiers</b><br>
· Full consulting career<br>
· CV/speech-only expertise<br>
· No production deployments
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Signal Weights")
    weights = {"Skill match": 35, "Career fit": 32, "Availability": 18, "Location": 4, "Semantic blend": 40}
    for k, v in weights.items():
        st.markdown(f"**{k}** — {v}%")
        st.progress(v / 100)
    st.caption("Final = 60% features + 40% semantic")

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("## Rank Candidates Against the JD")
st.caption("Upload `sample_candidates.json` from the hackathon bundle or any JSONL subset. Sandbox works best with ≤500 candidates.")

col1, col2 = st.columns([3, 1])
with col1:
    uploaded = st.file_uploader("Upload candidates file", type=["json","jsonl"])
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    show_top = st.selectbox("Show top N", [10, 20, 50, 100], index=1)

if uploaded:
    try:
        candidates = load_candidates(uploaded)
        st.success(f"✅ Loaded **{len(candidates):,}** candidates")
    except Exception as e:
        st.error(f"Parse error: {e}")
        st.stop()

    if st.button("🚀 Run Ranker", type="primary", use_container_width=True):
        t0 = time.time()
        results, honeypot_count = run_ranking(candidates)
        elapsed = time.time() - t0
        st.session_state.update({"results": results, "honeypot_count": honeypot_count,
                                  "elapsed": elapsed, "total": len(candidates)})

if "results" in st.session_state:
    results = st.session_state["results"]
    hp_count = st.session_state["honeypot_count"]
    elapsed = st.session_state["elapsed"]
    total = st.session_state["total"]

    st.markdown("---")
    c1,c2,c3,c4,c5 = st.columns(5)
    scores = [r["final_score"] for r in results if not r["is_honeypot"]]
    for col, num, label in [
        (c1, f"{total:,}", "Candidates"),
        (c2, len(results), "Ranked"),
        (c3, hp_count, "Honeypots"),
        (c4, f"{elapsed:.1f}s", "Runtime"),
        (c5, f"{max(scores):.3f}" if scores else "—", "Top Score"),
    ]:
        col.markdown(f'<div class="stat-card"><div class="stat-number">{num}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["candidate_id","rank","score","reasoning"])
    for r in results:
        w.writerow([r["candidate_id"], r["rank"], f"{r['final_score']:.6f}", r["reasoning"]])
    st.download_button("⬇️ Download submission.csv", buf.getvalue(),
                       file_name="submission.csv", mime="text/csv", use_container_width=True)

    st.markdown(f"---\n### Top {show_top} Candidates")
    for r in results[:show_top]:
        p = r["cand"].get("profile", {})
        sig = r["cand"].get("redrob_signals", {})
        rank = r["rank"]
        score = r["final_score"]
        is_hp = r["is_honeypot"]

        badge = "rank-top3" if rank <= 3 else ("rank-top10" if rank <= 10 else "rank-rest")
        notice = sig.get("notice_period_days","?")
        github = sig.get("github_activity_score",-1)
        active = sig.get("open_to_work_flag", False)
        github_pill = f'<span class="pill">GitHub: {int(github)}</span>' if github >= 0 else '<span class="pill pill-red">No GitHub</span>'
        active_pill = '<span class="pill pill-green">Open to work</span>' if active else ""
        hp_badge = ' 🚩 <b style="color:#DC2626">HONEYPOT</b>' if is_hp else ""

        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"""<div style="border:1px solid #E5E7EB;border-radius:10px;padding:14px 18px;margin-bottom:8px;background:white">
  <div style="display:flex;align-items:center;margin-bottom:6px">
    <span class="rank-badge {badge}">#{rank}</span>
    <div>
      <div style="font-weight:600;font-size:0.93rem">{p.get("current_title","?")}{hp_badge}</div>
      <div style="color:#6B7280;font-size:0.83rem">{p.get("current_company","")} · {p.get("years_of_experience",0):.0f} yrs · {p.get("location","")}</div>
    </div>
  </div>
  <div>{active_pill}<span class="pill">Notice: {notice}d</span>{github_pill}</div>
  <div class="reasoning-text">{fmt_reasoning(r.get("reasoning",""))}</div>
  <div class="score-bar-bg"><div class="score-bar-fill" style="width:{score*100:.1f}%"></div></div>
</div>""", unsafe_allow_html=True)
        with right:
            st.markdown(f"""<div style="text-align:center;padding-top:18px">
  <div style="font-size:1.5rem;font-weight:700;color:{score_color(score)}">{score:.3f}</div>
  <div style="font-size:0.68rem;color:#9CA3AF;text-transform:uppercase;letter-spacing:0.05em">score</div>
  <div style="font-size:0.72rem;color:#6B7280;margin-top:3px">sem: {r.get("semantic_sim",0):.2f}</div>
</div>""", unsafe_allow_html=True)
else:
    st.info("👆 Upload a candidates file and click **Run Ranker** to see results.")
    st.markdown("""**Quick start:** Use `sample_candidates.json` from the hackathon bundle (50 candidates, results in ~5 seconds).""")

st.markdown("---")
st.caption("Redrob Data & AI Challenge · India Runs · sentence-transformers + 22-dim feature scoring · CPU-only · No API calls")
