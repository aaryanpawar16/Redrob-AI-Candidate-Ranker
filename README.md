# Redrob AI Candidate Ranker
### Team: India Runs | Redrob Data & AI Challenge 2026

> An offline candidate ranking pipeline that scores 100,000 candidates in under 3 minutes using a three-layer architecture — honeypot detection → 22-dimensional feature scoring → semantic similarity reranking.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# (Optional) Pre-download better semantic model — requires internet, ~80MB
python pre_compute.py

# Run the ranker
python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv

# Validate output
python data/validate_submission.py ./output/submission.csv

# Launch sandbox app
streamlit run app.py
```

---

## What This Does

Ranks 100,000 candidates for the **Senior AI Engineer (Founding Team)** role at Redrob AI — not by keyword overlap, but by understanding who actually fits the role.

**The problem with keyword matching:**
- A candidate listing 40 skills including every vector DB ever made looks great to a keyword filter
- A full-career Infosys engineer with an AI-heavy resume scores high on keyword overlap
- A perfect-on-paper candidate inactive for 6 months is effectively unreachable

**Our approach:** Three scoring signals combined into one composite score.

---

## Architecture

```
100K candidates.jsonl
        │
        ▼
┌─────────────────────┐
│   Honeypot Filter   │  ← Flags physically impossible profiles
│   (all 100K)        │    Requires 2+ violations to flag
└────────┬────────────┘    ~3 flagged from 100K
         │
         ▼
┌─────────────────────┐
│   Feature Scoring   │  ← 22 sub-scores across 4 dimensions
│   (all 99,997)      │    Skills · Career · Location · Behavioral
│   ~52 seconds       │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Pre-screen        │  ← Top 2,000 by feature score
│   Top 2,000         │    Candidates outside this window rarely
└────────┬────────────┘    make the final top 100
         │
         ▼
┌─────────────────────┐
│  Semantic Similarity│  ← all-MiniLM-L6-v2 (cached, offline)
│  (top 2,000)        │    JD + candidate text → cosine similarity
│  ~90 seconds        │    TF-IDF fallback if model not cached
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Composite Score    │  ← 60% features + 40% semantic
│  + Reasoning        │    Per-candidate 1-2 sentence justification
└────────┬────────────┘    built from actual profile fields
         │
         ▼
    submission.csv
    (top 100 ranked)
```

---

## Scoring System

### Feature Dimensions (60% of final score)

| Cluster | Weight | Key Signals |
|---|---|---|
| **Skill match** | 35% | Required skill coverage · proficiency × endorsements × duration trust · depth across 6 core categories |
| **Career fit** | 32% | YoE fit · consulting fraction penalty · domain fit (NLP/IR vs CV/speech) · production deployment evidence · title seniority |
| **Availability** | 18% | Platform recency · notice period · open-to-work flag · recruiter response rate · GitHub activity |
| **Location** | 4% | Target cities (Pune/Noida/Hyderabad/Mumbai/Delhi) + relocation willingness |

### Semantic Similarity (40% of final score)

`all-MiniLM-L6-v2` embeds the full JD and each candidate's text (headline + summary + job descriptions + skills). Cosine similarity captures candidates who used different terminology for the same experience — catching good fits that keyword scoring would miss.

### Final Score Formula

```
final_score = 0.60 × feature_score + 0.40 × semantic_similarity
```

Tie-break: `candidate_id` ascending (deterministic, reproducible).

---

## Key Design Decisions

**Why rule-based feature scoring over pure ML?**
100K candidates with no training labels means no supervised model is trainable. Rule-based scoring with 22 interpretable sub-scores is transparent, debuggable, and directly maps to the JD's explicit requirements and disqualifiers.

**Why the consulting penalty?**
The JD explicitly disqualifies candidates whose entire career is at IT services firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini). We compute consulting fraction across full career history — 95%+ consulting scores 0.05×, not just a flat penalty.

**Why skill trust multiplier?**
A skill listed with 0 months usage and 0 endorsements is likely keyword stuffing. We score: `expert + 12+ months + 5+ endorsements = 1.5×`, `expert alone = 1.2×`, `mentioned in text only = 0.8×`.

**Why availability as a first-class signal?**
A perfect-on-paper candidate inactive for 6 months with a 5% recruiter response rate is not actually a candidate. Recency alone carries 8% weight — enough to meaningfully separate reachable from unreachable candidates.

**Why TF-IDF as semantic fallback?**
Compute constraint is 5 min CPU, no GPU, no network during ranking. TF-IDF on 2,000 candidates takes <1s and runs fully offline. `sentence-transformers` upgrades quality when the model is cached locally.

**Why 2-pass architecture?**
Running semantic similarity on all 100K candidates would take ~45 minutes on CPU. Feature scoring on all 100K takes ~52 seconds. Pre-screening to top 2,000 means semantic scoring runs on candidates who are already plausible fits — the final top 100 almost always comes from the top 2,000 by feature score.

---

## Honeypot Detection

The dataset contains ~80 seeded honeypot candidates with subtly impossible profiles. Submissions ranking >10% honeypots in top 100 are disqualified.

Our detector flags candidates with 2+ physically impossible signals:
- Job end date before start date
- Expert/advanced in 8+ skills with 0 months usage
- Total career months > years_of_experience × 18 (extreme implausibility)
- Completed job with future start date
- Signal values outside defined range (ICR > 1.0, OAR > 1.0)
- Future signup date
- Last active >30 days before signup date

**Result: 3 flagged from 100K, 0 honeypots in top 100.**

---

## Results

| Metric | Result |
|---|---|
| Runtime | 2.81 min |
| Hardware | CPU only, no GPU |
| Network during ranking | None |
| Peak RAM | ~2.1 GB |
| Honeypots in top 100 | 0 (0%) |
| Format validation | ✅ Pass |
| Top score | 0.9349 |
| Score range | 0.8225 – 0.9349 |

**Top 10 profile:** Senior engineers (6–9 years) from product companies — Razorpay, Apple, Salesforce, Paytm, Zomato, Flipkart, Ola, Microsoft — all with production vector DB and NLP/IR experience.

---

## File Structure

```
redrob-ranker/
├── rank.py                      # Main entry point
├── app.py                       # Streamlit sandbox app
├── pre_compute.py               # Optional: pre-download sentence-transformers
├── requirements.txt             # Python dependencies
├── submission_metadata.yaml     # Hackathon submission metadata
│
├── src/
│   ├── __init__.py
│   ├── jd_profile.py            # JD-derived requirements (offline, hard-coded)
│   ├── honeypot.py              # Impossible-profile detection
│   ├── feature_scoring.py       # 22 feature sub-scorers
│   ├── composite_score.py       # Weighted combination (weights sum to 1.0)
│   ├── semantic.py              # TF-IDF cosine similarity (offline fallback)
│   └── reasoning.py             # Per-candidate justification generation
│
├── data/
│   ├── candidates.jsonl         # 100K candidate pool (not in repo — too large)
│   ├── sample_candidates.json   # 50-candidate sample for testing
│   └── validate_submission.py   # Official format validator
│
└── output/
    └── submission.csv           # Final ranked output
```

---

## Reproduce the Submission

```bash
git clone https://github.com/YOUR_USERNAME/redrob-ranker
cd redrob-ranker
pip install -r requirements.txt

# Place candidates.jsonl in data/
python rank.py --candidates ./data/candidates.jsonl --out ./output/submission.csv
python data/validate_submission.py ./output/submission.csv
# → Submission is valid.
```

Runtime on a standard CPU: **~2.8 minutes.**

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11+ | Core language |
| sentence-transformers | Semantic similarity (all-MiniLM-L6-v2) |
| scikit-learn | TF-IDF fallback + cosine similarity |
| NumPy | Vector operations |
| Streamlit | Sandbox web app |
| json / gzip / csv | Native parsing, no extra deps |

---

## AI Tools Declaration

Claude was used for architecture discussion and code review. GitHub Copilot was used for autocomplete. All ranking logic, feature engineering, scoring weights, and design decisions were made by the team. No candidate data was fed to any external LLM. The ranking step makes zero external API calls.

---

*India Runs Redrob Data & AI Challenge 2026 · Team Mavericks*
