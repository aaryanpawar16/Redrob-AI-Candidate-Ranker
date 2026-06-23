"""
Fast, deterministic feature scoring — no model needed.
Returns a dict of named sub-scores (all 0.0-1.0).
"""
from datetime import date, datetime
from src.jd_profile import (
    REQUIRED_SKILLS, PREFERRED_SKILLS, CONSULTING_COMPANIES,
    CV_SPEECH_KEYWORDS, NLP_IR_KEYWORDS, TARGET_LOCATIONS, PRODUCT_COMPANIES
)


def _today():
    return date.today()


def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _days_since(d_str):
    d = _parse_date(d_str)
    if not d:
        return 999
    return (_today() - d).days


def _text_blob(cand: dict) -> str:
    parts = []
    p = cand.get("profile", {})
    parts += [p.get("headline", ""), p.get("summary", ""),
              p.get("current_title", ""), p.get("current_industry", "")]
    for job in cand.get("career_history", []):
        parts += [job.get("title", ""), job.get("description", ""), job.get("company", "")]
    for s in cand.get("skills", []):
        parts.append(s.get("name", ""))
    for c in cand.get("certifications", []):
        parts.append(c.get("name", ""))
    return " ".join(parts).lower()


def score_skills(cand: dict) -> dict:
    blob = _text_blob(cand)
    skills_list = cand.get("skills", [])
    sig = cand.get("redrob_signals", {})

    # Required skill hits — weighted by proficiency if available
    req_hits = 0
    for sk in REQUIRED_SKILLS:
        if sk in blob:
            # Bonus if it's a listed skill with proficiency
            matched_skill = next(
                (s for s in skills_list if sk in s["name"].lower()), None
            )
            if matched_skill:
                prof = matched_skill.get("proficiency", "intermediate")
                dur = matched_skill.get("duration_months", 0)
                endorse = matched_skill.get("endorsements", 0)
                if prof in ("expert", "advanced") and dur > 12 and endorse > 5:
                    req_hits += 1.5  # Strong verified skill
                elif prof in ("expert", "advanced"):
                    req_hits += 1.2
                else:
                    req_hits += 1.0
            else:
                req_hits += 0.8  # Mentioned in text but not listed skill

    req_score = min(1.0, req_hits / (len(REQUIRED_SKILLS) * 0.6))

    pref_hits = sum(1 for sk in PREFERRED_SKILLS if sk in blob)
    pref_score = min(1.0, pref_hits / max(1, len(PREFERRED_SKILLS) * 0.4))

    # Trust: skills with endorsements + duration
    credible = [
        s for s in skills_list
        if s.get("endorsements", 0) > 3 and s.get("duration_months", 0) > 6
    ]
    trust = min(1.0, len(credible) / max(1, min(len(skills_list), 10)))

    # Redrob assessment scores
    assessments = sig.get("skill_assessment_scores", {})
    if assessments:
        avg_assessment = sum(assessments.values()) / len(assessments) / 100
    else:
        avg_assessment = 0.5

    # Depth bonus: number of DISTINCT core skill categories covered
    categories = {
        "vector_db": any(k in blob for k in ["faiss","pinecone","qdrant","weaviate","milvus","elasticsearch","opensearch","pgvector"]),
        "embeddings": any(k in blob for k in ["embedding","sentence transformer","bge","e5","semantic search"]),
        "nlp_llm": any(k in blob for k in ["nlp","llm","transformer","bert","rag","fine-tuning","lora"]),
        "ranking_ir": any(k in blob for k in ["ranking","information retrieval","bm25","ndcg","search","retrieval"]),
        "python": "python" in blob,
        "evaluation": any(k in blob for k in ["evaluation","ndcg","mrr","a/b","ab test"]),
    }
    depth_score = sum(categories.values()) / len(categories)

    return {
        "skill_req": req_score,
        "skill_pref": pref_score,
        "skill_trust": trust,
        "skill_assessment": avg_assessment,
        "skill_depth": depth_score,
    }


def score_career(cand: dict) -> dict:
    blob = _text_blob(cand)
    career = cand.get("career_history", [])
    profile = cand.get("profile", {})
    yoe = profile.get("years_of_experience", 0)
    current_title = profile.get("current_title", "").lower()
    current_company = profile.get("current_company", "").lower()

    # YoE fit — 6-8 ideal per JD, 5-9 range stated
    if 6 <= yoe <= 8:
        yoe_score = 1.0
    elif 5 <= yoe <= 9:
        yoe_score = 0.88
    elif 9 < yoe <= 11:
        yoe_score = 0.60   # slightly over — acceptable
    elif 4 <= yoe < 5:
        yoe_score = 0.22   # hard floor — JD says 5yr minimum, founding team needs seniority
    elif 3 <= yoe < 4 or 11 < yoe <= 14:
        yoe_score = 0.20
    elif yoe > 14:
        yoe_score = 0.30   # overqualified — JD explicitly says "not for Google/Meta career track"
    else:
        yoe_score = 0.10   # <3 — too junior

    # Title seniority — explicit disqualifier for "junior"
    junior_signals = ["junior", "associate", "intern", "trainee", "entry"]
    senior_signals = ["senior", "staff", "lead", "principal", "head", "founding",
                      "engineer ii", "engineer iii", "sde ii", "sde iii"]
    if any(j in current_title for j in junior_signals):
        title_score = 0.3
    elif any(s in current_title for s in senior_signals):
        title_score = 1.0
    else:
        title_score = 0.75

    # Consulting vs product company background
    consulting_months = 0
    product_months = 0
    total_months = 0
    for job in career:
        dur = job.get("duration_months", 0)
        total_months += dur
        co = job.get("company", "").lower()
        if any(c in co for c in CONSULTING_COMPANIES):
            consulting_months += dur
        elif any(p in co for p in PRODUCT_COMPANIES):
            product_months += dur * 1.2  # bonus for known product cos
        else:
            product_months += dur * 0.9  # unknown — slight discount

    if total_months > 0:
        consulting_frac = consulting_months / total_months
        if consulting_frac >= 0.95:
            consulting_penalty = 0.05  # near-disqualifier
        elif consulting_frac >= 0.75:
            consulting_penalty = 0.35
        elif consulting_frac >= 0.5:
            consulting_penalty = 0.65
        elif consulting_frac >= 0.25:
            consulting_penalty = 0.85
        else:
            consulting_penalty = 1.0
    else:
        consulting_penalty = 1.0

    # Product company bonus
    product_score = min(1.0, product_months / max(1, total_months * 0.7))

    # NLP/IR domain fit vs CV/Speech
    cv_speech_count = sum(1 for kw in CV_SPEECH_KEYWORDS if kw in blob)
    nlp_count = sum(1 for kw in NLP_IR_KEYWORDS if kw in blob)
    if cv_speech_count > 4 and nlp_count < 2:
        domain_score = 0.1  # CV/speech primary, no NLP
    elif cv_speech_count > nlp_count * 2 and nlp_count < 4:
        domain_score = 0.4
    elif nlp_count >= 5:
        domain_score = 1.0
    else:
        domain_score = 0.7

    # Production deployment evidence
    prod_keywords = [
        "deployed", "production", "shipped", "launched", "real users",
        "scale", "serving", "inference", "api", "pipeline", "latency",
        "throughput", "a/b test", "millions", "billion", "qps", "rps",
    ]
    prod_hits = sum(1 for kw in prod_keywords if kw in blob)
    prod_base = min(1.0, prod_hits / 4)

    # Bonus: explicitly shipped ranking/search/recommendation (JD explicitly asks for this)
    core_system_keywords = [
        "ranking system", "search system", "recommendation system",
        "ranker", "retrieval system", "search engine",
        "recommendation engine", "ranking pipeline", "search pipeline",
    ]
    shipped_core = any(kw in blob for kw in core_system_keywords)
    prod_score = min(1.0, prod_base * (1.3 if shipped_core else 1.0))

    # Tenure stability — avoid title chasers (<18 months per company)
    if len(career) >= 3:
        short_stints = sum(
            1 for j in career
            if j.get("duration_months", 24) < 18 and not j.get("is_current")
        )
        hop_ratio = short_stints / len(career)
        if hop_ratio >= 0.6:
            tenure_score = 0.3
        elif hop_ratio >= 0.4:
            tenure_score = 0.65
        else:
            tenure_score = 1.0
    else:
        tenure_score = 0.85

    # Closed-source penalty — JD explicitly flags "5+ years only closed-source, no external validation"
    github = cand.get("redrob_signals", {}).get("github_activity_score", -1)
    has_github = github >= 0
    certs = cand.get("certifications", [])
    # If no GitHub AND no public validation signal AND long career — soft penalty
    no_external_validation = (
        not has_github and
        len(certs) == 0 and
        yoe >= 7 and
        "open source" not in blob and
        "paper" not in blob and
        "publication" not in blob
    )
    closed_source_penalty = 0.6 if no_external_validation else 1.0

    # Code-writing evidence — JD explicitly says this role writes code
    code_keywords = [
        "implemented", "built", "wrote", "developed", "coded", "engineered",
        "contributed", "commit", "pull request", "python", "github", "open source",
    ]
    code_hits = sum(1 for kw in code_keywords if kw in blob)
    code_score = min(1.0, code_hits / 5)

    # Research-only flag — explicit disqualifier
    research_only = (
        "phd" in blob and
        "production" not in blob and
        "deployed" not in blob and
        "shipped" not in blob
    )
    research_penalty = 0.3 if research_only else 1.0

    return {
        "yoe_fit": yoe_score,
        "title_seniority": title_score,
        "consulting_penalty": consulting_penalty,
        "product_company": product_score,
        "domain_fit": domain_score,
        "prod_experience": prod_score,
        "tenure_stability": tenure_score,
        "code_evidence": code_score,
        "research_penalty": research_penalty,
        "closed_source_penalty": closed_source_penalty,
    }


def score_location(cand: dict) -> float:
    profile = cand.get("profile", {})
    signals = cand.get("redrob_signals", {})
    loc = (profile.get("location", "") + " " + profile.get("country", "")).lower()
    in_target = any(city in loc for city in TARGET_LOCATIONS)
    will_relocate = signals.get("willing_to_relocate", False)
    if in_target:
        return 1.0
    elif will_relocate:
        return 0.65
    else:
        return 0.25


def score_behavioral(cand: dict) -> dict:
    sig = cand.get("redrob_signals", {})

    # Availability
    open_to_work = 1.0 if sig.get("open_to_work_flag") else 0.35

    days_inactive = _days_since(sig.get("last_active_date", ""))
    if days_inactive <= 7:
        recency = 1.0
    elif days_inactive <= 14:
        recency = 0.95
    elif days_inactive <= 30:
        recency = 0.85
    elif days_inactive <= 60:
        recency = 0.65
    elif days_inactive <= 90:
        recency = 0.45
    elif days_inactive <= 180:
        recency = 0.20
    else:
        recency = 0.05  # 6+ months inactive = effectively unavailable

    # Responsiveness
    rr = sig.get("recruiter_response_rate", 0.5)
    rt = sig.get("avg_response_time_hours", 48)
    if rt <= 4:
        rt_score = 1.0
    elif rt <= 12:
        rt_score = 0.85
    elif rt <= 24:
        rt_score = 0.7
    elif rt <= 72:
        rt_score = 0.5
    else:
        rt_score = 0.2
    responsiveness = 0.65 * rr + 0.35 * rt_score

    # Notice period — sub-30 ideal, 30 buyout possible
    notice = sig.get("notice_period_days", 90)
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.95
    elif notice <= 45:
        notice_score = 0.75
    elif notice <= 60:
        notice_score = 0.55
    elif notice <= 90:
        notice_score = 0.35
    else:
        notice_score = 0.15  # 90+ is a real friction point

    # Platform credibility
    pc = sig.get("profile_completeness_score", 0) / 100
    verified = (
        (1 if sig.get("verified_email") else 0) +
        (1 if sig.get("verified_phone") else 0) +
        (1 if sig.get("linkedin_connected") else 0)
    ) / 3
    icr = sig.get("interview_completion_rate", 0.5)
    oar = sig.get("offer_acceptance_rate", -1)
    oar_score = oar if oar >= 0 else 0.5
    credibility = 0.3 * pc + 0.2 * verified + 0.3 * icr + 0.2 * oar_score

    # Market demand signals — all three indicate real recruiter interest
    saved = min(1.0, sig.get("saved_by_recruiters_30d", 0) / 8)
    apps = min(1.0, sig.get("applications_submitted_30d", 0) / 5)
    views = min(1.0, sig.get("profile_views_received_30d", 0) / 20)
    searches = min(1.0, sig.get("search_appearance_30d", 0) / 30)
    market_signal = 0.35 * saved + 0.25 * apps + 0.25 * views + 0.15 * searches

    # GitHub — important for this role
    github = sig.get("github_activity_score", -1)
    if github >= 70:
        github_score = 1.0
    elif github >= 50:
        github_score = 0.8
    elif github >= 25:
        github_score = 0.6
    elif github >= 0:
        github_score = 0.3
    else:
        github_score = 0.1  # no GitHub linked

    return {
        "open_to_work": open_to_work,
        "recency": recency,
        "responsiveness": responsiveness,
        "notice_fit": notice_score,
        "platform_credibility": credibility,
        "market_signal": market_signal,
        "github_activity": github_score,
    }


def compute_all_features(cand: dict) -> dict:
    features = {}
    features.update(score_skills(cand))
    features.update(score_career(cand))
    features["location_fit"] = score_location(cand)
    features.update(score_behavioral(cand))
    return features