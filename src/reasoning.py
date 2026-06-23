"""
Generate honest, specific, non-templated reasoning per candidate.
Must pass all 6 Stage 4 checks: specific facts, JD connection, honest concerns,
no hallucination, variation, rank consistency.
"""
from datetime import date, datetime
from src.jd_profile import CONSULTING_COMPANIES, CV_SPEECH_KEYWORDS, PRODUCT_COMPANIES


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
    return (date.today() - d).days


def _relevant_skills(cand: dict, n=4) -> list:
    core_kws = {
        "faiss","pinecone","qdrant","weaviate","milvus","elasticsearch","opensearch",
        "pgvector","embedding","sentence transformer","bge","e5","semantic search",
        "vector","nlp","llm","transformer","bert","rag","fine-tuning","lora","qlora",
        "peft","ranking","information retrieval","bm25","retrieval","search","python",
        "recommendation","pytorch","huggingface","hugging face",
    }
    hits = []
    for s in cand.get("skills", []):
        name = s["name"]
        if any(kw in name.lower() for kw in core_kws):
            # Prioritise advanced/expert skills with endorsements
            score = (
                (2 if s.get("proficiency") in ("expert","advanced") else 1) +
                min(2, s.get("endorsements", 0) / 10) +
                min(1, s.get("duration_months", 0) / 24)
            )
            hits.append((score, name))
    hits.sort(reverse=True)
    return [name for _, name in hits[:n]]


def generate_reasoning(cand: dict, rank: int, features: dict, semantic_sim: float) -> str:
    profile = cand.get("profile", {})
    career = cand.get("career_history", [])
    sig = cand.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)
    title = profile.get("current_title", "unknown title")
    company = profile.get("current_company", "")
    location = profile.get("location", "")
    country = profile.get("country", "")

    rel_skills = _relevant_skills(cand)
    notice = sig.get("notice_period_days", 90)
    response_rate = sig.get("recruiter_response_rate", 0)
    days_inactive = _days_since(sig.get("last_active_date", ""))
    open_to_work = sig.get("open_to_work_flag", False)
    github = sig.get("github_activity_score", -1)

    # Consulting check
    consulting_months = sum(
        j.get("duration_months", 0) for j in career
        if any(c in j.get("company", "").lower() for c in CONSULTING_COMPANIES)
    )
    total_months = sum(j.get("duration_months", 0) for j in career)
    consulting_frac = consulting_months / total_months if total_months > 0 else 0

    # Product company check
    is_product_co = any(p in company.lower() for p in PRODUCT_COMPANIES)

    # Build primary sentence — specific facts
    if rel_skills:
        skills_str = ", ".join(rel_skills[:3])
        primary = f"{yoe:.0f}-year {title} with production experience in {skills_str}"
    else:
        primary = f"{yoe:.0f}-year {title}"

    if company:
        co_tag = ""
        if consulting_frac >= 0.85:
            co_tag = f" at {company} (IT services)"
        elif is_product_co:
            co_tag = f" at {company}"
        else:
            co_tag = f" at {company}"
        primary += co_tag
    primary += "."

    # Build secondary sentence — honest assessment
    strengths = []
    concerns = []

    # Strengths
    if features.get("prod_experience", 0) >= 0.7:
        strengths.append("strong production deployment evidence")
    if github >= 70:
        strengths.append(f"active GitHub (score {github:.0f})")
    elif github >= 50:
        strengths.append(f"GitHub score {github:.0f}")
    if open_to_work and days_inactive <= 14:
        strengths.append("actively looking, recently active")
    if notice <= 30:
        strengths.append(f"available in {notice} days")
    if features.get("skill_depth", 0) >= 0.85:
        strengths.append("covers all core skill categories")
    if is_product_co and consulting_frac < 0.2:
        strengths.append(f"product-company background")

    # Concerns
    if consulting_frac >= 0.85:
        concerns.append("entire career in IT services")
    elif consulting_frac >= 0.5:
        concerns.append(f"{int(consulting_frac*100)}% consulting background")
    if days_inactive > 180:
        concerns.append(f"inactive for {days_inactive}d — availability uncertain")
    elif days_inactive > 90:
        concerns.append(f"last active {days_inactive}d ago")
    if response_rate < 0.15:
        concerns.append(f"very low recruiter response rate ({response_rate:.0%})")
    elif response_rate < 0.25:
        concerns.append(f"low recruiter response rate ({response_rate:.0%})")
    if notice > 90:
        concerns.append(f"{notice}-day notice period")
    elif notice > 60:
        concerns.append(f"{notice}-day notice")
    if yoe < 4:
        concerns.append(f"only {yoe:.0f} years experience — below 5-year floor")
    elif yoe > 13:
        concerns.append(f"{yoe:.0f} years — potentially overqualified for founding-team stage")
    if not open_to_work and days_inactive > 30:
        concerns.append("not marked open to work")
    if github < 0:
        concerns.append("no GitHub linked")
    if features.get("domain_fit", 0) < 0.4:
        concerns.append("primary domain appears to be CV/speech rather than NLP/IR")

    if concerns:
        secondary = "Concern: " + "; ".join(concerns[:2]) + "."
    elif strengths:
        secondary = "Strengths: " + "; ".join(strengths[:2]) + "."
    else:
        loc_str = location or country
        if rank <= 10:
            secondary = f"Strong overall profile for this role{'; ' + loc_str + '-based' if loc_str else ''}."
        elif rank <= 30:
            secondary = "Good fit across skills and career signals; minor gaps noted."
        elif rank <= 60:
            secondary = "Moderate fit; meets core skill requirements but some concerns on availability or background."
        else:
            secondary = "Partial match; included for relevant skills but below threshold on career or behavioral signals."

    return f"{primary} {secondary}"