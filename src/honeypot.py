"""
Honeypot detection - flags candidates with TRULY impossible profiles.
The spec says ~80 honeypots in 100K candidates (0.08%).
Requires 2+ impossible signals to flag - reduces false positives.
"""
from datetime import date, datetime


def parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def detect_honeypot(cand):
    reasons = []
    today = date.today()
    profile = cand.get("profile", {})
    career = cand.get("career_history", [])
    skills = cand.get("skills", [])
    signals = cand.get("redrob_signals", {})
    yoe = profile.get("years_of_experience", 0)

    # 1. Job end before start (impossible)
    for job in career:
        start = parse_date(job.get("start_date"))
        end = parse_date(job.get("end_date"))
        if start and end and end < start:
            reasons.append("end_date before start_date")

    # 2. Expert/advanced in 8+ skills with 0 months usage
    expert_zero = [
        s["name"] for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and s.get("duration_months", 1) == 0
    ]
    if len(expert_zero) >= 8:
        reasons.append(f"expert in {len(expert_zero)} skills with 0 months usage")

    # 3. Total career months > YoE * 18 (extreme implausibility)
    total_months = sum(j.get("duration_months", 0) for j in career)
    if yoe > 0 and total_months > yoe * 18:
        reasons.append(f"total months {total_months} exceeds YoE {yoe} * 18")

    # 4. Completed job with future start date
    for job in career:
        start = parse_date(job.get("start_date"))
        if start and start > today and not job.get("is_current"):
            reasons.append("completed job with future start date")

    # 5. Signal values outside defined range
    icr = signals.get("interview_completion_rate", 0)
    oar = signals.get("offer_acceptance_rate", -1)
    if icr > 1.0:
        reasons.append(f"interview_completion_rate > 1.0")
    if oar > 1.0:
        reasons.append(f"offer_acceptance_rate > 1.0")

    # 6. Future signup date
    signup = parse_date(signals.get("signup_date", ""))
    if signup and signup > today:
        reasons.append("future signup_date")

    # 7. Last active more than 30 days before signup
    last_active = parse_date(signals.get("last_active_date", ""))
    if signup and last_active:
        delta = (signup - last_active).days
        if delta > 30:
            reasons.append(f"last_active {delta} days before signup")

    # Need 2+ reasons to flag as honeypot
    return len(reasons) >= 2, reasons