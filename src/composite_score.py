"""
Composite score weights — tuned for the Senior AI Engineer JD.
NDCG@10 has 50% weight in evaluation. Top-10 precision is everything.
"""

WEIGHTS = {
    # Skills
    "skill_req":            0.17,
    "skill_depth":          0.08,
    "skill_pref":           0.03,
    "skill_trust":          0.03,
    "skill_assessment":     0.02,

    # Career
    "yoe_fit":              0.07,
    "domain_fit":           0.07,
    "prod_experience":      0.07,
    "consulting_penalty":   0.06,
    "product_company":      0.03,
    "title_seniority":      0.03,
    "tenure_stability":     0.02,
    "code_evidence":        0.02,
    "research_penalty":     0.01,
    "closed_source_penalty": 0.01,  # no GitHub + no certs + long career = risk

    # Location
    "location_fit":         0.04,

    # Behavioral — availability is critical for actual hiring
    "recency":              0.08,
    "open_to_work":         0.05,
    "notice_fit":           0.05,
    "responsiveness":       0.03,
    "github_activity":      0.02,
    "platform_credibility": 0.01,
    "market_signal":        0.00,
}

_total = sum(WEIGHTS.values())
assert abs(_total - 1.0) < 1e-9, f"Weights sum to {_total}"


def compute_composite(features: dict, semantic_sim: float = 0.0) -> float:
    """60% features + 40% semantic similarity."""
    feature_score = sum(WEIGHTS.get(k, 0) * v for k, v in features.items())
    raw = 0.60 * feature_score + 0.40 * semantic_sim
    return round(min(1.0, max(0.0, raw)), 6)