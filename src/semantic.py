"""
Offline semantic similarity using TF-IDF + cosine similarity.
No model download needed — works fully offline within compute budget.

For the real submission on a machine with internet, sentence-transformers
(all-MiniLM-L6-v2) will be used. The pre_compute.py script downloads
and caches the model before the ranking step.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.jd_profile import JD_TEXT


def compute_tfidf_similarities(candidate_texts: list[str]) -> list[float]:
    """
    Compute TF-IDF cosine similarity between JD and each candidate text.
    Fast, deterministic, no network needed.
    """
    corpus = [JD_TEXT] + candidate_texts
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=50000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    jd_vec = tfidf_matrix[0]
    cand_vecs = tfidf_matrix[1:]
    sims = cosine_similarity(jd_vec, cand_vecs)[0].tolist()
    # Normalise to roughly [0, 1] — TF-IDF cosine is typically 0.05–0.5
    max_sim = max(sims) if sims else 1.0
    if max_sim > 0:
        sims = [s / max_sim for s in sims]
    return sims
