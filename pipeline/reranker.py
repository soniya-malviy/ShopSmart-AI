"""
Reranker module — Merges results from multiple retrievers and re-ranks
by relevance score, visual similarity, and user constraints.
"""

import numpy as np
from typing import List, Dict, Optional
from pipeline.embeddings import generate_embedding


def rerank_results(
    candidates: List[Dict],
    user_query: str,
    image_description: str = None,
    max_price: float = None,
    top_k: int = 5,
) -> List[Dict]:
    """
    Re-rank candidate products by combining multiple scoring signals.

    Scoring components:
    1. Vector similarity score (from FAISS)
    2. Visual similarity score (image description match)
    3. User constraint satisfaction (price, category)
    4. Source diversity bonus (found by multiple retrievers)
    """
    if not candidates:
        return []

    query_embedding = generate_embedding(user_query)

    for product in candidates:
        score = 0.0

        # 1. Vector similarity score (normalized)
        vector_score = product.get("vector_score", 0.0)
        # FAISS inner product scores with normalized vectors are in [-1, 1]
        score += max(0, vector_score) * 0.4

        # 2. Visual similarity (compare product description to image description)
        if image_description:
            product_desc = product.get("description", "")
            prod_emb = generate_embedding(product_desc)
            visual_sim = float(np.dot(query_embedding, prod_emb))
            score += max(0, visual_sim) * 0.3
            product["visual_similarity"] = round(visual_sim, 4)

        # 3. User constraint satisfaction
        constraint_score = 0.0
        if max_price:
            product_price = product.get("price", float("inf"))
            if product_price <= max_price:
                # Give higher score to products further below budget
                constraint_score = 1.0 - (product_price / max_price) * 0.5
            else:
                constraint_score = -0.5  # Penalty for over-budget
        if product.get("metadata_match"):
            constraint_score += 0.2
        score += constraint_score * 0.2

        # 4. Source diversity bonus
        sources = product.get("retrieval_sources", [])
        diversity_bonus = min(len(sources) * 0.1, 0.3)
        score += diversity_bonus * 0.1

        product["final_score"] = round(score, 4)

    # Sort by final score descending
    ranked = sorted(candidates, key=lambda x: x.get("final_score", 0), reverse=True)

    # Return top_k results
    return ranked[:top_k]
