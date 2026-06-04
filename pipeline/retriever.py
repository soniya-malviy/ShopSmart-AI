"""
Retriever module — Implements multimodal retrieval using FAISS vector search,
metadata filtering, and cross-modal fusion.
"""

import faiss
import numpy as np
import json
import os
import re
from typing import List, Dict, Tuple, Optional
from pipeline.embeddings import generate_embedding, combine_query_embedding, get_embedding_model
from pipeline.web_search import web_search_products


class ProductRetriever:
    """Multi-strategy product retriever combining vector, metadata, and cross-modal search."""

    def __init__(self, index_path: str = "data/products.index", products_path: str = "data/products.json"):
        self.index = None
        self.products = []
        self.index_path = index_path
        self.products_path = products_path
        self._load_index()
        self._load_products()

    def _load_index(self):
        """Load FAISS index from disk."""
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        else:
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. "
                "Run 'python data/build_index.py' first."
            )

    def _load_products(self):
        """Load product catalog from JSON."""
        with open(self.products_path, "r") as f:
            self.products = json.load(f)

    def vector_search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        """
        Retriever 1: FAISS vector similarity search on product descriptions.
        Returns products with similarity scores.
        """
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.products)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.products) and idx >= 0:
                product = self.products[idx].copy()
                product["vector_score"] = float(score)
                results.append(product)
        return results

    def metadata_filter(
        self,
        query: str,
        products: List[Dict] = None,
        max_price: float = None,
        category: str = None,
        brand: str = None,
    ) -> List[Dict]:
        """
        Retriever 2: Metadata-based filtering.
        Parses price constraints and category/brand from query.
        """
        if products is None:
            products = self.products

        # Parse price constraint from query
        if max_price is None:
            max_price = self._parse_price_constraint(query)

        # Parse category from query
        if category is None:
            category = self._parse_category(query)

        # Parse brand from query
        if brand is None:
            brand = self._parse_brand(query)

        filtered = []
        for product in products:
            # Apply price filter
            if max_price and product.get("price", float("inf")) > max_price:
                continue

            # Apply category filter
            if category and category.lower() not in product.get("category", "").lower():
                continue

            # Apply brand filter
            if brand and brand.lower() not in product.get("brand", "").lower():
                continue

            product_copy = product.copy()
            product_copy["metadata_match"] = True
            filtered.append(product_copy)

        return filtered

    def cross_modal_search(
        self, image_description: str, user_query: str, top_k: int = 10
    ) -> List[Dict]:
        """
        Retriever 3: Cross-modal fusion search.
        Combines image embedding + text query embedding for joint retrieval.
        """
        fused_embedding = combine_query_embedding(image_description, user_query)
        return self.vector_search(fused_embedding, top_k)

    _CATALOG_CATEGORIES = {"laptops", "sneakers", "headphones", "smartphones", "cameras"}

    def retrieve(
        self,
        user_query: str,
        image_description: str = None,
        top_k: int = 10,
    ) -> List[Dict]:
        if image_description:
            img_cat = None
            keywords = []
            for line in image_description.split("\n"):
                clean = line.strip().strip("*").strip()
                if "product category" in clean.lower():
                    if ":" in line:
                        img_cat = line.split(":", 1)[1].strip().strip("*").strip().lower()
                if "**: " in line:
                    val = line.split("**: ", 1)[1].strip()
                    skip_vals = {"n/a", "not identifiable", "unknown", "none", ""}
                    if val.lower() not in skip_vals:
                        keywords.append(val)
            if not keywords:
                keywords = [image_description[:80].strip()]

            matches_catalog = False
            if img_cat:
                img_words = img_cat.replace(",", "").split()
                for cat in self._CATALOG_CATEGORIES:
                    cat_singular = cat.rstrip("s")
                    if any(cat_singular in w or w in cat_singular for w in img_words):
                        matches_catalog = True
                        break

            if matches_catalog:
                cross_results = self.cross_modal_search(image_description, user_query, top_k)
                if cross_results:
                    best_score = max(p.get("vector_score", 0) for p in cross_results)
                    if best_score >= 0.30:
                        for p in cross_results:
                            p["retrieval_sources"] = ["cross_modal"]
                        return cross_results[:top_k]

            web_query = " ".join(keywords[:3])
            web_results = web_search_products(web_query, top_k)
            if web_results:
                for p in web_results:
                    p["retrieval_sources"] = ["web"]
                return web_results[:top_k]
            return []

        all_results = {}
        query_embedding = generate_embedding(user_query)
        vector_results = self.vector_search(query_embedding, top_k)
        for product in vector_results:
            pid = product["id"]
            if pid not in all_results:
                all_results[pid] = product
                all_results[pid]["retrieval_sources"] = ["vector"]
            else:
                all_results[pid]["retrieval_sources"].append("vector")

        metadata_results = self.metadata_filter(user_query)
        for product in metadata_results:
            pid = product["id"]
            if pid not in all_results:
                all_results[pid] = product
                all_results[pid]["retrieval_sources"] = ["metadata"]
            else:
                all_results[pid]["retrieval_sources"].append("metadata")

        if all_results:
            best_score = max(
                p.get("vector_score", 0) for p in all_results.values()
            )
            if best_score < 0.30:
                web_results = web_search_products(user_query, top_k)
                all_results.clear()
                for product in web_results:
                    product["retrieval_sources"] = ["web"]
                    all_results[product["id"]] = product

        return list(all_results.values())
    
    @staticmethod
    def _parse_price_constraint(query: str) -> Optional[float]:
        """Extract price constraint from natural language query."""
        patterns = [
            r"under\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"below\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"less\s*than\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"cheaper\s*than\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"max(?:imum)?\s*(?:price)?\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"budget\s*(?:of)?\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"up\s*to\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d{2})?)\s*or\s*less",
        ]
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                price_str = match.group(1).replace(",", "")
                return float(price_str)
        return None

    @staticmethod
    def _parse_category(query: str) -> Optional[str]:
        """Extract product category from query."""
        categories = {
            "laptop": "laptops",
            "laptops": "laptops",
            "notebook": "laptops",
            "computer": "laptops",
            "sneaker": "sneakers",
            "sneakers": "sneakers",
            "shoe": "sneakers",
            "shoes": "sneakers",
            "headphone": "headphones",
            "headphones": "headphones",
            "earphone": "headphones",
            "headset": "headphones",
            "smartphone": "smartphones",
            "smartphones": "smartphones",
            "phone": "smartphones",
            "mobile": "smartphones",
            "camera": "cameras",
            "cameras": "cameras",
        }
        query_lower = query.lower()
        for keyword, category in categories.items():
            if keyword in query_lower:
                return category
        return None

    @staticmethod
    def _parse_brand(query: str) -> Optional[str]:
        """Extract brand name from query."""
        brands = [
            "apple", "dell", "lenovo", "asus", "hp",
            "nike", "adidas", "new balance", "converse",
            "sony", "bose", "sennheiser",
            "samsung", "google", "oneplus",
            "canon", "fujifilm", "fuji",
        ]
        query_lower = query.lower()
        for brand in brands:
            if brand in query_lower:
                return brand
        return None
