"""
Build FAISS index from product catalog.
Run this script once to create the vector index before starting the app.

Usage: python data/build_index.py
"""

import json
import os
import sys
import numpy as np
import faiss

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.embeddings import generate_embeddings_batch, get_embedding_dimension


def build_product_text(product: dict) -> str:
    """
    Build a rich text representation of a product for embedding.
    Combines all relevant fields into a searchable text block.
    """
    parts = [
        f"Product: {product.get('name', '')}",
        f"Category: {product.get('category', '')}",
        f"Brand: {product.get('brand', '')}",
        f"Color: {product.get('color', '')}",
        f"Price: ${product.get('price', '')}",
    ]

    # Add specs
    specs = product.get("specs", {})
    if specs:
        specs_text = ", ".join(f"{k}: {v}" for k, v in specs.items())
        parts.append(f"Specifications: {specs_text}")

    # Add description
    parts.append(f"Description: {product.get('description', '')}")

    return " | ".join(parts)


def build_index():
    """Build and save FAISS index from products.json."""
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    products_path = os.path.join(script_dir, "products.json")
    index_path = os.path.join(script_dir, "products.index")

    # Load products
    print("📦 Loading products catalog...")
    with open(products_path, "r") as f:
        products = json.load(f)
    print(f"   Found {len(products)} products")

    # Build text representations
    print("📝 Building text representations...")
    texts = [build_product_text(p) for p in products]
    for i, text in enumerate(texts):
        print(f"   [{i+1}] {products[i]['name'][:50]}...")

    # Generate embeddings
    print("\n🧠 Generating embeddings (this may take a moment on first run)...")
    embeddings = generate_embeddings_batch(texts)
    print(f"   Generated {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")

    # Build FAISS index (using Inner Product for cosine similarity with normalized vectors)
    print("\n🔍 Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine sim for normalized vecs)
    index.add(embeddings)
    print(f"   Index contains {index.ntotal} vectors")

    # Save index
    faiss.write_index(index, index_path)
    print(f"\n✅ Index saved to: {index_path}")
    print(f"   File size: {os.path.getsize(index_path) / 1024:.1f} KB")
    print("\n🚀 Ready! You can now run: streamlit run app.py")


if __name__ == "__main__":
    build_index()
