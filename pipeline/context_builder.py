"""
Context Builder module — Constructs structured context from retrieved products
for LLM answer generation.
"""

from typing import List, Dict


def build_context(products: List[Dict], user_query: str, image_description: str = None) -> str:
    """
    Build a structured context block from ranked products for the LLM.

    The context includes:
    - Product name, specs, price, link, image URL
    - Image description (if available)
    - User's original query
    """
    context_parts = []

    # Header with user query
    context_parts.append(f"USER QUERY: {user_query}")
    context_parts.append("")

    # Image description context
    if image_description:
        context_parts.append("IMAGE ANALYSIS:")
        context_parts.append(image_description)
        context_parts.append("")

    # Product results
    context_parts.append(f"RETRIEVED PRODUCTS ({len(products)} results):")
    context_parts.append("=" * 60)

    for i, product in enumerate(products, 1):
        context_parts.append(f"\n--- Product {i} ---")
        context_parts.append(f"Name: {product.get('name', 'N/A')}")
        context_parts.append(f"Brand: {product.get('brand', 'N/A')}")
        context_parts.append(f"Category: {product.get('category', 'N/A')}")
        context_parts.append(f"Color: {product.get('color', 'N/A')}")
        price = product.get("price")
        price_str = f"${price:,.2f}" if price is not None else "N/A"
        context_parts.append(f"Price: {price_str}")

        # Specs
        specs = product.get("specs", {})
        if specs:
            context_parts.append("Specifications:")
            for key, value in specs.items():
                context_parts.append(f"  - {key.replace('_', ' ').title()}: {value}")

        if product.get("retailer"):
            context_parts.append(f"Retailer: {product['retailer']}")
        context_parts.append(f"Purchase Link: {product.get('purchase_link', 'N/A')}")
        context_parts.append(f"Image URL: {product.get('image_url', 'N/A')}")

        # Score info (for debugging/transparency)
        if "final_score" in product:
            context_parts.append(f"Relevance Score: {product['final_score']}")

    context_parts.append("\n" + "=" * 60)

    return "\n".join(context_parts)


def build_product_cards(products: List[Dict]) -> List[Dict]:
    """
    Build simplified product card data for Streamlit display.
    """
    cards = []
    for product in products:
        card = {
            "name": product.get("name", "Unknown Product"),
            "brand": product.get("brand", "Unknown"),
            "category": product.get("category", "Other"),
            "color": product.get("color", "N/A"),
            "price": product.get("price", 0) or 0,
            "description": product.get("description", ""),
            "image_url": product.get("image_url", ""),
            "purchase_link": product.get("purchase_link", "#"),
            "specs": product.get("specs", {}),
            "score": product.get("final_score", 0),
            "retailer": product.get("retailer"),
        }
        cards.append(card)
    return cards
