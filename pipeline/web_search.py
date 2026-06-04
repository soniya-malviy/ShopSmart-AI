import re
import uuid
from typing import List, Dict, Optional


_RETAILER_NAMES = {
    "amazon.com": "Amazon", "amazon.in": "Amazon India", "amazon.co.uk": "Amazon UK",
    "walmart.com": "Walmart", "target.com": "Target", "bestbuy.com": "Best Buy",
    "costco.com": "Costco", "ebay.com": "eBay", "etsy.com": "Etsy",
    "homedepot.com": "Home Depot", "lowes.com": "Lowe's",
    "walgreens.com": "Walgreens", "cvs.com": "CVS",
    "flipkart.com": "Flipkart", "snapdeal.com": "Snapdeal",
    "jiomart.com": "JioMart", "nykaa.com": "Nykaa", "myntra.com": "Myntra",
    "meesho.com": "Meesho", "ajio.com": "AJIO",
    "alibaba.com": "Alibaba", "aliexpress.com": "AliExpress",
    "shopify.com": "Shopify",
    "nike.com": "Nike", "adidas.com": "Adidas", "apple.com": "Apple",
    "samsung.com": "Samsung", "dell.com": "Dell", "lenovo.com": "Lenovo",
    "sony.com": "Sony", "always.com": "Always",
    "blinkit.com": "Blinkit", "zepto.com": "Zepto",
    "bigbasket.com": "BigBasket", "grofers.com": "Grofers",
    "target.com.au": "Target Australia", "kohls.com": "Kohl's",
    "macys.com": "Macy's", "nordstrom.com": "Nordstrom",
    "sephora.com": "Sephora", "ulta.com": "Ulta",
    "walgreens.com": "Walgreens", "riteaid.com": "Rite Aid",
    "boots.com": "Boots", "superdrug.com": "Superdrug",
}

_EXCLUDED_DOMAINS = {
    "wikipedia.org", "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "who.int", "cdc.gov", "mayoclinic.org", "webmd.com",
    "healthline.com", "verywellhealth.com", "medicalnewstoday.com",
    "github.com", "stackoverflow.com", "medium.com", "dev.to",
    "docs.aws.amazon.com", "docs.google.com",
    "womenshealthmag.com", "menshealth.com", "self.com", "byrdie.com",
    "allure.com", "cosmopolitan.com", "goodhousekeeping.com",
    "realsimple.com", "prevention.com", "health.com", "shape.com",
}

_NON_PRODUCT_PATTERNS = re.compile(
    r"(documentation|tutorial|how.?to|reference|api\b|sdk\b|"
    r"github|repository|npm|pip install|docker|kubernetes|"
    r"regex|parsing|extract attribute|onboarding|workflow|"
    r"architecture|overview|changelog|release notes|"
    r"clinical trial|randomized|study found|research shows|"
    r"abstract\b|introduction\b|methodology\b|"
    r"buying guide|best\s+\w+\s+for\b|top\s+\d+|"
    r"according to|tested by|our top picks|we tested|"
    r"expert\s+review|roundup|compared\b)",
    re.IGNORECASE,
)


def _get_retailer(url: str) -> str:
    domain = url.split("/")[2] if "://" in url else ""
    for d, name in _RETAILER_NAMES.items():
        if d in domain:
            return name
    domain_parts = domain.replace("www.", "").split(".")
    return domain_parts[0].capitalize() if domain_parts else "Online Store"


def _has_price(text: str) -> bool:
    return bool(re.search(r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?', text))


def _is_product_page(title: str, snippet: str, url: str) -> bool:
    combined = f"{title} {snippet}"
    domain = url.split("/")[2] if "://" in url else ""

    if _NON_PRODUCT_PATTERNS.search(combined):
        return False

    if any(d in domain for d in _RETAILER_NAMES):
        return True

    buy_keywords = ["buy", "shop", "price", "$", "for sale", "order",
                    "discount", "deal", "offer", "free shipping"]
    return any(kw in combined.lower() for kw in buy_keywords)


def _extract_price(text: str) -> Optional[float]:
    match = re.search(r'\$\s*(\d+(?:,\d{3})*(?:\.\d{2})?)', text)
    if match:
        return float(match.group(1).replace(',', ''))
    return None


def _infer_brand(title: str, snippet: str, query: str) -> str:
    combined = f"{title} {snippet} {query}"
    brands = [
        "Always", "Kotex", "Stayfree", "Whisper", "Tampax", "Lola", "Dame",
        "Apple", "Samsung", "Sony", "Dell", "Lenovo", "HP", "ASUS",
        "Nike", "Adidas", "New Balance", "Converse", "Puma", "Reebok",
        "Bose", "Sennheiser", "JBL", "Beats",
        "Google", "OnePlus", "Xiaomi", "Oppo", "Vivo",
        "Canon", "Fujifilm", "Nikon", "Panasonic",
        "LG", "Microsoft", "Amazon", "Huggies", "P&G", "Unilever",
    ]
    for brand in brands:
        if brand.lower() in combined.lower():
            return brand
    return "Unknown"


def web_search_products(query: str, max_results: int = 5) -> List[Dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []

    products = []
    seen_domains = set()

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(f"{query} buy", max_results=max_results * 6))
    except Exception:
        return []
    try:
        with DDGS() as ddgs:
            extra = list(ddgs.text(f"where to buy {query}", max_results=max_results * 3))
            results.extend(extra)
    except Exception:
        pass

    for r in results:
        title = r.get("title", "")
        snippet = r.get("body", "")
        url = r.get("href", "")

        if not title or not url:
            continue

        domain = url.split("/")[2] if "://" in url else ""

        if any(excluded in domain for excluded in _EXCLUDED_DOMAINS):
            continue

        if not _is_product_page(title, snippet, url):
            continue

        retailer = _get_retailer(url)

        if retailer in seen_domains:
            continue
        seen_domains.add(retailer)

        price = _extract_price(snippet) or _extract_price(title)
        name = re.sub(r"\s+", " ", title).strip()[:80]

        product = {
            "id": f"web_{uuid.uuid4().hex[:8]}",
            "name": name,
            "brand": _infer_brand(title, snippet, query),
            "retailer": retailer,
            "price": price,
            "specs": {},
            "description": (snippet or title)[:300],
            "purchase_link": url,
            "vector_score": 0.6 if price else 0.5,
            "retrieval_sources": ["web"],
        }
        products.append(product)

        if len(products) >= max_results:
            break

    return products
