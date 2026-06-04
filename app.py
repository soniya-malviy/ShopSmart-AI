import streamlit as st
import os
from dotenv import load_dotenv
from PIL import Image
import io

load_dotenv()

from pipeline.vision import analyze_image, configure_vision_model
from pipeline.embeddings import get_embedding_model
from pipeline.retriever import ProductRetriever
from pipeline.reranker import rerank_results
from pipeline.context_builder import build_context, build_product_cards
from pipeline.llm import generate_answer, configure_llm

st.set_page_config(
    page_title="ShopSmart AI",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
    background: #0a0a14;
}

.main-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2rem 2rem;
    border-radius: 20px;
    margin-bottom: 1.5rem;
    text-align: center;
}
.main-header h1 {
    color: #ffffff;
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: 0.25rem;
    letter-spacing: -0.02em;
}
.main-header p {
    color: rgba(255, 255, 255, 0.6);
    font-size: 0.95rem;
    font-weight: 300;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e0e0ff !important;
    font-size: 0.9rem;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: rgba(224, 224, 255, 0.7) !important;
    font-size: 0.85rem;
}

.upload-area {
    background: linear-gradient(145deg, #1a1a2e 0%, #1e1e38 100%);
    border: 1px dashed rgba(106, 90, 205, 0.4);
    border-radius: 16px;
    padding: 2rem 1rem;
    text-align: center;
}

.product-card {
    background: linear-gradient(145deg, #1e1e2f 0%, #2a2a40 100%);
    border: 1px solid rgba(106, 90, 205, 0.2);
    border-radius: 16px;
    padding: 1.25rem;
    margin-bottom: 0.75rem;
    transition: all 0.3s ease;
}
.product-card:hover {
    border-color: rgba(106, 90, 205, 0.5);
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(108, 92, 231, 0.12);
}
.product-card h4 {
    color: #e0e0ff;
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
    line-height: 1.3;
}
.product-card .price {
    color: #a29bfe;
    font-size: 1.3rem;
    font-weight: 800;
    margin: 0.3rem 0;
}
.product-card .brand-tag {
    display: inline-block;
    background: rgba(106, 90, 205, 0.2);
    color: #a29bfe;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.3rem;
}
.product-card .cat-tag {
    display: inline-block;
    background: rgba(253, 121, 168, 0.15);
    color: #fd79a8;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}
.product-card .retailer-tag {
    display: inline-block;
    background: rgba(0, 206, 201, 0.12);
    color: #00cec9;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}
.product-card .desc {
    color: rgba(224, 224, 255, 0.55);
    font-size: 0.82rem;
    margin: 0.3rem 0;
    line-height: 1.4;
}
.product-card .buy-btn {
    display: inline-block;
    background: linear-gradient(135deg, #6c5ce7, #a29bfe);
    color: white !important;
    padding: 0.4rem 1.1rem;
    border-radius: 10px;
    text-decoration: none;
    font-weight: 600;
    font-size: 0.8rem;
    transition: all 0.3s ease;
    border: none;
    cursor: pointer;
}
.product-card .buy-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(108, 92, 231, 0.35);
}

.response-box {
    background: linear-gradient(145deg, #1a1a2e 0%, #1e1e38 100%);
    border: 1px solid rgba(106, 90, 205, 0.2);
    border-radius: 20px;
    padding: 1.5rem 2rem;
    margin-top: 1rem;
    color: rgba(224, 224, 255, 0.9);
    font-size: 0.95rem;
    line-height: 1.6;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: rgba(0, 206, 201, 0.1);
    color: #00cec9;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}

.stButton > button {
    background: linear-gradient(135deg, #6c5ce7 0%, #a29bfe 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.5rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(108, 92, 231, 0.3) !important;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(106, 90, 205, 0.3), transparent);
    margin: 1.5rem 0;
    border: none;
}

.image-check {
    color: #00cec9;
    font-size: 0.85rem;
    font-weight: 500;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

if "retriever" not in st.session_state:
    try:
        st.session_state.retriever = ProductRetriever()
    except FileNotFoundError as e:
        st.error(f"⚠️ {str(e)}")
        st.stop()

if "vision_model" not in st.session_state:
    try:
        st.session_state.vision_model = configure_vision_model()
    except ValueError:
        st.session_state.vision_model = None

if "llm_model" not in st.session_state:
    try:
        st.session_state.llm_model = configure_llm()
    except ValueError:
        st.session_state.llm_model = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = get_embedding_model()

if "show_full_image" not in st.session_state:
    st.session_state.show_full_image = False

st.markdown("""
<div class="main-header">
    <h1>🛍️ ShopSmart AI</h1>
    <p>Snap a photo or describe what you're looking for — we'll find it for you</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Connection")
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        st.markdown('<span class="status-pill">🟢 Connected</span>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ Set GROQ_API_KEY in .env file")

    st.markdown("---")
    st.markdown("### How to use")
    st.markdown("""
    1. **Upload** a product photo
    2. **Type** what you want to know
    3. **Search** and get answers
    """)

    st.markdown("---")
    st.markdown("### Try asking")
    st.markdown("""
    - *"Laptops under $1500"*
    - *"Compare Sony and Bose headphones"*
    - *"Best camera for beginners"*
    - *"Find this product online"*
    """)

st.markdown("### 📸 Upload Photo")
uploaded_file = st.file_uploader(
    "Upload an image of the product you're looking for",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

image_description = None
if uploaded_file:
    image = Image.open(uploaded_file)
    col_thumb, col_btn = st.columns([1, 3])
    with col_thumb:
        st.image(image, width=200)
    with col_btn:
        st.markdown("&nbsp;")
        btn_label = "🗕 Hide image" if st.session_state.show_full_image else "🖼️ View full image"
        if st.button(btn_label, use_container_width=False):
            st.session_state.show_full_image = not st.session_state.show_full_image
    if st.session_state.get("show_full_image"):
        st.image(image, use_container_width=True)

st.markdown("### 💬 What do you want to know?")
user_query = st.text_area(
    "Ask a question about the product",
    placeholder="e.g., How much does it cost? Where can I buy it? What are the specs?",
    height=100,
    label_visibility="collapsed",
)

sl_col1, _ = st.columns([1, 2])
with sl_col1:
    num_results = st.slider("Results", min_value=1, max_value=10, value=5, label_visibility="collapsed")

search_clicked = st.button("🔍 Search", use_container_width=True)

if search_clicked and user_query:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if uploaded_file:
        with st.spinner("Analyzing your image..."):
            try:
                uploaded_file.seek(0)
                image = Image.open(uploaded_file)
                image_description = analyze_image(image, st.session_state.vision_model)
                st.markdown('<div class="image-check">✅ Image analyzed</div>', unsafe_allow_html=True)
            except Exception as e:
                st.warning(f"⚠️ Image analysis failed. Continuing with text-only search.")
                image_description = None

    with st.spinner("Searching for products..."):
        try:
            candidates = st.session_state.retriever.retrieve(
                user_query=user_query,
                image_description=image_description,
                top_k=num_results * 2,
            )
        except Exception as e:
            st.error(f"❌ Search error: {str(e)}")
            st.stop()

    with st.spinner("Finding the best matches..."):
        max_price = st.session_state.retriever._parse_price_constraint(user_query)
        ranked_products = rerank_results(
            candidates=candidates,
            user_query=user_query,
            image_description=image_description,
            max_price=max_price,
            top_k=num_results,
        )

    context = build_context(ranked_products, user_query, image_description)

    with st.spinner("Generating answer..."):
        try:
            llm_response = generate_answer(context, user_query, st.session_state.llm_model)
        except Exception as e:
            llm_response = f"⚠️ Could not generate response: {str(e)}"

    st.markdown(f'<div class="response-box">{llm_response}</div>', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown(f"### 🏆 Top Matches")

    product_cards = build_product_cards(ranked_products)

    cols = st.columns(min(len(product_cards), 3))
    for i, card in enumerate(product_cards):
        with cols[i % 3]:
            specs_html = ""
            for key, val in list(card["specs"].items())[:3]:
                specs_html += f"<span style='color:rgba(224,224,255,0.5); font-size:0.78rem; display:block;'>• {key.replace('_', ' ').title()}: {val}</span>"

            price_display = f'<div class="price">${card["price"]:,.2f}</div>' if card['price'] else ""
            retailer = card.get('retailer')
            retailer_tag = f'<span class="retailer-tag">{retailer}</span>' if retailer else ''
            category_tag = f'<span class="cat-tag">{card["category"]}</span>' if card.get("category") else ''
            buy_label = f'Buy from {retailer}' if retailer else 'View Product'

            card_html = (
                f'<div class="product-card">'
                f'<div><span class="brand-tag">{card["brand"]}</span>{category_tag}{retailer_tag}</div>'
                f'<h4>{card["name"][:60]}</h4>'
                f'{price_display}'
                f'<div class="desc">{card["description"][:100]}</div>'
                f'<div style="margin-top:0.5rem;">{specs_html}</div>'
                f'<div style="margin-top:0.75rem;">'
                f'<a href="{card["purchase_link"]}" target="_blank" class="buy-btn">🛒 {buy_label}</a>'
                f'</div></div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

elif search_clicked and not user_query:
    st.warning("💬 Please enter a question to search.")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: rgba(224,224,255,0.25); font-size: 0.75rem; padding: 1rem;">
    <p>ShopSmart AI — Product Assistant</p>
</div>
""", unsafe_allow_html=True)
