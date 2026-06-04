# 🛍️ ShopSmart AI — Multimodal RAG E-Commerce Product Assistant

An AI-powered shopping assistant that combines **Vision AI**, **Vector Search**, and **LLM** to answer product queries with rich, contextual responses. Upload a product image, ask a question, and get intelligent recommendations.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    Streamlit Web Interface                       │
│  ┌─────────────┐  ┌──────────────────────────────────────────┐  │
│  │ Image Upload │  │ Natural Language Query Input             │  │
│  └──────┬──────┘  └──────────────┬───────────────────────────┘  │
│         │                        │                              │
│         ▼                        │                              │
│  ┌──────────────┐                │                              │
│  │ Gemini Vision │───────┐       │                              │
│  │ (Image → Text)│       │       │                              │
│  └──────────────┘       │       │                              │
│                          ▼       ▼                              │
│              ┌───────────────────────────┐                      │
│              │   Embedding Generation    │                      │
│              │  (sentence-transformers)  │                      │
│              └──────────┬────────────────┘                      │
│                         │                                       │
│         ┌───────────────┼───────────────┐                       │
│         ▼               ▼               ▼                       │
│  ┌─────────────┐ ┌─────────────┐ ┌──────────────┐              │
│  │  Retriever 1 │ │ Retriever 2 │ │  Retriever 3  │              │
│  │ FAISS Vector │ │  Metadata   │ │  Cross-Modal  │              │
│  │   Search     │ │   Filter    │ │   Fusion      │              │
│  └──────┬──────┘ └──────┬──────┘ └──────┬───────┘              │
│         │               │               │                       │
│         └───────────────┼───────────────┘                       │
│                         ▼                                       │
│              ┌───────────────────────┐                          │
│              │     Re-Ranker         │                          │
│              │ (Score Fusion + NLP)  │                          │
│              └──────────┬────────────┘                          │
│                         ▼                                       │
│              ┌───────────────────────┐                          │
│              │   Context Builder     │                          │
│              └──────────┬────────────┘                          │
│                         ▼                                       │
│              ┌───────────────────────┐                          │
│              │   Gemini Flash LLM    │                          │
│              │ (Answer Generation)   │                          │
│              └──────────┬────────────┘                          │
│                         ▼                                       │
│              ┌───────────────────────────────────────────────┐  │
│              │     Rich Response Display                     │  │
│              │  (Product Cards + AI Answer + Sources)        │  │
│              └───────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
project/
├── app.py                  # Main Streamlit app
├── pipeline/
│   ├── __init__.py         # Package init
│   ├── vision.py           # Gemini Vision image-to-text
│   ├── embeddings.py       # Text embedding generation
│   ├── retriever.py        # FAISS + metadata + cross-modal retrieval
│   ├── reranker.py         # Re-ranking logic
│   ├── context_builder.py  # Context construction
│   └── llm.py              # Gemini LLM answer generation
├── data/
│   ├── products.json       # Mock product catalog (20 products)
│   ├── build_index.py      # Script to build FAISS index
│   └── products.index      # Generated FAISS index (after build)
├── .env.example            # Template for environment variables
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.9+
- A [Google AI Studio API Key](https://aistudio.google.com/apikey)

### Step 1: Clone the Repository
```bash
git clone <repo-url>
cd RAGE-commerce
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Set Up API Key
```bash
cp .env.example .env
# Edit .env and add your Google API key:
# GOOGLE_API_KEY=your_actual_api_key_here
```

### Step 4: Build the FAISS Index
```bash
python data/build_index.py
```
This generates embeddings for all 20 products and saves the index to `data/products.index`.

### Step 5: Run the App
```bash
streamlit run app.py
```
The app will open at `http://localhost:8501`.

---

## 🧪 Example Queries to Test

| Query | What It Does |
|-------|-------------|
| "Show me laptops under $1500" | Filters by category + price constraint |
| "What specs does this have?" (with image) | Analyzes uploaded image + retrieves matches |
| "Compare Sony and Bose headphones" | Multi-product comparison |
| "Best camera for beginners" | Category search with recommendation |
| "Similar products under $500" (with image) | Image-based retrieval with price filter |
| "Nike or Adidas sneakers?" | Brand-based filtering + comparison |
| "Show me smartphones with the best camera" | Spec-focused search |

---

## ➕ How to Add More Products

1. Open `data/products.json`
2. Add new product entries following this schema:
```json
{
  "id": "P021",
  "name": "Product Name",
  "category": "laptops|sneakers|headphones|smartphones|cameras",
  "brand": "Brand Name",
  "color": "Color",
  "price": 999.99,
  "specs": {
    "key1": "value1",
    "key2": "value2"
  },
  "description": "Detailed product description.",
  "image_url": "https://example.com/image.jpg",
  "purchase_link": "https://example.com/buy"
}
```
3. Rebuild the FAISS index:
```bash
python data/build_index.py
```
4. Restart the Streamlit app.

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Vision AI | Google Gemini 1.5 Flash |
| LLM | Google Gemini 1.5 Flash |
| Vector DB | FAISS (local) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Language | Python 3.9+ |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
