<div align="center">

# 🛍️ NovaShop Support

### An AI-powered e-commerce FAQ chatbot with hybrid NLP matching

*CodeAlpha Internship — Task 2: Chatbot for FAQs*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.9-154f3c)
![License](https://img.shields.io/badge/License-MIT-1A1A1A)

[Demo](#-demo) • [Features](#-features) • [How it works](#-how-it-works) • [Quickstart](#-quickstart) • [Architecture](#-architecture)

</div>

---

## ✨ Overview

NovaShop Support is a production-grade FAQ chatbot for e-commerce customer service, built from scratch as part of the CodeAlpha Machine Learning internship. It combines classical NLP (TF-IDF + cosine similarity) with modern semantic search (sentence transformers) to deliver fast, accurate answers to customer questions about orders, shipping, returns, payments, and more.

The interface — a cream and terracotta split-screen design — is deliberately crafted to feel like a premium retail brand, not a generic chatbot template.

## 🎯 Features

- **🧠 Hybrid NLP matching engine** — TF-IDF + semantic re-ranking for both keyword precision and paraphrase tolerance
- **📚 1,015 real e-commerce FAQs** across 8 categories (orders, shipping, returns, payments, products, promotions, account, general)
- **🎨 Bespoke chat UI** with typing indicators, quick reply chips, markdown rendering, conversation persistence, and mobile responsiveness
- **🎯 Confidence-aware responses** — high confidence returns clean answers, medium confidence offers alternatives, low confidence suggests human handoff
- **💬 Custom mascot** — Nova, the friendly shopping concierge
- **⚡ Sub-second responses** — pre-computed embeddings, FastAPI async backend

## 🖼️ Demo

> Add a screenshot or GIF here once deployed

## 🧪 How it works

The chatbot uses a **two-stage hybrid matching pipeline**:

1. **Lexical retrieval (TF-IDF + cosine similarity)** — fast vectorization with character n-grams, retrieves top-5 FAQ candidates by keyword overlap
2. **Semantic re-ranking (sentence-transformers/all-MiniLM-L6-v2)** — re-scores those 5 candidates using deep semantic embeddings, catching paraphrases the lexical layer misses
3. **Weighted ensemble** — final score = `0.4 × TF-IDF + 0.6 × semantic`. Confidence buckets:
   - `≥ 0.55` → high confidence, return answer directly
   - `0.35 – 0.55` → medium, return answer with alternatives
   - `< 0.35` → low, fallback message + category chips + human handoff option

NLP preprocessing (NLTK) handles tokenization, stopword removal (preserving negations), and WordNet lemmatization.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Browser (Vanilla JS)                     │
│   ┌─────────────────┐         ┌──────────────────────┐      │
│   │  Brand panel    │         │  Chat surface        │      │
│   │  - Nova mascot  │         │  - Markdown bubbles  │      │
│   │  - Category     │         │  - Typing indicator  │      │
│   │    chips        │         │  - Quick replies     │      │
│   └─────────────────┘         └──────────────────────┘      │
└──────────────────────────────┬──────────────────────────────┘
                               │ POST /api/chat
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  FastAPI Backend (Python 3.12)              │
│                                                             │
│   ┌──────────────────┐    ┌────────────────────────────┐    │
│   │  Preprocessing   │───▶│  Hybrid Matcher            │    │
│   │  (NLTK)          │    │  ├─ TF-IDF Vectorizer      │    │
│   │  - Tokenize      │    │  ├─ Cosine Similarity      │    │
│   │  - Lemmatize     │    │  └─ Semantic Re-ranker     │    │
│   │  - Stopwords     │    │     (MiniLM embeddings)    │    │
│   └──────────────────┘    └────────────────────────────┘    │
│                                       │                     │
│                                       ▼                     │
│              ┌────────────────────────────────┐             │
│              │  faqs.json (1,015 FAQs)        │             │
│              └────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quickstart

### Prerequisites
- Python 3.12 (conda recommended)
- ~500 MB disk space (for models and dataset)

### Installation

```bash
# Clone
git clone https://github.com/Firas-Bennani/CodeAlpha_Chatbot_for_FAQs.git
cd CodeAlpha_Chatbot_for_FAQs

# Create environment
conda create -n novashop python=3.12 -y
conda activate novashop

# Install dependencies
cd backend
pip install -r requirements.txt

# Build the dataset (first run only; downloads ~50 MB)
python scripts/build_dataset.py

# Run the server
uvicorn app.main:app --reload
```

Open **http://localhost:8000** in your browser. Nova will greet you. 👋

### Try these queries
- "where is my order?"
- "how do I return something?"
- "do you accept PayPal?"
- "is there a discount for new customers?"

## 🛠️ Tech stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.12, FastAPI, Uvicorn |
| NLP | NLTK, scikit-learn (TF-IDF), sentence-transformers |
| Frontend | HTML5, CSS3, Vanilla JS (ES Modules), Tailwind CDN, Lucide icons |
| Data | Hugging Face datasets (Bitext retail e-commerce + curated FAQs) |

## 📊 Dataset

The dataset comprises **1,015 unique FAQs** built from:
- **Bitext retail e-commerce dataset** (917 records) — real-world retail chatbot training data
- **Curated FAQs** (98 records) — hand-written gap-fillers for less-covered topics

Categories: orders, shipping, returns, payments, products, promotions, account, general.

## 📁 Project structure

```
novashop-support/
├── backend/
│   ├── app/
│   │   ├── main.py              FastAPI app
│   │   ├── chatbot.py           Matching engine
│   │   ├── preprocessing.py     NLTK pipeline
│   │   ├── data_loader.py       FAQ loading
│   │   ├── schemas.py           Pydantic models
│   │   └── config.py            Settings
│   ├── data/
│   │   └── faqs.json            1,015 FAQs (processed)
│   ├── scripts/
│   │   └── build_dataset.py     Dataset builder
│   ├── tests/
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   ├── js/
│   │   ├── app.js
│   │   └── api.js
│   └── assets/bot-avatar.svg
└── README.md
```

## 🔮 Roadmap (Phase 2)

- [ ] Migrate storage to SQL Server
- [ ] Claude API as LLM fallback with RAG + SSE streaming
- [ ] Multi-turn conversation memory
- [ ] Admin panel with analytics dashboard
- [ ] Human handoff with ticket creation
- [ ] Docker deployment

## 👤 Author

**Firas Bennani** — Software engineer working in medical imaging (radiology) and banking sectors.

- 🎓 CodeAlpha Machine Learning Internship — Task 2
- 💼 Stack: C#, .NET, Blazor, SQL Server, DevExpress

## 📄 License

MIT
