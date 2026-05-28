# NovaShop Support — Backend

FastAPI service that powers Nova, the NovaShop shopping concierge.

## Layout

```
backend/
├── app/
│   ├── main.py            # FastAPI app, CORS, static mount, lifespan warmup
│   ├── chatbot.py         # Hybrid TF-IDF + sentence-transformers engine
│   ├── preprocessing.py   # NLTK pipeline (tokenize / stopwords / lemmatize)
│   ├── data_loader.py     # Load / save faqs.json
│   ├── schemas.py         # Pydantic request/response models
│   └── config.py          # Thresholds, weights, paths, model name
├── data/
│   ├── faqs.json          # Generated FAQ corpus (250–500 records)
│   └── raw/               # HuggingFace download cache (gitignored)
├── scripts/
│   └── build_dataset.py   # Download → normalize → categorize → dedupe
├── tests/
└── requirements.txt
```

## Running

```bash
pip install -r requirements.txt
python scripts/build_dataset.py
uvicorn app.main:app --reload
```

## Key tunables (`app/config.py`)

| Constant                       | Default | Purpose                                   |
| ------------------------------ | ------- | ----------------------------------------- |
| `TFIDF_WEIGHT`                 | `0.4`   | Lexical weight in combined score          |
| `SEMANTIC_WEIGHT`              | `0.6`   | Semantic weight in combined score         |
| `HIGH_CONFIDENCE_THRESHOLD`    | `0.55`  | ≥ this returns a direct answer            |
| `MEDIUM_CONFIDENCE_THRESHOLD`  | `0.35`  | ≥ this returns "I think you mean…"        |
| `TOP_K_CANDIDATES`             | `5`     | Lexical candidates fed to the re-ranker   |
| `EMBEDDING_MODEL_NAME`         | `all-MiniLM-L6-v2` | sentence-transformers model    |

## Testing

```bash
pytest -v
```

`test_preprocessing.py` is hermetic. `test_chatbot.py` loads the embedding model — it auto-skips if the model can't be downloaded.

## Logging

Every chat request logs the query, matched question, score, and confidence to stdout:

```
2026-05-28 10:22:14 INFO novashop query='where is my package?' matched='How can I track my order?' score=0.812 confidence=high
```

Useful for evaluating recall during dataset iteration.
