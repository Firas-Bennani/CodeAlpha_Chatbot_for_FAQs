"""FastAPI entrypoint for the NovaShop Support chatbot."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .chatbot import Chatbot
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    Suggestion,
    SuggestionsResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("novashop")


# Singleton initialized in the lifespan handler.
_state: dict = {"bot": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the chatbot once at startup and tear nothing down at shutdown."""
    t0 = time.perf_counter()
    logger.info("Loading NovaShop chatbot...")
    bot = Chatbot()
    _state["bot"] = bot
    logger.info(
        "Chatbot ready in %.2fs (faqs=%d)",
        time.perf_counter() - t0,
        len(bot.faqs),
    )
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="NovaShop Support",
    description="Hybrid TF-IDF + semantic FAQ chatbot for e-commerce.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_origin_regex=r"http://localhost(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _bot() -> Chatbot:
    bot = _state["bot"]
    if bot is None:
        raise HTTPException(status_code=503, detail="Chatbot is still warming up.")
    return bot


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Handle one user message and return Nova's reply."""
    bot = _bot()
    result = bot.answer(req.message)
    return ChatResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        matched_question=result.get("matched_question"),
        category=result.get("category"),
        suggestions=[Suggestion(**s) for s in result.get("suggestions", [])],
        typing_delay_ms=result.get("typing_delay_ms", 600),
    )


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Report dataset size and model readiness."""
    bot = _state["bot"]
    if bot is None:
        return HealthResponse(
            status="warming",
            dataset_size=0,
            model_loaded=False,
            embedding_model=config.EMBEDDING_MODEL_NAME,
        )
    return HealthResponse(
        status="ok",
        dataset_size=len(bot.faqs),
        model_loaded=True,
        embedding_model=config.EMBEDDING_MODEL_NAME,
    )


@app.get("/api/suggestions", response_model=SuggestionsResponse)
async def suggestions() -> SuggestionsResponse:
    """Six category-diverse starter questions for the welcome screen."""
    bot = _bot()
    items = bot.starter_suggestions(limit=6)
    return SuggestionsResponse(items=[Suggestion(**s) for s in items])


# --------------------------------------------------------------------------- #
# Static frontend
# --------------------------------------------------------------------------- #
if config.FRONTEND_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(config.FRONTEND_DIR)),
        name="static",
    )

    @app.get("/")
    async def root() -> FileResponse:
        """Serve the chat experience."""
        return FileResponse(config.FRONTEND_DIR / "index.html")
