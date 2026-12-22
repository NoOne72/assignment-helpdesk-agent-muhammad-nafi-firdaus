"""
Entry point aplikasi FastAPI — IT Helpdesk Assistant.

Alur endpoint utama:
  1. Menerima pertanyaan/permintaan dari user
  2. Meneruskan ke router (router.py) untuk menentukan intent
  3. Router memanggil RAG (rag.py) atau tool (tools.py) sesuai intent
  4. Mengembalikan response terstruktur ke client
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from app.rag import LLMServiceError, build_index
from app.router import handle_query

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Membangun index FAISS sekali saat aplikasi startup (dengan fallback lazy-load)."""
    try:
        await asyncio.to_thread(build_index)
        logger.info("Startup selesai: index FAISS siap digunakan.")
    except Exception as exc:
        logger.warning(
            "Startup build_index gagal (%s). Aplikasi tetap berjalan dan akan mencoba lazy-loading saat request FAQ masuk.",
            exc,
        )
    yield


app = FastAPI(title="IT Helpdesk Assistant API", lifespan=lifespan)


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    status: str
    intent: str
    data: str


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")
@app.get("/health")
async def health():
    """Endpoint sederhana untuk memastikan service berjalan."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Endpoint utama. Menerima pertanyaan bebas dari user (pertanyaan kebijakan/FAQ
    atau permintaan cek status tiket), meneruskannya ke router, dan mengembalikan
    response terstruktur (status, intent, data).
    """
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=400,
            detail="Query tidak boleh kosong.",
        )

    try:
        result = await handle_query(query)
        return AskResponse(**result)
    except LLMServiceError as exc:
        logger.error("LLM service error (HTTP %d): %s", exc.status_code, exc)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error saat memproses /ask: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan internal saat memproses permintaan Anda.",
        ) from exc