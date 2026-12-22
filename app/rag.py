"""
Modul RAG — mengubah knowledge base menjadi embedding, menyimpannya ke FAISS,
melakukan semantic search, lalu menghasilkan jawaban menggunakan LLM.
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

KNOWLEDGE_BASE_PATH = "data/it_helpdesk_knowledge_base.csv"
DEFAULT_GENERATION_MODEL = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
MIN_SIMILARITY_SCORE = 0.40

_client: genai.Client | None = None
_index: faiss.Index | None = None
_documents: list[str] | None = None
_df: pd.DataFrame | None = None


class LLMServiceError(Exception):
    """Exception khusus untuk error pemanggilan Gemini API agar HTTP status tetap transparan."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def get_generation_model() -> str:
    return (
        os.environ.get("GEMINI_MODEL", DEFAULT_GENERATION_MODEL).strip()
        or DEFAULT_GENERATION_MODEL
    )


def get_embedding_model() -> str:
    return (
        os.environ.get("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )


def get_gemini_client() -> genai.Client:
    """Inisialisasi client Gemini secara lazy agar aman saat import modul."""
    global _client
    if _client is not None:
        return _client

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMServiceError(
            "GEMINI_API_KEY belum dikonfigurasi pada environment variables (.env).",
            status_code=500,
        )

    _client = genai.Client(api_key=api_key)
    return _client


def classify_llm_error(exc: Exception, context: str) -> LLMServiceError:
    """Memetakan error upstream Gemini ke HTTP 503 (busy/quota/timeout) atau 502 (gateway/model error)."""
    if isinstance(exc, LLMServiceError):
        return exc

    raw_msg = str(exc)
    lower_msg = raw_msg.lower()
    exc_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    is_unavailable = exc_code in (429, 503, 504) or any(
        token in lower_msg
        for token in (
            "503",
            "429",
            "unavailable",
            "overloaded",
            "resource_exhausted",
            "quota",
            "rate limit",
            "timeout",
            "timed out",
        )
    )
    status_code = 503 if is_unavailable else 502
    return LLMServiceError(f"{context}: {raw_msg}", status_code=status_code)


def _resolve_kb_path() -> Path:
    path = Path(KNOWLEDGE_BASE_PATH)
    if path.exists():
        return path
    return Path(__file__).resolve().parent.parent / KNOWLEDGE_BASE_PATH


def _get_embedding(text: str) -> list[float]:
    client = get_gemini_client()
    model = get_embedding_model()
    try:
        result = client.models.embed_content(
            model=model,
            contents=text,
        )
        return result.embeddings[0].values
    except Exception as exc:
        raise classify_llm_error(
            exc, f"Gagal membuat embedding dengan model '{model}'"
        ) from exc


def _get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    client = get_gemini_client()
    model = get_embedding_model()
    try:
        result = client.models.embed_content(
            model=model,
            contents=texts,
        )
        return [emb.values for emb in result.embeddings]
    except Exception as exc:
        raise classify_llm_error(
            exc, f"Gagal membuat batch embedding dengan model '{model}'"
        ) from exc


def build_index(force_rebuild: bool = False) -> None:
    """
    Memuat knowledge base CSV, membentuk unit teks retrievable,
    membuat embedding, dan menyimpannya ke index FAISS (cosine similarity).
    """
    global _index, _documents, _df

    if (
        _index is not None
        and _documents is not None
        and _df is not None
        and not force_rebuild
    ):
        return

    kb_path = _resolve_kb_path()
    if not kb_path.exists():
        raise FileNotFoundError(f"File knowledge base tidak ditemukan di: {kb_path}")

    df = pd.read_csv(kb_path)
    required_cols = {"faq_id", "category", "question", "answer"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib pada knowledge base tidak lengkap: {missing}")

    documents = [
        (
            f"Kategori: {row['category']}\n"
            f"Pertanyaan: {row['question']}\n"
            f"Jawaban: {row['answer']}"
        )
        for _, row in df.iterrows()
    ]

    embeddings = _get_embeddings_batch(documents)
    matrix = np.ascontiguousarray(np.array(embeddings, dtype=np.float32))
    faiss.normalize_L2(matrix)

    dim = matrix.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    _df = df
    _documents = documents
    _index = index
    logger.info(
        "FAISS index berhasil dibangun: %d dokumen (dim=%d).", len(documents), dim
    )


def semantic_search(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """
    Menjalankan semantic search pada index FAISS dan mengembalikan top_k
    dokumen paling relevan beserta skor cosine similarity-nya.
    """
    if _index is None or _documents is None or _df is None:
        build_index()

    query_embedding = _get_embedding(query)
    query_vec = np.ascontiguousarray(np.array([query_embedding], dtype=np.float32))
    faiss.normalize_L2(query_vec)

    k = min(top_k, _index.ntotal)
    scores, indices = _index.search(query_vec, k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        row = _df.iloc[int(idx)]
        results.append(
            {
                "faq_id": int(row["faq_id"]),
                "category": str(row["category"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "document": _documents[int(idx)],
                "score": float(score),
            }
        )
    return results


def _build_rag_prompt(query: str, retrieved_docs: list[dict[str, Any]]) -> str:
    context_blocks = [
        f"[Referensi {i + 1}]\n{doc['document']}"
        for i, doc in enumerate(retrieved_docs)
    ]
    context_text = "\n\n".join(context_blocks)

    return f"""[PERSONA]
Anda adalah asisten AI internal dari tim People & IT Operations perusahaan yang ramah, profesional, akurat, dan menjawab dalam Bahasa Indonesia.

[TASK]
Jawab pertanyaan karyawan HANYA berdasarkan informasi yang tersedia pada bagian [CONTEXT] di bawah ini.
- Jangan mengarang, menambahkan kebijakan di luar [CONTEXT], atau berasumsi sendiri.
- Jika informasi yang ditanyakan tidak tersedia di dalam [CONTEXT], sampaikan dengan sopan bahwa informasi tersebut belum tersedia di basis pengetahuan internal dan sarankan karyawan menghubungi tim HR atau IT Support secara langsung.

[CONTEXT]
{context_text}

[FORMAT]
- Berikan jawaban yang jelas, ringkas, dan langsung menjawab inti pertanyaan.
- Gunakan poin-poin jika jawaban berupa langkah-langkah atau beberapa ketentuan.
- Jangan menyebutkan kata "context", "referensi", "FAISS", atau "dokumen" dalam jawaban Anda.

Pertanyaan Karyawan: {query}
Jawaban:"""


def _answer_from_knowledge_base_sync(query: str) -> str:
    retrieved = semantic_search(query, top_k=3)
    if not retrieved or retrieved[0]["score"] < MIN_SIMILARITY_SCORE:
        return (
            "Maaf, informasi yang Anda tanyakan belum ditemukan pada basis pengetahuan "
            "IT & People Operations. Silakan hubungi tim HR atau IT Support untuk bantuan lebih lanjut."
        )

    prompt = _build_rag_prompt(query, retrieved)
    client = get_gemini_client()
    model = get_generation_model()

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
    except Exception as exc:
        raise classify_llm_error(
            exc, f"Gagal menghasilkan jawaban RAG dengan model '{model}'"
        ) from exc

    if not response or not getattr(response, "text", None):
        raise LLMServiceError(
            f"Model '{model}' mengembalikan respons kosong saat menjawab FAQ.",
            status_code=502,
        )

    return response.text.strip()


async def answer_from_knowledge_base(query: str) -> str:
    """
    Fungsi yang dipanggil router.py ketika intent = 'faq'.
    Menjalankan semantic search, menyusun prompt (Persona/Task/Context/Format),
    lalu memanggil LLM untuk menghasilkan jawaban.
    """
    return await asyncio.to_thread(_answer_from_knowledge_base_sync, query)