"""
Router — menentukan apakah query user butuh RAG (informasi/kebijakan),
tool call (cek status tiket), atau berada di luar cakupan (unknown).
"""

import asyncio
import logging
import re

from google.genai import types

from app.rag import (
    answer_from_knowledge_base,
    get_gemini_client,
    get_generation_model,
)
from app.tools import get_ticket_status

logger = logging.getLogger(__name__)

VALID_INTENTS = {"faq", "ticket_status", "unknown"}

_TICKET_STATUS_KEYWORDS = (
    "status tiket",
    "cek tiket",
    "cek status",
    "progres tiket",
    "progress tiket",
    "lacak tiket",
    "track tiket",
    "perkembangan tiket",
    "tiket saya",
    "ticket status",
    "check ticket",
)

_HOWTO_PATTERNS = (
    "bagaimana cara",
    "gimana cara",
    "cara mengajukan",
    "cara membuat",
    "prosedur",
    "syarat",
)

_FAQ_KEYWORDS = (
    "cuti",
    "absen",
    "absensi",
    "izin sakit",
    "sakit",
    "vpn",
    "password",
    "kata sandi",
    "login",
    "email",
    "akses",
    "laptop",
    "perangkat",
    "equipment",
    "mouse",
    "monitor",
    "software",
    "resign",
    "onboarding",
    "karyawan baru",
    "slip gaji",
    "gaji",
    "rekening",
    "asuransi",
    "reimburse",
    "reimbursement",
    "atasan",
    "hybrid",
    "wfh",
    "jam kerja",
    "lembur",
    "melahirkan",
    "paternity",
    "google workspace",
    "komunikasi internal",
    "pelatihan",
    "kebijakan",
    "hr",
    "it support",
)


def extract_ticket_id(query: str) -> str:
    """
    Mengekstrak dan menormalisasi ticket_id dari teks query ke format 'TICKET-XXXX'.
    Contoh: 'ticket-5' -> 'TICKET-0005', 'TICKET 0042' -> 'TICKET-0042'.
    """
    if not query:
        return ""

    match = re.search(r"\bTICKET[\s\-_]*(\d{1,6})\b", query, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"TICKET[\s\-_]*(\d{1,6})", query, flags=re.IGNORECASE)
    if not match:
        return ""

    return f"TICKET-{int(match.group(1)):04d}"


def _keyword_fallback_intent(query: str) -> str:
    """Fallback klasifikasi berbasis regex/keyword bila LLM router gagal atau output tidak valid."""
    lower_q = query.lower().strip()

    if extract_ticket_id(query):
        return "ticket_status"

    is_howto = any(pattern in lower_q for pattern in _HOWTO_PATTERNS)
    if any(kw in lower_q for kw in _TICKET_STATUS_KEYWORDS) and not is_howto:
        return "ticket_status"

    if any(kw in lower_q for kw in _FAQ_KEYWORDS):
        return "faq"

    return "unknown"


def _detect_intent_with_llm_sync(query: str) -> str:
    client = get_gemini_client()
    model = get_generation_model()

    prompt = f"""Anda adalah classifier intent untuk AI Helpdesk Assistant tim People & IT Operations perusahaan.
Klasifikasikan pertanyaan pengguna ke dalam TEPAT SATU kategori berikut:

1. ticket_status
   Gunakan jika pengguna ingin mengecek status, progres, atau detail tiket IT tertentu (baik menyebut kode seperti TICKET-XXXX maupun menanyakan status tiket miliknya).

2. faq
   Gunakan jika pengguna menanyakan informasi umum, prosedur, atau kebijakan perusahaan terkait HR & IT (cuti, absensi, izin sakit, reset password, VPN, akses sistem, perangkat/laptop, onboarding, slip gaji, rekening, asuransi, reimbursement, kebijakan kerja/lembur/hybrid, atau tools kolaborasi). Termasuk pertanyaan tentang cara mengajukan tiket baru.

3. unknown
   Gunakan jika pertanyaan ambigu, tidak jelas maksudnya, atau berada di luar cakupan People & IT Operations perusahaan (misalnya cuaca, resep masakan, olahraga, saham, hiburan, atau pertanyaan umum lainnya).

Aturan output:
- Jawab HANYA dengan satu kata persis: faq, ticket_status, atau unknown.
- Jangan tambahkan penjelasan atau tanda baca lain.

Pertanyaan: {query}
Kategori:"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    raw = (getattr(response, "text", None) or "").strip().lower()
    cleaned = re.sub(r"[^a-z_]", "", raw)
    return cleaned


async def detect_intent(query: str) -> str:
    """
    Menentukan intent query menggunakan Gemini LLM sebagai classifier utama,
    dengan keyword/regex baseline sebagai fallback jika LLM gagal atau output tidak valid.
    """
    try:
        intent = await asyncio.to_thread(_detect_intent_with_llm_sync, query)
        if intent in VALID_INTENTS:
            return intent

        logger.warning(
            "Output intent LLM tidak valid (%r) untuk query %r; beralih ke keyword fallback.",
            intent,
            query,
        )
    except Exception as exc:
        logger.warning(
            "LLM intent detection gagal (%s); beralih ke keyword/regex fallback.",
            exc,
        )

    return _keyword_fallback_intent(query)


async def handle_query(query: str) -> dict:
    """
    Fungsi utama yang dipanggil oleh endpoint /ask.
    Menjalankan intent detection, lalu merutekan ke RAG, tool call, atau fallback unknown.
    """
    intent = await detect_intent(query)

    if intent == "ticket_status":
        ticket_id = extract_ticket_id(query)
        if not ticket_id:
            return {
                "status": "error",
                "intent": "ticket_status",
                "data": (
                    "Mohon sertakan nomor tiket yang ingin dicek dengan format "
                    "TICKET-XXXX (contoh: TICKET-0005)."
                ),
            }
        data = get_ticket_status(ticket_id)
        return {"status": "success", "intent": "ticket_status", "data": data}

    if intent == "faq":
        data = await answer_from_knowledge_base(query)
        return {"status": "success", "intent": "faq", "data": data}

    return {
        "status": "error",
        "intent": "unknown",
        "data": (
            "Maaf, pertanyaan Anda berada di luar cakupan layanan IT & People Operations "
            "Helpdesk atau belum dapat saya pahami. Anda dapat menanyakan kebijakan HR/IT "
            "atau mengecek status tiket dengan format TICKET-XXXX."
        ),
    }