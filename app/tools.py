"""
Modul Tools — fungsi aksi deterministik yang dipanggil router ketika intent
membutuhkan pengecekan data langsung (cek status tiket pada mock_tickets.csv).
"""

import re
from pathlib import Path

import pandas as pd

MOCK_TICKETS_PATH = "data/mock_tickets.csv"

_tickets_df: pd.DataFrame | None = None


def _resolve_tickets_path() -> Path:
    path = Path(MOCK_TICKETS_PATH)
    if path.exists():
        return path
    return Path(__file__).resolve().parent.parent / MOCK_TICKETS_PATH


def _load_tickets() -> pd.DataFrame:
    global _tickets_df
    if _tickets_df is not None:
        return _tickets_df

    tickets_path = _resolve_tickets_path()
    df = pd.read_csv(tickets_path)
    df["ticket_id_norm"] = df["ticket_id"].astype(str).str.strip().str.upper()
    _tickets_df = df
    return _tickets_df


def normalize_ticket_id(ticket_id: str) -> str:
    """
    Menormalisasi berbagai variasi input ticket_id (mis. 'ticket-5', 'TICKET 0005')
    menjadi format baku 'TICKET-XXXX'.
    """
    if not ticket_id:
        return ""
    cleaned = ticket_id.strip().upper()
    match = re.search(r"TICKET[\s\-_]*(\d+)", cleaned, flags=re.IGNORECASE)
    if not match:
        return cleaned
    return f"TICKET-{int(match.group(1)):04d}"


def get_ticket_status(ticket_id: str) -> str:
    """
    Mencari status tiket berdasarkan ticket_id pada data mock_tickets.csv.
    Mengembalikan pesan informatif tanpa membuat aplikasi crash jika tiket tidak ditemukan.
    """
    normalized_id = normalize_ticket_id(ticket_id)
    if not normalized_id:
        return (
            "Nomor tiket belum dicantumkan. Mohon sertakan ID tiket dengan format "
            "TICKET-XXXX (contoh: TICKET-0005)."
        )

    try:
        df = _load_tickets()
    except FileNotFoundError:
        return "Maaf, data tiket tidak ditemukan di server. Silakan hubungi tim IT Support."
    except Exception:
        return "Maaf, terjadi kendala saat membaca data tiket. Silakan coba beberapa saat lagi."

    matched = df[df["ticket_id_norm"] == normalized_id]
    if matched.empty:
        return (
            f"Tiket dengan ID {normalized_id} tidak ditemukan dalam sistem. "
            "Mohon periksa kembali nomor tiket Anda (format: TICKET-XXXX)."
        )

    row = matched.iloc[0]
    return (
        f"Status Tiket {row['ticket_id']}: {row['status']} | "
        f"Pelapor: {row['employee_name']} | "
        f"Kategori: {row['category']} | "
        f"Subjek: {row['subject']} | "
        f"Update Terakhir: {row['last_update']}"
    )