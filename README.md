# IT Helpdesk Assistant — End-to-End RAG & Mini-Agent API

Prototype backend API **AI Helpdesk Assistant** untuk tim People & IT Operations yang mengintegrasikan **Retrieval-Augmented Generation (RAG)** dan **workflow routing sederhana (mini-agent + tool calling)** dalam satu layanan FastAPI, dengan konfigurasi API key melalui *environment variables* dan dikemas dalam container Docker.

---

## 1. Problem Statement

### Objective
Tim People & IT Operations menerima ratusan pertanyaan berulang dari karyawan setiap hari—mulai dari kebijakan perusahaan hingga pengecekan progres tiket IT. Proyek ini bertujuan membangun prototype backend API asisten AI internal yang mampu:
1. Menjawab pertanyaan kebijakan dan prosedur umum secara otomatis dan akurat berbasis *knowledge base* menggunakan **RAG**.
2. Mengenali permintaan yang membutuhkan aksi pengecekan data spesifik (status tiket IT) lalu mengeksekusi **tool call** deterministik, bukan pencarian semantik.
3. Mengemas seluruh layanan ke dalam container Docker agar siap dijalankan secara konsisten di berbagai lingkungan.

### Dua Jenis Permintaan User
1. **Pertanyaan Informasi / Kebijakan Umum (`faq`)** — Ditangani oleh **RAG System** (`app/rag.py`) terhadap `data/it_helpdesk_knowledge_base.csv`.
   * *Contoh:* `"Berapa jatah cuti tahunan karyawan tetap?"`, `"Bagaimana cara reset password VPN perusahaan?"`, `"Bagaimana cara mendapatkan akses ke sistem internal baru?"`
2. **Permintaan Cek Data Spesifik / Aksi (`ticket_status`)** — Ditangani oleh **Tool Call** (`app/tools.py`) terhadap `data/mock_tickets.csv`.
   * *Contoh:* `"Apa status tiket TICKET-0005 saya?"`, `"Tolong cek status ticket-5 saya"`, `"Apa status tiket TICKET-0042 saya?"`

*(Selain dua kategori utama di atas, sistem juga menangani permintaan ambigu atau di luar cakupan People & IT Operations melalui intent fallback `unknown`.)*

### Batasan & Asumsi
* **Sumber Data Statis:** Seluruh jawaban FAQ mengacu eksklusif pada `data/it_helpdesk_knowledge_base.csv` (31 entri FAQ dalam 6 kategori) dan pengecekan tiket mengacu pada `data/mock_tickets.csv` (15 tiket, `TICKET-0001` s.d. `TICKET-0015`).
* **Format ID Tiket:** Format baku ID tiket adalah `TICKET-XXXX`. Sistem melakukan normalisasi otomatis untuk variasi penulisan ringan (misalnya `ticket-5` dinormalisasi menjadi `TICKET-0005`).
* **Tanpa Autentikasi & Memori Percakapan:** Prototype bersifat *stateless* (*single-turn*) dan belum menerapkan sistem login/otorisasi pengguna.
* **Lingkup Deployment:** Aplikasi dikemas dan diuji secara lokal dalam satu container Docker tanpa Docker Compose maupun deployment ke cloud.

---

## 2. Desain Workflow & Arsitektur Sistem

### Alur Sistem End-to-End

```text
User / Client
   │  POST /ask  {"query": "..."}
   ▼
FastAPI Layer (app/main.py)
   │  - Validasi input (tolak query kosong -> HTTP 400)
   │  - Penanganan error upstream LLM secara transparan (HTTP 502 / 503)
   ▼
Router & Intent Detection (app/router.py)
   │  - Primary: Gemini LLM Classifier (temperature = 0)
   │  - Fallback: Regex & Keyword Baseline (jika LLM gagal / output tidak valid)
   │
   ├── intent == "faq" ──► RAG Pipeline (app/rag.py)
   │                         1. Embedding query (gemini-embedding-001)
   │                         2. FAISS Semantic Search (IndexFlatIP + L2 norm, top_k = 3)
   │                         3. Filter ambang kemiripan minimum (MIN_SIMILARITY_SCORE)
   │                         4. Prompt terstruktur (Persona / Task / Context / Format)
   │                         5. Generasi jawaban melalui Gemini LLM
   │
   ├── intent == "ticket_status" ──► Tool Call Pipeline (app/tools.py)
   │                                   1. Ekstraksi & normalisasi ticket_id (TICKET-XXXX)
   │                                   2. Lookup eksak pada data/mock_tickets.csv
   │                                   3. Format detail tiket atau pesan "tidak ditemukan"
   │
   └── intent == "unknown" ──► Fallback Out-of-Scope
                                 Mengembalikan status "error" dengan pesan penolakan sopan
   ▼
Structured JSON Response (AskResponse: status, intent, data)
   ▼
User / Client
```

### Kriteria Pembedaan Intent

| Intent | Kriteria Deteksi | Komponen Tujuan | Contoh Query |
| :--- | :--- | :--- | :--- |
| **`faq`** | Pertanyaan mengenai informasi umum, aturan, hak karyawan, atau prosedur HR & IT (cuti, absensi, password/VPN, perangkat, onboarding, gaji/reimbursement, kebijakan kerja, tools kolaborasi)—termasuk pertanyaan *cara mengajukan* tiket baru. | `app/rag.py` (`answer_from_knowledge_base`) | *"Berapa jatah cuti tahunan karyawan tetap?"*, *"Bagaimana cara mendapatkan akses ke sistem internal baru?"* |
| **`ticket_status`** | Permintaan untuk memeriksa status, progres, atau detail tiket IT spesifik (baik mencantumkan kode tiket seperti `TICKET-0005` / `ticket-5` maupun menanyakan status tiket milik sendiri). | `app/tools.py` (`get_ticket_status`) | *"Tolong cek status ticket-5 saya"*, *"Apa status tiket TICKET-0042 saya?"* |
| **`unknown`** | Query ambigu, tidak memiliki maksud yang jelas, atau berada di luar domain People & IT Operations (misalnya resep masakan, cuaca, hiburan, saham). | Fallback pada `app/router.py` | *"Bagaimana resep membuat nasi goreng spesial?"* |

### Keputusan Teknis Utama
* **Index FAISS di Memori saat Startup:** Index dibangun sekali menggunakan FastAPI `lifespan` (dengan mekanisme *lazy-loading* cadangan jika startup gagal) dan memakai `IndexFlatIP` dengan vektor ternormalisasi L2 agar pencarian berbasis *cosine similarity*.
* **Transparansi Error Handling:** Query kosong mengembalikan HTTP `400`, error layanan/kuota Gemini mengembalikan HTTP `502`/`503` secara transparan untuk memudahkan debugging dan penggantian model via `.env`, sementara tiket tidak ditemukan atau query `unknown` tetap ditangani tanpa membuat server *crash*.

---

## 3. Struktur Project

```text
it-helpdesk-assignment/
├── app/
│   ├── main.py          # Entry point FastAPI, lifespan FAISS, endpoint /health & /ask
│   ├── router.py        # Intent detection (Gemini LLM + keyword fallback) & ekstraksi ticket_id
│   ├── rag.py           # Embedding, FAISS index, semantic search, prompt & LLM generation
│   └── tools.py         # Tool call pencarian status tiket deterministik pada mock_tickets.csv
├── data/
│   ├── it_helpdesk_knowledge_base.csv   # 31 FAQ People & IT Operations
│   └── mock_tickets.csv                 # 15 data mock tiket IT (TICKET-0001 s.d. TICKET-0015)
├── Dockerfile           # Konfigurasi container image (python:3.11-slim + uvicorn)
├── .dockerignore        # Mencegah .env, .git, dan .venv masuk ke Docker image
├── .gitignore           # Memastikan .env asli tidak ter-commit ke repository
├── .env.example         # Template environment variables (tanpa API key asli)
├── requirements.txt     # Daftar dependensi Python
└── README.md            # Dokumentasi proyek & hasil pengujian
```

---

## 4. Konfigurasi & Cara Menjalankan Aplikasi

### A. Menyiapkan Environment Variables
Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` menggunakan API key Gemini Anda sendiri. **Jangan pernah melakukan commit terhadap file `.env` asli.**

```bash
# macOS / Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

Isi variabel pada `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.6-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```
*(Variabel `GEMINI_MODEL` dan `GEMINI_EMBEDDING_MODEL` bersifat opsional dan dapat disesuaikan dengan model yang aktif pada API key Anda tanpa mengubah kode.)*

### B. Menjalankan Secara Lokal (Tanpa Docker)

1. Buat dan aktifkan *virtual environment*, lalu install dependensi:
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Jalankan server FastAPI:
   ```bash
   uvicorn app.main:app --reload
   ```
3. Pastikan log startup menampilkan `FAISS index berhasil dibangun: 31 dokumen (dim=3072).` dan server berjalan di `http://127.0.0.1:8000`.

### C. Menjalankan Menggunakan Docker

1. Build Docker image dari root project:
   ```bash
   docker build -t it-helpdesk-assistant .
   ```
2. Jalankan container dengan menyuntikkan API key melalui `--env-file .env`:
   ```bash
   docker run --rm -p 8000:8000 --env-file .env it-helpdesk-assistant
   ```
3. Endpoint dapat diakses dari luar container pada `http://localhost:8000`.

### D. Menguji Endpoint
* **Swagger UI (Browser):** Buka `http://localhost:8000/docs` untuk menguji `GET /health` dan `POST /ask` secara interaktif.
* **cURL:**
  ```bash
  curl -X GET http://localhost:8000/health

  curl -X POST http://localhost:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"query": "Berapa jatah cuti tahunan karyawan tetap?"}'
  ```
* **PowerShell:**
  ```powershell
  Invoke-RestMethod -Uri "http://localhost:8000/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body '{"query": "Berapa jatah cuti tahunan karyawan tetap?"}'
  ```

---

## 5. Hasil Pengujian (5 Skenario) & Observasi

Pengujian dilakukan terhadap endpoint `POST /ask` menggunakan 5 skenario yang mencakup 2 query RAG, 2 query tool call (termasuk 1 `ticket_id` yang tidak terdaftar), dan 1 query di luar cakupan.

### Ringkasan Hasil Pengujian

| No | Kategori Skenario | Input Query | Expected Intent | Actual Intent | HTTP / Status | Routing Tepat? | Observasi |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | RAG — Kebijakan HR | `"Berapa jatah cuti tahunan karyawan tetap?"` | `faq` | `faq` | `200` / `success` | Ya | Router mengarahkan ke RAG; jawaban akurat memuat 12 hari cuti tahunan dan masa kerja minimal 3 bulan sesuai `faq_id=1` tanpa halusinasi. |
| 2 | RAG — Kebijakan IT *(jebakan kata tiket)* | `"Bagaimana cara mendapatkan akses ke sistem internal baru?"` | `faq` | `faq` | `200` / `success` | Ya | Router tepat memilih RAG (bukan `ticket_status`); jawaban merinci prosedur pengajuan lewat tiket IT, persetujuan atasan, dan estimasi 1–2 hari kerja sesuai `faq_id=10`. |
| 3 | Tool Call — Tiket Valid *(uji normalisasi)* | `"Tolong cek status ticket-5 saya"` | `ticket_status` | `ticket_status` | `200` / `success` | Ya | Router mengekstrak & menormalisasi `ticket-5` menjadi `TICKET-0005`, lalu tool mengambil seluruh detail akurat dari `mock_tickets.csv` (Dedi Kurniawan, `Access`, `Diproses`, update `2026-08-27`). |
| 4 | Tool Call — Tiket Tidak Ditemukan | `"Apa status tiket TICKET-0042 saya?"` | `ticket_status` | `ticket_status` | `200` / `success` | Ya | Router tepat memanggil tool; sistem menangani ketiadaan `TICKET-0042` secara aman dengan pesan informatif tanpa membuat aplikasi *crash*. |
| 5 | Out-of-Scope / Ambigu | `"Bagaimana resep membuat nasi goreng spesial?"` | `unknown` | `unknown` | `200` / `error` | Ya | Router berhasil mendeteksi pertanyaan di luar domain IT/HR dan mengembalikan pesan penolakan sopan disertai panduan layanan yang tersedia. |

### Detail Response Aktual per Skenario

**Skenario 1 — RAG (Kebijakan HR)**
```json
{
  "status": "success",
  "intent": "faq",
  "data": "Halo! Karyawan tetap mendapatkan jatah cuti tahunan sebanyak **12 hari**. \n\nCuti ini dapat mulai diambil setelah Anda memiliki masa kerja minimal 3 bulan.\n\nJika Anda membutuhkan informasi lebih lanjut, jangan ragu untuk menghubungi tim HR. Semoga membantu!"
}
```

**Skenario 2 — RAG (Kebijakan IT)**
```json
{
  "status": "success",
  "intent": "faq",
  "data": "Halo! Untuk mendapatkan akses ke sistem internal baru, Anda dapat mengikuti ketentuan berikut:\n\n* Mengajukan permintaan akses melalui tiket IT.\n* Memastikan pengajuan telah mendapatkan persetujuan dari atasan Anda.\n* Proses pengajuan biasanya memerlukan waktu 1-2 hari kerja.\n\nJika Anda membutuhkan bantuan lebih lanjut, silakan hubungi tim IT Support secara langsung. Semoga membantu!"
}
```

**Skenario 3 — Tool Call (Tiket Valid)**
```json
{
  "status": "success",
  "intent": "ticket_status",
  "data": "Status Tiket TICKET-0005: Diproses | Pelapor: Dedi Kurniawan | Kategori: Access | Subjek: Reset password VPN gagal terus | Update Terakhir: 2026-08-27"
}
```

**Skenario 4 — Tool Call (Tiket Tidak Ditemukan)**
```json
{
  "status": "success",
  "intent": "ticket_status",
  "data": "Tiket dengan ID TICKET-0042 tidak ditemukan dalam sistem. Mohon periksa kembali nomor tiket Anda (format: TICKET-XXXX)."
}
```

**Skenario 5 — Query di Luar Cakupan**
```json
{
  "status": "error",
  "intent": "unknown",
  "data": "Maaf, pertanyaan Anda berada di luar cakupan layanan IT & People Operations Helpdesk atau belum dapat saya pahami. Anda dapat menanyakan kebijakan HR/IT atau mengecek status tiket dengan format TICKET-XXXX."
}
```

### Kesimpulan Observasi
Pada seluruh 5 skenario pengujian, router berhasil mengarahkan **5/5 (100%)** query ke komponen yang semestinya (`faq`, `ticket_status`, dan `unknown`). Jalur RAG menghasilkan jawaban yang setia pada *knowledge base* tanpa mengarang kebijakan, sedangkan jalur tool call mampu menangani tiket valid (termasuk normalisasi format ID) maupun tiket yang tidak terdaftar dengan aman. Pengujian ulang terhadap endpoint `GET /health` dan `POST /ask` di dalam container Docker (`http://localhost:8000`) juga memberikan hasil routing dan respons yang konsisten dengan pengujian lokal.

---

## 6. Keterbatasan Sistem

1. **Belum Ada Autentikasi & Kontrol Akses:** Endpoint `/ask` bersifat terbuka sehingga siapa pun yang mengetahui nomor tiket dapat melihat detail tiket milik karyawan lain. Untuk produksi diperlukan autentikasi (mis. JWT/SSO) dan validasi kepemilikan tiket.
2. **Data Masih Statis & In-Memory:** Knowledge base dan data tiket masih dibaca dari file CSV lokal, sementara index FAISS dibangun ulang di memori setiap kali server/container dinyalakan. Penambahan data baru memerlukan restart layanan (belum terhubung ke database operasional maupun vector store persisten).
3. **Single-Turn & Single-Intent:** Sistem belum menyimpan riwayat percakapan antar-request (*multi-turn*) dan belum memecah pertanyaan gabungan dalam satu kalimat (misalnya menanyakan kebijakan cuti sekaligus mengecek `TICKET-0005` dalam satu query).
4. **Ketergantungan pada API Eksternal:** Kualitas klasifikasi intent, pembuatan embedding, dan generasi jawaban bergantung pada ketersediaan, latensi, serta batas kuota layanan Gemini API.
5. **Format Markdown pada Field `data`:** Respons LLM pada jalur `faq` dapat menyertakan karakter Markdown (seperti `**...**` atau bullet `*`), sehingga client non-Markdown mungkin perlu melakukan *parsing* atau normalisasi teks terlebih dahulu.