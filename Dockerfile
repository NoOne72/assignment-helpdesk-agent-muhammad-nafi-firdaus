FROM python:3.11-slim

WORKDIR /app

# Copy requirements terlebih dahulu agar Docker layer caching optimal
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code dan dataset ke dalam container
COPY app/ ./app/
COPY data/ ./data/

# Expose port FastAPI
EXPOSE 8000

# Jalankan FastAPI menggunakan uvicorn pada 0.0.0.0 agar bisa diakses dari luar container
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]