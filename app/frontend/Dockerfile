FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn requests
COPY app.py .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
# Docker container başlatıldığında Uvicorn web sunucusunu çalıştırır, app.py dosyasındaki app isimli FastAPI uygulamasını 
# yükler, tüm ağ arayüzlerinden (0.0.0.0) gelen bağlantıları kabul eder ve HTTP isteklerini 8080 portu üzerinden dinler.
