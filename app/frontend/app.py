import os
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()
BACKEND_URL = os.getenv("BACKEND_URL", "http://backend-service:8000")

@app.get("/", response_class=HTMLResponse)
def index():
    resp = requests.get(f"{BACKEND_URL}/api/data", timeout=10)
    data = resp.json()
    return f"<h1>Test App Ready</h1><p>Items: {data['count']} | Checksum: {data['checksum']}</p>"
