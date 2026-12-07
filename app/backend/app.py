import os
import time
import psycopg2
from fastapi import FastAPI

app = FastAPI()

DB_HOST = os.getenv("DB_HOST", "postgres-service")
DB_NAME = os.getenv("DB_NAME", "testdb")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "postgres")

def get_db_connection():
    # Pod ilk ayağa kalkarken DB henüz hazır değilse kısa süre bekleyip tekrar dener
    for _ in range(15):
        try:
            conn = psycopg2.connect(
                host=DB_HOST, database=DB_NAME, user=DB_USER, password=DB_PASS
            )
            return conn
        except Exception:
            time.sleep(0.5)
    raise Exception("Veritabanına bağlanılamadı")

@app.on_event("startup")
def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS items (id SERIAL PRIMARY KEY, name TEXT, val INT);")
    cur.execute("SELECT COUNT(*) FROM items;")
    if cur.fetchone()[0] == 0:
        for i in range(100):
            cur.execute("INSERT INTO items (name, val) VALUES (%s, %s);", (f"urun-{i}", i * 10))
    conn.commit()
    cur.close()
    conn.close()

@app.get("/api/data")
def read_data():
    # 1. Veritabanı I/O yükü simülasyonu
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, val FROM items ORDER BY val DESC LIMIT 50;")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # 2. Hafif CPU yükü simülasyonu (düğüm CPU hızının fark yaratması için)
    total = sum(i * i for i in range(50000))

    return {"status": "ok", "count": len(rows), "checksum": total}
