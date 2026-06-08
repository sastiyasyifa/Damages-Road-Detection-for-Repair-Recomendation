"""
Cara pakai:
  pip install fastapi uvicorn ultralytics opencv-python pillow python-multipart
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

Swagger docs: http://localhost:8000/docs
"""

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import io
import uuid
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ultralytics import YOLO

from db import init_db, save_detection, get_all_detections, delete_detection, get_stats

# ─── Konfigurasi ───────────────────────────────────────────────
MODEL_PATH   = Path(r"C:\Users\sasti\PROJEK AKHIR\New folder\bestnew.pt")
UPLOAD_DIR   = Path(__file__).parent / "uploads"
FRONTEND_DIR = Path(__file__).parent
UPLOAD_DIR.mkdir(exist_ok=True)

# Nama kelas sesuai data.yaml
CLASS_NAMES = [
    "pothole",   # 0 — lubang jalan
    "crack",     # 1 — retak permukaan
    "manhole",   # 2 — manhole terbuka / tidak tertutup
]

# Bobot severity tiap kelas (0.0 – 1.0)
SEVERITY_WEIGHT = {
    "pothole": 1.0,   # paling berbahaya
    "crack":   0.5,   # sedang
    "manhole": 0.9,   # berbahaya
}

# Label yang ditampilkan ke user
DISPLAY_NAME = {
    "pothole": "Lubang Jalan (Pothole)",
    "crack":   "Retak Permukaan",
    "manhole": "Manhole Terbuka",
}
# ───────────────────────────────────────────────────────────────


# ─── Init ──────────────────────────────────────────────────────
app = FastAPI(title="Road Damage Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# Load model (satu kali saat startup)
print(f"Loading model dari: {MODEL_PATH}")
if not MODEL_PATH.exists():
    print("⚠️  Model belum ada! Jalankan training/train.py dulu.")
    model = None
else:
    model = YOLO(str(MODEL_PATH))
    print("✅ Model berhasil dimuat")

# Serve uploaded images
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

# Serve frontend
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
# ───────────────────────────────────────────────────────────────


# ─── Scoring engine ────────────────────────────────────────────
def calculate_priority_score(boxes, img_w: int, img_h: int) -> float:
    """
    Hitung priority score dari hasil deteksi YOLO.
    Score 0–100, makin tinggi makin butuh diperbaiki.
    Formula: sum(severity × confidence × (1 + area_ratio × 5)) × 20, capped 100
    """
    if boxes is None or len(boxes) == 0:
        return 0.0

    img_area = img_w * img_h
    total    = 0.0

    for box in boxes:
        cls_id     = int(box.cls[0])
        conf       = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        cls_name   = CLASS_NAMES[cls_id]
        severity   = SEVERITY_WEIGHT[cls_name]

        total += severity * conf * (1 + area_ratio * 5)

    return round(min(total * 20, 100.0), 2)


def get_priority_label(score: float) -> str:
    if score >= 75:
        return "KRITIS"
    elif score >= 50:
        return "TINGGI"
    elif score >= 25:
        return "SEDANG"
    elif score > 0:
        return "RENDAH"
    return "TIDAK ADA KERUSAKAN"


def get_recommendation(score: float) -> dict:
    """
    Kembalikan teks rekomendasi dan target waktu perbaikan
    berdasarkan priority score.
    """
    if score >= 75:
        return {
            "recommendation": "Harus segera dilakukan perbaikan",
            "target_time": "≤ 3 hari",
            "detail": "Risiko tinggi menyebabkan kecelakaan"
        }
    elif score >= 50:
        return {
            "recommendation": "Jadwalkan perbaikan dalam waktu dekat",
            "target_time": "≤ 2 minggu",
            "detail": "Kerusakan dapat semakin parah jika dibiarkan"
        }
    elif score >= 25:
        return {
            "recommendation": "Masukkan ke agenda pemeliharaan rutin",
            "target_time": "≤ 1 bulan",
            "detail": "Lakukan pemantauan secara berkala"
        }
    elif score > 0:
        return {
            "recommendation": "Lakukan pemantauan kondisi jalan secara berkala",
            "target_time": "≤ 3 bulan",
            "detail": "Pantau dan catat perkembangan kerusakan"
        }
    return {
        "recommendation": "Tidak diperlukan tindakan perbaikan",
        "target_time": "-",
        "detail": "Jalan dalam kondisi baik"
    }
# ───────────────────────────────────────────────────────────────


# ─── Endpoints ─────────────────────────────────────────────────
@app.get("/")
def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Road Damage Detection API", "docs": "/docs"}


@app.post("/detect")
async def detect(
    file:      UploadFile = File(...),
    latitude:  float      = Form(None),
    longitude: float      = Form(None),
    address:   str        = Form(None),
):
    """
    Upload foto jalan → deteksi kerusakan → hitung priority score → simpan ke DB.
    Return: hasil deteksi + skor + rekomendasi.
    """
    if model is None:
        raise HTTPException(503, "Model belum tersedia. Jalankan training dulu.")

    # Validasi tipe file
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File harus berupa gambar (jpg/png/webp).")

    # Baca gambar
    contents = await file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Gambar tidak bisa dibaca.")

    h, w = img.shape[:2]

    # Simpan file upload
    ext          = Path(file.filename).suffix or ".jpg"
    safe_location = (
        address.strip().replace(" ","_").replace("/","_").replace("\\","_")
        if address else "tanpa_lokasi"
    )
    saved_name = f"{safe_location}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
    save_path  = UPLOAD_DIR / saved_name
    with open(save_path, "wb") as f:
        f.write(contents)

    # Jalankan deteksi
    results = model(img, device="cpu", verbose=False)[0]
    boxes   = results.boxes

    # Simpan gambar hasil deteksi (dengan bounding box)
    annotated_img = results.plot()
    detected_name = f"detected_{saved_name}"
    detected_path = UPLOAD_DIR / detected_name
    cv2.imwrite(str(detected_path), annotated_img)

    # Susun list kerusakan
    damage_list = []
    for box in (boxes if boxes is not None else []):
        cls_id   = int(box.cls[0])
        cls_name = CLASS_NAMES[cls_id]
        damage_list.append({
            "type":         cls_name,
            "display_name": DISPLAY_NAME[cls_name],
            "confidence":   round(float(box.conf[0]), 3),
            "severity":     SEVERITY_WEIGHT[cls_name],
        })

    # Hitung score & label
    score = calculate_priority_score(boxes, w, h)
    label = get_priority_label(score)
    rec   = get_recommendation(score)

    # Simpan ke database
    det_id = save_detection(
        filename       = saved_name,
        priority_score = score,
        damage_count   = len(damage_list),
        damages        = damage_list,
        latitude       = latitude,
        longitude      = longitude,
        address        = address,
    )

    return {
        "id":             det_id,
        "priority_score": score,
        "priority_label": label,
        "damage_count":   len(damage_list),
        "damages":        damage_list,
        "image_url":      f"/uploads/{detected_name}",
        "location": {
            "latitude":  latitude,
            "longitude": longitude,
            "address":   address,
        },
        "detected_at":    datetime.now().isoformat(timespec="seconds"),
        "recommendation": rec["recommendation"],
        "recommendation_detail": rec["detail"],
        "target_time":    rec["target_time"],
    }


@app.get("/rankings")
def get_rankings():
    """
    Ambil semua data deteksi diurutkan dari priority score tertinggi.
    Rank 1 = jalan paling butuh diperbaiki.
    Setiap item sudah disertai rekomendasi perbaikan.
    """
    detections = get_all_detections(order_by="priority_score")
    ranked = []
    for i, d in enumerate(detections, start=1):
        d["rank"]           = i
        d["priority_label"] = get_priority_label(d["priority_score"])
        d["image_url"]      = f"/uploads/detected_{d['filename']}"

        rec = get_recommendation(d["priority_score"])
        d["recommendation"]        = rec["recommendation"]
        d["recommendation_detail"] = rec["detail"]
        d["target_time"]           = rec["target_time"]

        ranked.append(d)

    return {"total": len(ranked), "rankings": ranked}


@app.delete("/detections/{detection_id}")
def delete(detection_id: int):
    """Hapus satu entri deteksi."""
    ok = delete_detection(detection_id)
    if not ok:
        raise HTTPException(404, "Data tidak ditemukan.")
    return {"message": "Berhasil dihapus."}


@app.get("/stats")
def stats():
    """Statistik ringkas untuk dashboard."""
    return get_stats()
# ───────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)