from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1, det_size=(640, 640))

vector_db = []

def get_face_embedding(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    faces = face_app.get(img)
    if not faces:
        return None
    return faces[0].normed_embedding

@app.get("/")
def serve_ui():
    html_path = Path("index.html")
    if html_path.exists():
        return FileResponse(html_path)
    return {"status": "online", "indexados": len(vector_db)}

@app.post("/indexar/")
async def index_image(url: str, file: UploadFile = File(...)):
    contents = await file.read()
    embedding = get_face_embedding(contents)
    if embedding is None:
        return {"status": "error", "message": "No se detectó ningún rostro"}
    vector_db.append({"url": url, "embedding": embedding})
    return {"status": "ok", "total_indexados": len(vector_db)}

@app.post("/buscar/")
async def search_face(file: UploadFile = File(...)):
    contents = await file.read()
    query_embedding = get_face_embedding(contents)
    if query_embedding is None:
        return {"status": "error", "coincidencias": [], "message": "No se detectó rostro"}

    resultados = []
    for item in vector_db:
        similitud = float(np.dot(query_embedding, item["embedding"]))
        if similitud > 0.45:
            resultados.append({
                "url": item["url"],
                "similitud": round(similitud * 100, 2),
                "tag": "Base en línea"
            })

    resultados.sort(key=lambda x: x["similitud"], reverse=True)
    return {"coincidencias": resultados}
