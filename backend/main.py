import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from image_utils import load_image, read_limited
from model_registry import REGISTRY, get_model_status, load_all_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all_models()
    yield


app = FastAPI(
    title="EdgeMed API",
    description="Backend API for the EdgeMed research prototype",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: any localhost / 127.0.0.1 port is allowed. To allow your teammate's
# machine or a deployed site, set e.g.
#   EDGEMED_CORS_ORIGINS=http://192.168.1.20:5500,https://my-site.com
extra = [o.strip() for o in os.getenv("EDGEMED_CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=extra,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "EdgeMed API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models/status")
def models_status():
    return {"models": get_model_status()}


@app.post("/predict")
async def predict(modality: str = Form(...), file: UploadFile = File(...)):
    modality = modality.strip().lower()
    if modality not in REGISTRY:
        raise HTTPException(400, f"Unknown modality '{modality}'. Choose from: {', '.join(REGISTRY)}.")

    data = await read_limited(file)
    image = load_image(data, file.filename or "")

    model = REGISTRY[modality]
    if not model.ready:
        raise HTTPException(503, f"The {model.display_name} model is not available yet ({model.error}).")

    try:
        result = model.predict(image)
    except Exception:
        raise HTTPException(500, "Inference failed. Check the server logs.")

    return {
        "status": "success",
        "modality": modality,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "explanation_available": False,
        "explanation_url": None,
    }
