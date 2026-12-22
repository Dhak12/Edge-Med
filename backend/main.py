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

# CORS: allow the local React + Vite frontend.
# Additional origins can be configured using EDGEMED_CORS_ORIGINS.
extra = [
    origin.strip()
    for origin in os.getenv("EDGEMED_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        *extra,
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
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
async def predict(
    modality: str = Form(...),
    file: UploadFile = File(...),
):
    modality = modality.strip().lower()

    if modality not in REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown modality '{modality}'. "
                f"Choose from: {', '.join(REGISTRY)}."
            ),
        )

    data = await read_limited(file)
    image = load_image(data, file.filename or "")

    model = REGISTRY[modality]

    if not model.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The {model.display_name} model is not available yet "
                f"({model.error})."
            ),
        )

    try:
        result = model.predict(image)
    except Exception:
        # Log the actual exception on the server for debugging.
        import logging
        logging.getLogger(__name__).exception(
            "Inference failed for modality: %s", modality
        )
        raise HTTPException(
            status_code=500,
            detail="Inference failed. Check the server logs.",
        )

    return {
        "status": "success",
        "modality": modality,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "explanation_available": bool(result.get("heatmap")),
        "heatmap": result.get("heatmap"),
        "explanation_url": None,
    }
