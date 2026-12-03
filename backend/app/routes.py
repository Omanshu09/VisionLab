import asyncio

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.config import MAX_UPLOAD_BYTES, MODEL_NAME
from app.imaging import InvalidImageError, decode_image, encode_preview, inference_array
from app.inference import run_inference

router = APIRouter(prefix="/api")
inference_lock = asyncio.Lock()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request):
    model = request.app.state.model
    if not model.ready:
        raise HTTPException(status_code=503, detail="The model is loading.")
    return {"ready": True, "model": MODEL_NAME}


@router.post("/segment")
async def segment(request: Request, file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Choose a JPEG, PNG or WebP image.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="This image is larger than the 10 MB limit.")
    try:
        image, width, height = decode_image(content)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    model = request.app.state.model
    if not model.ready:
        raise HTTPException(status_code=503, detail="The model is loading. Please try again shortly.")
    if inference_lock.locked():
        raise HTTPException(status_code=503, detail="Another image is being processed. Please try again shortly.")
    async with inference_lock:
        objects, inference_ms = await asyncio.to_thread(run_inference, model, inference_array(image), width, height)
    return {
        "image": {"width": width, "height": height, "preview": encode_preview(image)},
        "inference_ms": round(inference_ms, 2),
        "model": MODEL_NAME,
        "objects": objects,
    }
