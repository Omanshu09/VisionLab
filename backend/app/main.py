from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import ALLOWED_ORIGINS
from app.errors import register_error_handlers
from app.model import SegmentationModel
from app.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = SegmentationModel()
    model.load()
    app.state.model = model
    yield


app = FastAPI(title="VisionLab API", version="1.0.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"], max_age=600)
app.state.model = SegmentationModel()
app.include_router(router)
register_error_handlers(app)
