"""HTTP adapter for a fixed GSTRIDE model release (origin/memberB API integrated)."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.file_analysis import (
    MAX_FILE_BYTES,
    FileAnalysisResult,
)
from api.schemas import Prediction, PredictRequest
from api.upload_form import upload_form
from api.upload_runner import run_analysis
from api.upload_security import UploadSecurityMiddleware, upload_auth_mode
from fall_prediction.contracts import ContractValidationError
from fall_prediction.release import load_model_release

ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = Path(
    os.getenv(
        "MODEL_RELEASE_DIR",
        str(
            ROOT
            / "artifacts/model_releases/gstride_fall_v1_random_forest_full_historical"
        ),
    )
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.manifest = None
    try:
        app.state.model, app.state.manifest = load_model_release(RELEASE_DIR)
    except Exception:
        logger.exception("Model release could not be loaded")
    yield


app = FastAPI(title="GSTRIDE 步态评估 API", version="0.2.0", lifespan=lifespan)
app.add_middleware(UploadSecurityMiddleware)
origins = [v.strip() for v in os.getenv("CORS_ORIGINS", "").split(",") if v.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-IMU-Acceleration-Unit",
            "X-IMU-Gyroscope-Unit",
        ],
    )


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not echo raw input: non-finite numbers cannot be JSON encoded.
    return JSONResponse(
        status_code=422,
        content={
            "detail": "请检查输入字段、数值范围和单位。",
            "errors": [
                {"field": ".".join(map(str, e["loc"][1:])), "message": e["msg"]}
                for e in exc.errors()
            ],
        },
    )


@app.exception_handler(ContractValidationError)
async def contract_error(request: Request, exc: ContractValidationError):
    return JSONResponse(
        status_code=422, content={"detail": "输入不符合模型要求，请检查六项步态参数。"}
    )


def ensure_model():
    if getattr(app.state, "model", None) is None:
        raise HTTPException(503, "模型尚未就绪，请先生成模型发布包并重启服务。")
    return app.state.model, app.state.manifest


def score(records):
    model, manifest = ensure_model()
    try:
        return model.predict_frame(
            pd.DataFrame([r.model_dump() for r in records]),
            data_version=manifest["data_version"],
        ).to_dict(orient="records")
    except ContractValidationError:
        raise
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(500, "评分暂时失败，请稍后重试。")


@app.get("/")
def root():
    return {"name": "GSTRIDE 步态评估 API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    _, manifest = ensure_model()
    return {
        "status": "ok",
        "model_name": manifest["model_name"],
        "data_version": manifest["data_version"],
        "release_id": manifest["release_id"],
    }


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest):
    return score([request])[0]


@app.get("/files/config")
def files_config():
    mode = upload_auth_mode()
    if mode not in {"public", "token"}:
        raise HTTPException(503, "上传权限配置无效，请联系管理员。")
    return JSONResponse(
        {"requires_access_code": mode == "token"}, headers={"Cache-Control": "no-store"}
    )


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(requests: list[PredictRequest] = Body(min_length=1, max_length=100)):
    return score(requests)


@app.post(
    "/files/analyze",
    response_model=FileAnalysisResult,
    response_model_exclude_none=True,
    dependencies=[
        Depends(HTTPBearer(description="仅访问码模式需要", auto_error=False))
    ],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "additionalProperties": False,
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                }
            },
        }
    },
)
async def analyze_file(
    request: Request,
    acceleration_unit: Literal["m/s2", "g"] | None = Header(
        default=None, alias="X-IMU-Acceleration-Unit"
    ),
    gyroscope_unit: Literal["deg/s", "rad/s"] | None = Header(
        default=None, alias="X-IMU-Gyroscope-Unit"
    ),
):
    ensure_model()
    try:
        async with upload_form(request) as form:
            if len(form.multi_items()) != 1 or not isinstance(
                form.get("file"), UploadFile
            ):
                raise HTTPException(422, "每次只能通过 file 字段上传一个文件。")
            file = form["file"]
            content = await file.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(413, "文件不能超过 10 MiB。")
            if not content:
                raise HTTPException(422, "文件为空，请选择有内容的文件。")
            file_name = (
                (file.filename or "未命名文件").replace("\\", "/").rsplit("/", 1)[-1]
            )
            if len(file_name) > 160 or any(
                ord(c) < 32 or ord(c) == 127 for c in file_name
            ):
                raise HTTPException(422, "文件名过长或含有不允许的字符。")
        # multipart 临时文件在启动分析之前已关闭，分析完成后不保留文件副本。
        return await run_analysis(
            content,
            file_name,
            RELEASE_DIR,
            acceleration_unit=acceleration_unit,
            gyroscope_unit=gyroscope_unit,
        )
    except StarletteHTTPException as error:
        if error.status_code == 400:
            raise HTTPException(
                422, "上传表单无效，每次只能上传一个文件，不支持额外字段。"
            )
        raise
