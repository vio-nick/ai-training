"""文件解析与展示适配；前端只依赖通用结果契约。"""

import csv
import io
import json
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from api.schemas import Prediction

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_RECORDS = 100


class AnalysisMetric(BaseModel):
    label: str
    value: str | float
    unit: str | None = None


class AnalysisRecord(BaseModel):
    title: str
    summary: str
    metrics: list[AnalysisMetric]
    prediction: Prediction | None = None
    quality_status: Literal["pass", "fail", "needs_units"] | None = None


class FileAnalysisResult(BaseModel):
    schema_version: Literal["file_analysis_v1"] = "file_analysis_v1"
    file_name: str
    summary: str
    records: list[AnalysisRecord] = Field(min_length=1)
    warnings: list[str]


def parse_records(content: bytes, file_name: str) -> list[dict]:
    """仅在后端识别文件类型；拒绝无效文件，不猜测单位或缺失特征。"""
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise HTTPException(
            415, "当前支持 CSV / JSON 步态参数文件，暂不支持此文件类型。"
        )
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(413, "文件不能超过 10 MiB。")
    try:
        text = content.decode("utf-8-sig")
        if suffix == ".json":
            payload = json.loads(text)
            records = [payload] if isinstance(payload, dict) else payload
        else:
            reader = csv.DictReader(io.StringIO(text), strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(
                reader.fieldnames
            ):
                raise ValueError("invalid CSV header")
            records = []
            for row in reader:
                if None in row:
                    raise ValueError("extra CSV cells")
                records.append(row)
                if len(records) > MAX_RECORDS:
                    break
    except (UnicodeDecodeError, ValueError, csv.Error, RecursionError):
        raise HTTPException(
            422, "文件无法解析，请使用 UTF-8 编码的有效 CSV / JSON 文件。"
        )
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise HTTPException(422, "文件必须包含 1–100 条记录。")
    if not all(isinstance(record, dict) for record in records):
        raise HTTPException(422, "每条记录必须为包含六项步态参数的对象。")
    return records


def present_predictions(file_name: str, predictions: list[dict]) -> FileAnalysisResult:
    records = []
    for index, prediction in enumerate(predictions, start=1):
        metrics = [
            AnalysisMetric(
                label="既往跌倒识别评分",
                value=round(prediction["predicted_probability_percent"], 1),
                unit="%",
            ),
            AnalysisMetric(label="展示分组", value=prediction["risk_level_display"]),
            AnalysisMetric(label="模型", value=prediction["model_name"]),
            AnalysisMetric(label="数据版本", value=prediction["data_version"]),
        ]
        metrics.extend(
            AnalysisMetric(
                label=item["display_name"], value=item["value"], unit=item["unit"]
            )
            for item in prediction["feature_contributions"]
        )
        records.append(
            AnalysisRecord(
                title=prediction.get("participant_id") or f"记录 {index}",
                summary="已使用固定 GSTRIDE 模型完成评分。",
                metrics=metrics,
                prediction=Prediction.model_validate(prediction),
            )
        )
    return FileAnalysisResult(
        file_name=file_name,
        summary=f"已完成文件分析，共 {len(records)} 条记录。",
        records=records,
        warnings=[
            "结果仅用于研究与技术演示，表示与既往自报跌倒史相关的模型分数，不能预测未来跌倒，不能用于诊断、筛查或医疗决策。"
        ],
    )
