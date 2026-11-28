"""隔离文件解析与推理；标准输入接收文件，标准输出仅返回受控 JSON。"""

import argparse
import json
from pathlib import Path
import sys

from fastapi import HTTPException
import pandas as pd
from pydantic import ValidationError

from api.file_analysis import MAX_FILE_BYTES, parse_records, present_predictions
from api.schemas import PredictRequest
from fall_prediction.contracts import ContractValidationError
from fall_prediction.release import load_model_release


def analyze(content: bytes, file_name: str, release_dir: Path):
    raw_records = parse_records(content, file_name)
    records = []
    for index, raw in enumerate(raw_records, start=1):
        try:
            records.append(PredictRequest.model_validate(raw).model_dump())
        except ValidationError:
            raise HTTPException(
                422,
                f"第 {index} 条记录无效，请检查六项参数、单位、数值范围和记录编号。",
            )
    try:
        model, manifest = load_model_release(release_dir)
    except Exception:
        raise HTTPException(503, "模型尚未就绪，请联系管理员。")
    try:
        predictions = model.predict_frame(
            pd.DataFrame(records), data_version=manifest["data_version"]
        ).to_dict(orient="records")
    except ContractValidationError:
        raise HTTPException(422, "输入不符合模型要求，请检查六项步态参数。")
    return present_predictions(file_name, predictions).model_dump(exclude_none=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-name", required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        content = sys.stdin.buffer.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(413, "文件不能超过 10 MiB。")
        result = {
            "status": 200,
            "result": analyze(content, args.file_name, args.release_dir),
        }
    except HTTPException as error:
        result = {"status": error.status_code, "detail": error.detail}
    except Exception:
        result = {"status": 500, "detail": "文件分析失败，请稍后重试。"}
    sys.stdout.buffer.write(
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    )


if __name__ == "__main__":
    main()
