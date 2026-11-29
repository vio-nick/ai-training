"""双脚 IMU CSV 接入；单位明确且周期质量通过后才调用固定模型。"""

import csv
import io
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException

from api.file_analysis import (
    AnalysisMetric,
    AnalysisRecord,
    FileAnalysisResult,
    present_predictions,
)
from api.schemas import PredictRequest

REQUIRED_COLUMNS = {"t", "ch", "ax", "ay", "az", "gx", "gy", "gz"}
OPTIONAL_COLUMNS = {"roll", "pitch", "yaw"}
CHANNELS = {"L_ANKLE": "左脚", "R_ANKLE": "右脚"}
MAX_SAMPLES_PER_CHANNEL = 60_001
MAX_DURATION_SECONDS = 600
MAX_GAP_SECONDS = 0.03
ALGORITHM_DIR = (
    Path(__file__).resolve().parents[1] / "src/GSTRIDE_IMU_to_Gait_Algorithm"
)


@dataclass
class DualLog:
    comments: str
    channels: dict[str, np.ndarray]
    embedded_comment_count: int = 0


def csv_stream(content: bytes):
    try:
        stream = io.StringIO(content.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise HTTPException(422, "CSV 必须使用 UTF-8 编码。")
    comments = []
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.startswith("#"):
            stream.seek(position)
            return stream, "".join(comments)
        comments.append(line)
        if len(comments) > 32 or sum(map(len, comments)) > 8192:
            raise HTTPException(422, "CSV 文件头说明过长。")


def is_dual_log(content: bytes, file_name: str) -> bool:
    if Path(file_name).suffix.lower() != ".csv":
        return False
    stream, _ = csv_stream(content)
    try:
        columns = next(csv.reader(stream), [])
    except csv.Error:
        return False
    return REQUIRED_COLUMNS.issubset(columns)


def load_dual_log(content: bytes) -> DualLog:
    stream, comments = csv_stream(content)
    rows = {key: [] for key in CHANNELS}
    embedded_comments = 0

    def data_lines():
        nonlocal embedded_comments
        for line in stream:
            if line.startswith("#"):
                embedded_comments += 1
                if embedded_comments > 256 or len(line) > 4096:
                    raise HTTPException(422, "CSV 中的设备状态备注过多或过长。")
                continue
            yield line

    try:
        reader = csv.DictReader(data_lines(), strict=True)
        columns = reader.fieldnames or []
        if (
            len(set(columns)) != len(columns)
            or not REQUIRED_COLUMNS.issubset(columns)
            or set(columns) - REQUIRED_COLUMNS - OPTIONAL_COLUMNS
        ):
            raise ValueError("columns")
        for row in reader:
            if None in row or any(row.get(key) is None for key in columns):
                raise ValueError("cells")
            channel = row["ch"]
            if channel not in CHANNELS:
                raise ValueError("channel")
            values = [
                float(row[key]) for key in ("t", "ax", "ay", "az", "gx", "gy", "gz")
            ]
            if not np.isfinite(values).all() or values[0] < 0:
                raise ValueError("nonfinite")
            # 姿态角不是算法输入，但仍校验文件中的数值；姿态由六轴信号重新计算。
            if any(
                not np.isfinite(float(row[key]))
                for key in OPTIONAL_COLUMNS & set(columns)
            ):
                raise ValueError("orientation")
            rows[channel].append(values)
            if len(rows[channel]) > MAX_SAMPLES_PER_CHANNEL:
                raise HTTPException(
                    422, "每只脚最多支持 60001 个采样点，请按一次步行采集拆分文件。"
                )
    except (ValueError, TypeError, csv.Error):
        raise HTTPException(
            422, "双脚 IMU CSV 无效，请检查列名、左右脚通道和有限数值。"
        )
    if any(len(values) < 2 for values in rows.values()):
        raise HTTPException(422, "文件必须同时包含 L_ANKLE 和 R_ANKLE 的连续采样。")
    channels = {key: np.asarray(values, dtype=float) for key, values in rows.items()}
    for values in channels.values():
        if np.any(np.diff(values[:, 0]) <= 0):
            raise HTTPException(422, "每只脚的 t 时间戳必须严格递增，单位为毫秒。")
        if (values[-1, 0] - values[0, 0]) / 1000 > MAX_DURATION_SECONDS:
            raise HTTPException(422, "单次 IMU 采集不能超过 10 分钟，请按次拆分。")
    return DualLog(comments, channels, embedded_comments)


def resolve_unit(comments: str, name: str, supplied: str | None, allowed: set[str]):
    declared = re.findall(rf"\b{name}=([^\s]+)", comments)
    if len(set(declared)) > 1 or any(unit not in allowed for unit in declared):
        raise HTTPException(422, "文件头的采集单位无效或存在冲突。")
    if supplied and supplied not in allowed:
        raise HTTPException(422, "采集单位不受支持。")
    if declared and supplied and declared[0] != supplied:
        raise HTTPException(422, "采集设置与文件头的单位不一致，请核对后重新提交。")
    return supplied or (declared[0] if declared else None)


def _algorithm():
    # 旧算法使用同目录导入，仅在隔离分析进程里加载可信仓库代码。
    if str(ALGORITHM_DIR) not in sys.path:
        sys.path.insert(0, str(ALGORITHM_DIR))
    import csv_adapter

    return csv_adapter


def analyze_dual_log(
    content, file_name, model, manifest, *, acceleration_unit=None, gyroscope_unit=None
):
    log = load_dual_log(content)
    acc_unit = resolve_unit(log.comments, "acc_unit", acceleration_unit, {"m/s2", "g"})
    gyr_unit = resolve_unit(
        log.comments, "gyro_unit", gyroscope_unit, {"deg/s", "rad/s"}
    )
    records = []
    for channel, values in log.channels.items():
        seconds = (values[:, 0] - values[0, 0]) / 1000
        duration = float(seconds[-1])
        gaps = np.diff(seconds)
        metrics = [
            AnalysisMetric(label="采集通道", value=channel),
            AnalysisMetric(label="采样点数", value=len(values)),
            AnalysisMetric(label="采集时长", value=round(duration, 3), unit="秒"),
            AnalysisMetric(
                label="实际采样率",
                value=round(1 / float(np.median(gaps)), 2),
                unit="Hz",
            ),
            AnalysisMetric(
                label="最大采样间隔",
                value=round(float(gaps.max()) * 1000, 3),
                unit="ms",
            ),
            AnalysisMetric(label="加速度单位", value=acc_unit or "未声明"),
            AnalysisMetric(label="角速度单位", value=gyr_unit or "未声明"),
            AnalysisMetric(label="设备状态备注行", value=log.embedded_comment_count),
        ]
        record = AnalysisRecord(
            title=f"{CHANNELS[channel]} · {channel}", summary="", metrics=metrics
        )
        if not acc_unit or not gyr_unit:
            record.quality_status = "needs_units"
            record.summary = "文件已读取，尚未评分：采集单位未确认。请向设备提供方确认，或上传含 acc_unit 和 gyro_unit 声明的 CSV。"
            records.append(record)
            continue
        record.quality_status = "fail"
        if "clock=shared millis()" not in log.comments or not all(
            axis in log.comments for axis in ("Y前", "Z上", "X外侧")
        ):
            record.summary = (
                "尚未评分：文件头缺少共享毫秒时钟或 Y前/Z上/X外侧坐标约定。"
            )
            records.append(record)
            continue
        if not re.search(r"\bfs=100(?:\.0)?Hz\b", log.comments):
            record.summary = "尚未评分：当前原始 IMU 处理要求文件头明确标注 fs=100Hz。"
            records.append(record)
            continue
        if float(gaps.max()) > MAX_GAP_SECONDS + 1e-9:
            record.summary = "尚未评分：采样间断超过 30 ms，请检查丢包或重新采集。"
            records.append(record)
            continue
        if not 90 <= 1 / float(np.median(gaps)) <= 110:
            record.summary = (
                "尚未评分：实际采样率与 100 Hz 设置不一致，请核对设备时钟和采样配置。"
            )
            records.append(record)
            continue
        if duration < 20:
            record.summary = (
                "尚未评分：记录不足 20 秒，无法同时检查初始静止与行走周期。"
            )
            records.append(record)
            continue
        acc = values[:, 1:4] * (9.80665 if acc_unit == "g" else 1)
        gyr = np.deg2rad(values[:, 4:7]) if gyr_unit == "deg/s" else values[:, 4:7]
        initial = seconds < 15
        if (
            np.mean(np.linalg.norm(gyr[initial], axis=1) < 0.2) < 0.95
            or not 8 <= float(np.median(np.linalg.norm(acc[initial], axis=1))) <= 12
        ):
            record.summary = (
                "尚未评分：起始 15 秒未通过静止与重力检查，请核对单位、佩戴和采集动作。"
            )
            records.append(record)
            continue
        if not np.any(np.linalg.norm(gyr[~initial], axis=1) ** 2 > 2):
            record.summary = (
                "尚未评分：静止段后未检测到足够运动，请按步行方案重新采集。"
            )
            records.append(record)
            continue
        adapter = _algorithm()
        uniform = np.arange(0, duration + 0.005, 0.01)
        imu = adapter.CalibratedIMU(
            timestamp_s=uniform,
            acc=np.column_stack(
                [np.interp(uniform, seconds, acc[:, i]) for i in range(3)]
            ),
            gyr=np.column_stack(
                [np.interp(uniform, seconds, gyr[:, i]) for i in range(3)]
            ),
            fs=100.0,
            interpolated_samples=max(0, len(uniform) - len(values)),
            max_gap_s=float(gaps.max()),
        )
        try:
            run = adapter.run_gait_algorithm(imu, channel)
            summary = adapter.summarize_gait(
                run, minimum_valid_cycles=3, minimum_feature_cycles=3
            )
        except (
            adapter.InputQualityError,
            ValueError,
            IndexError,
            ZeroDivisionError,
            FloatingPointError,
        ):
            record.summary = "尚未评分：未得到至少 3 个可用的完整步态周期，请核对单位、采集动作和传感器标定。"
            records.append(record)
            continue
        record.metrics.extend(
            [
                AnalysisMetric(
                    label="检测周期数", value=summary["detected_cycle_count"]
                ),
                AnalysisMetric(label="有效周期数", value=summary["valid_cycle_count"]),
                AnalysisMetric(
                    label="质量排除周期数",
                    value=len(summary["quality_rejected_cycles"]),
                ),
            ]
        )
        identifier = f"{Path(file_name).stem[:64]}-{channel}"
        inputs = PredictRequest.model_validate(
            {"participant_id": identifier, **summary["features"]}
        )
        prediction = model.predict_frame(
            pd.DataFrame([inputs.model_dump()]), data_version=manifest["data_version"]
        ).to_dict(orient="records")[0]
        result = present_predictions(file_name, [prediction]).records[0]
        record.prediction = result.prediction
        record.quality_status = "pass"
        record.summary = "已独立处理本脚六轴数据，使用通过质量检查的周期计算六项参数并完成固定模型评分。"
        records.append(record)
    scored = sum(record.prediction is not None for record in records)
    warnings = [
        "结果仅用于研究与技术演示，不能预测未来跌倒，不能用于诊断、筛查或医疗决策。",
        "左右脚分别处理和评分，不合成为一个总分；设备标定及与训练数据的特征等效性尚未验证。",
    ]
    if not acc_unit or not gyr_unit:
        warnings.append(
            "文件未标注完整单位，系统不会根据数值大小猜测。可先查看采集信息，确认设备单位后在采集设置中选择并重新分析。"
        )
    return FileAnalysisResult(
        file_name=file_name,
        summary=f"已读取左右脚 IMU 数据，{scored}/2 个通道完成评分。",
        records=records,
        warnings=warnings,
    ).model_dump(exclude_none=True)
