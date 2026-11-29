"""文件分析子进程的超时和回收，避免仅停止等待而让计算继续运行。"""

import asyncio
import json
import os
import sys
from pathlib import Path

from fastapi import HTTPException

PROCESS_TIMEOUT_SECONDS = 30
ROOT = Path(__file__).resolve().parents[1]


async def run_analysis(
    content: bytes,
    file_name: str,
    release_dir: Path,
    *,
    acceleration_unit=None,
    gyroscope_unit=None,
):
    environment = dict(os.environ)
    environment.pop("UPLOAD_ACCESS_TOKEN", None)
    # 数值计算库不能在每个分析进程内再生成大量线程。
    environment.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    options = []
    if acceleration_unit:
        options.extend(["--acceleration-unit", acceleration_unit])
    if gyroscope_unit:
        options.extend(["--gyroscope-unit", gyroscope_unit])
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "api.upload_worker",
        f"--file-name={file_name}",
        "--release-dir",
        str(release_dir),
        *options,
        cwd=ROOT,
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        try:
            output, _ = await asyncio.wait_for(
                process.communicate(content), PROCESS_TIMEOUT_SECONDS
            )
        except TimeoutError:
            raise HTTPException(504, "文件分析超时，请检查文件后重试。")
        if process.returncode != 0:
            raise HTTPException(503, "分析进程未能完成，请稍后重试。")
        try:
            payload = json.loads(output)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(500, "文件分析失败，请稍后重试。")
        if payload.get("status") != 200:
            raise HTTPException(
                payload.get("status", 500), payload.get("detail", "文件分析失败。")
            )
        return payload["result"]
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
