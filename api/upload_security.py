"""在读取请求体之前校验上传权限，并约束接收量、频率与并发。"""

import asyncio
from collections import deque
import hashlib
import hmac
import os
from tempfile import SpooledTemporaryFile
import time

from starlette.responses import JSONResponse
from python_multipart.multipart import parse_options_header

MAX_REQUEST_BYTES = 11 * 1024 * 1024
RECEIVE_TIMEOUT_SECONDS = 30
MAX_ACTIVE_UPLOADS = 2
UPLOADS_PER_MINUTE = 20


def upload_auth_mode():
    return os.getenv("UPLOAD_AUTH_MODE", "token")


class UploadSecurityMiddleware:
    """限制为单 API 进程实例；代理再按来源 IP 限流。"""

    def __init__(self, app):
        self.app = app
        self.active = 0
        self.attempts = deque()

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["path"].rstrip("/") != "/files/analyze"
            or scope["method"] != "POST"
        ):
            return await self.app(scope, receive, send)

        async def reject(status, detail, headers=None):
            response = JSONResponse(
                {"detail": detail},
                status_code=status,
                headers={"Cache-Control": "no-store", **(headers or {})},
            )
            await response(scope, receive, send)

        # 固定容量的全局窗口也统计错误访问码，避免维护可被伪造 IP 撑大的映射。
        now = time.monotonic()
        while self.attempts and self.attempts[0] <= now - 60:
            self.attempts.popleft()
        if len(self.attempts) >= UPLOADS_PER_MINUTE:
            return await reject(
                429, "上传请求过于频繁，请稍后重试。", {"Retry-After": "60"}
            )
        self.attempts.append(now)

        headers = {}
        for name, value in scope["headers"]:
            headers.setdefault(name.lower(), []).append(value)
        mode = upload_auth_mode()
        if mode not in {"public", "token"}:
            return await reject(503, "上传权限配置无效，请联系管理员。")
        if mode == "token":
            expected = os.getenv("UPLOAD_ACCESS_TOKEN", "")
            if not 32 <= len(expected) <= 256 or not all(
                c.isascii() and (c.isalnum() or c in "-_") for c in expected
            ):
                return await reject(503, "上传功能尚未配置访问权限，请联系管理员。")
            auth = headers.get(b"authorization", [])
            supplied = auth[0] if len(auth) == 1 else b""
            if not hmac.compare_digest(
                hashlib.sha256(supplied).digest(),
                hashlib.sha256(f"Bearer {expected}".encode("ascii")).digest(),
            ):
                return await reject(
                    401, "上传访问码无效，请重新输入。", {"WWW-Authenticate": "Bearer"}
                )
        content_types = headers.get(b"content-type", [])
        if (
            len(content_types) != 1
            or content_types[0].split(b";", 1)[0].strip().lower()
            != b"multipart/form-data"
        ):
            return await reject(415, "请使用文件上传表单提交。")
        if len(content_types[0]) > 512:
            return await reject(415, "上传表单类型无效。")
        _, options = parse_options_header(content_types[0])
        if not 1 <= len(options.get(b"boundary", b"")) <= 70:
            return await reject(415, "上传表单分隔符无效。")
        lengths = headers.get(b"content-length", [])
        if lengths:
            if len(lengths) != 1 or not lengths[0].isdigit():
                return await reject(400, "请求长度无效。")
            if len(lengths[0]) > 12 or int(lengths[0]) > MAX_REQUEST_BYTES:
                return await reject(413, "上传请求不能超过 11 MiB。")
        if self.active >= MAX_ACTIVE_UPLOADS:
            return await reject(
                429, "当前分析任务已满，请稍后重试。", {"Retry-After": "5"}
            )
        self.active += 1
        try:
            # 接收阶段先缓存有上限的请求，框架不会提前创建不受控的上传临时文件。
            # 无 Content-Length、分块传输和伪造长度也按实际字节数检查。
            with SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as body:
                deadline = time.monotonic() + RECEIVE_TIMEOUT_SECONDS
                total = 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return await reject(408, "上传接收超时，请重新上传。")
                    try:
                        message = await asyncio.wait_for(receive(), remaining)
                    except TimeoutError:
                        return await reject(408, "上传接收超时，请重新上传。")
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    total += len(chunk)
                    if total > MAX_REQUEST_BYTES:
                        return await reject(413, "上传请求不能超过 11 MiB。")
                    body.write(chunk)
                    if not message.get("more_body", False):
                        break
                if lengths and total != int(lengths[0]):
                    return await reject(400, "请求长度与实际内容不一致。")
                body.seek(0)

                async def replay():
                    chunk = body.read(64 * 1024)
                    return {
                        "type": "http.request",
                        "body": chunk,
                        "more_body": body.tell() < total,
                    }

                async def no_store(message):
                    if message["type"] == "http.response.start":
                        message = dict(
                            message,
                            headers=[
                                *message.get("headers", []),
                                (b"cache-control", b"no-store"),
                            ],
                        )
                    await send(message)

                await self.app(scope, replay, no_store)
        finally:
            self.active -= 1
