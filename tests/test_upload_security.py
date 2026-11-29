"""上传入口的权限、分块接收、并发和资源回收测试，不依赖真实模型。"""

import asyncio
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app
from api import upload_security as security
from api import upload_runner as runner
from api.file_analysis import parse_records

TOKEN = "unit-test-upload-" + "a" * 40


class UploadSecurityTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ, {"UPLOAD_ACCESS_TOKEN": TOKEN, "UPLOAD_AUTH_MODE": "token"}
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def scope(self, headers=None):
        return {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/files/analyze",
            "raw_path": b"/files/analyze",
            "scheme": "http",
            "query_string": b"",
            "root_path": "",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 1234),
            "headers": headers
            if headers is not None
            else [
                (b"authorization", f"Bearer {TOKEN}".encode()),
                (b"content-type", b"multipart/form-data; boundary=test"),
            ],
        }

    async def call(self, middleware, *, scope=None, receive=None):
        messages = []

        async def send(message):
            messages.append(message)

        await middleware(
            scope or self.scope(),
            receive or AsyncMock(return_value={"type": "http.request", "body": b"abc"}),
            send,
        )
        return messages

    async def ok_app(self, scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def test_authentication_rejects_before_any_body_read(self):
        middleware = security.UploadSecurityMiddleware(AsyncMock())
        receive = AsyncMock(side_effect=AssertionError("must not read body"))
        for token, authorization, status in [
            ("", b"", 503),
            ("too-short", b"", 503),
            (TOKEN, b"", 401),
            (TOKEN, b"Bearer wrong", 401),
            (TOKEN, "Bearer 不正确".encode(), 401),
        ]:
            with (
                self.subTest(status=status),
                patch.dict(os.environ, {"UPLOAD_ACCESS_TOKEN": token}),
            ):
                messages = await self.call(
                    middleware,
                    scope=self.scope([(b"authorization", authorization)]),
                    receive=receive,
                )
                self.assertEqual(messages[0]["status"], status)
                self.assertIn((b"cache-control", b"no-store"), messages[0]["headers"])
        receive.assert_not_awaited()
        middleware.app.assert_not_awaited()

    async def test_rate_limit_and_window_recovery(self):
        middleware = security.UploadSecurityMiddleware(self.ok_app)
        with patch.object(security, "UPLOADS_PER_MINUTE", 2):
            for expected in [200, 200, 429]:
                self.assertEqual((await self.call(middleware))[0]["status"], expected)
            middleware.attempts.clear()
            middleware.attempts.extend([-100, -99])
            self.assertEqual((await self.call(middleware))[0]["status"], 200)

    async def test_public_mode_keeps_rate_and_body_limits(self):
        middleware = security.UploadSecurityMiddleware(self.ok_app)
        headers = [(b"content-type", b"multipart/form-data; boundary=test")]
        with (
            patch.dict(
                os.environ, {"UPLOAD_AUTH_MODE": "public", "UPLOAD_ACCESS_TOKEN": ""}
            ),
            patch.object(security, "UPLOADS_PER_MINUTE", 2),
        ):
            self.assertEqual(
                (await self.call(middleware, scope=self.scope(headers)))[0]["status"],
                200,
            )
            with patch.object(security, "MAX_REQUEST_BYTES", 1):
                self.assertEqual(
                    (await self.call(middleware, scope=self.scope(headers)))[0][
                        "status"
                    ],
                    413,
                )
            self.assertEqual(
                (await self.call(middleware, scope=self.scope(headers)))[0]["status"],
                429,
            )

    async def test_unknown_auth_mode_fails_closed(self):
        middleware = security.UploadSecurityMiddleware(AsyncMock())
        with patch.dict(os.environ, {"UPLOAD_AUTH_MODE": "typo"}):
            self.assertEqual((await self.call(middleware))[0]["status"], 503)
        middleware.app.assert_not_awaited()

    async def test_declared_and_actual_size_checks(self):
        middleware = security.UploadSecurityMiddleware(AsyncMock())
        receive = AsyncMock(side_effect=AssertionError("must not receive"))
        headers = self.scope()["headers"]
        messages = await self.call(
            middleware,
            scope=self.scope(headers + [(b"content-length", b"99999999999999999")]),
            receive=receive,
        )
        self.assertEqual(messages[0]["status"], 413)
        receive.assert_not_awaited()
        with patch.object(security, "MAX_REQUEST_BYTES", 5):
            for lengths in [[], [(b"content-length", b"1")]]:
                receive = AsyncMock(
                    side_effect=[
                        {"type": "http.request", "body": b"123", "more_body": True},
                        {"type": "http.request", "body": b"456"},
                    ]
                )
                result = await self.call(
                    middleware, scope=self.scope(headers + lengths), receive=receive
                )
                self.assertEqual(result[0]["status"], 413)
        result = await self.call(
            middleware, scope=self.scope(headers + [(b"content-length", b"2")])
        )
        self.assertEqual(result[0]["status"], 400)
        middleware.app.assert_not_awaited()
        self.assertEqual(middleware.active, 0)

    async def test_receive_timeout_disconnect_and_temporary_cleanup(self):
        files = []

        def spool(**kwargs):
            handle = tempfile.SpooledTemporaryFile(**kwargs)
            files.append(handle)
            return handle

        middleware = security.UploadSecurityMiddleware(self.ok_app)
        with patch.object(security, "SpooledTemporaryFile", side_effect=spool):
            self.assertEqual((await self.call(middleware))[0]["status"], 200)
            receive = AsyncMock(return_value={"type": "http.disconnect"})
            self.assertEqual(await self.call(middleware, receive=receive), [])
            with patch.object(security, "RECEIVE_TIMEOUT_SECONDS", 0):
                self.assertEqual((await self.call(middleware))[0]["status"], 408)

            async def stalled():
                await asyncio.Event().wait()

            with patch.object(security, "RECEIVE_TIMEOUT_SECONDS", 0.01):
                self.assertEqual(
                    (await self.call(middleware, receive=stalled))[0]["status"], 408
                )
        self.assertTrue(all(handle.closed for handle in files))
        self.assertEqual(middleware.active, 0)

    async def test_concurrency_and_cancellation_release_capacity(self):
        started = asyncio.Event()
        hold = asyncio.Event()

        async def blocked_app(scope, receive, send):
            started.set()
            await hold.wait()
            await self.ok_app(scope, receive, send)

        middleware = security.UploadSecurityMiddleware(blocked_app)
        with patch.object(security, "MAX_ACTIVE_UPLOADS", 1):
            first = asyncio.create_task(self.call(middleware))
            await started.wait()
            self.assertEqual((await self.call(middleware))[0]["status"], 429)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(middleware.active, 0)
            hold.set()
            self.assertEqual((await self.call(middleware))[0]["status"], 200)

    async def test_process_timeout_and_cancellation_kill_worker(self):
        for timeout in [True, False]:
            started = asyncio.Event()

            async def wait_forever(*args):
                started.set()
                await asyncio.Event().wait()

            process = AsyncMock()
            process.returncode = None
            process.kill = unittest.mock.Mock()
            process.communicate.side_effect = wait_forever
            with patch.object(
                runner.asyncio, "create_subprocess_exec", return_value=process
            ) as spawn:
                with patch.object(
                    runner, "PROCESS_TIMEOUT_SECONDS", 0.01 if timeout else 30
                ):
                    task = asyncio.create_task(
                        runner.run_analysis(b"{}", "--test.json", Path("release"))
                    )
                    await started.wait()
                    if timeout:
                        with self.assertRaises(HTTPException) as caught:
                            await task
                        self.assertEqual(caught.exception.status_code, 504)
                    else:
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                process.kill.assert_called_once()
                process.wait.assert_awaited_once()
                self.assertNotIn("UPLOAD_ACCESS_TOKEN", spawn.call_args.kwargs["env"])
                self.assertIn("--file-name=--test.json", spawn.call_args.args)

    async def test_parameter_parser_limit_and_unknown_formats(self):
        for content, name, status in [
            (b"x" * (10 * 1024 * 1024 + 1), "a.json", 413),
            (b"{}", "a.exe", 415),
        ]:
            with self.assertRaises(HTTPException) as caught:
                parse_records(content, name)
            self.assertEqual(caught.exception.status_code, status)

    async def test_real_timed_out_process_is_reaped(self):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(10)",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        with (
            patch.object(
                runner.asyncio, "create_subprocess_exec", return_value=process
            ),
            patch.object(runner, "PROCESS_TIMEOUT_SECONDS", 0.05),
        ):
            with self.assertRaises(HTTPException) as caught:
                await runner.run_analysis(b"{}", "a.json", Path("release"))
        self.assertEqual(caught.exception.status_code, 504)
        self.assertIsNotNone(process.returncode)


class UploadFormTest(unittest.TestCase):
    def test_form_limits_and_cleanup_even_on_bad_multipart(self):
        handles = []

        def spool(**kwargs):
            handle = tempfile.SpooledTemporaryFile(**kwargs)
            handles.append(handle)
            return handle

        with (
            patch.dict(os.environ, {"UPLOAD_ACCESS_TOKEN": TOKEN}),
            patch.object(security, "UPLOADS_PER_MINUTE", 10000),
            patch("api.main.ensure_model"),
            patch("starlette.formparsers.SpooledTemporaryFile", side_effect=spool),
        ):
            client = TestClient(app)
            auth = {"Authorization": f"Bearer {TOKEN}"}
            cases = [
                [("file", ("one.json", b"{}")), ("file", ("two.json", b"{}"))],
                [("other", ("one.json", b"{}"))],
            ]
            for files in cases:
                response = client.post("/files/analyze", files=files, headers=auth)
                self.assertEqual(response.status_code, 422, response.text)
            response = client.post(
                "/files/analyze",
                files={"file": ("one.json", b"{}")},
                data={"extra": "field"},
                headers=auth,
            )
            self.assertEqual(response.status_code, 422)
            malformed = b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.json"\r\n\r\n{}\r\n--test\r\nBAD HEADER\r\n\r\n--test--'
            response = client.post(
                "/files/analyze",
                content=malformed,
                headers={**auth, "Content-Type": "multipart/form-data; boundary=test"},
            )
            self.assertEqual(response.status_code, 422, response.text)
            oversized_header = (
                b'--test\r\nContent-Disposition: form-data; name="file"; filename="'
                + b"a" * 9000
                + b'.json"\r\n\r\n{}\r\n--test--'
            )
            response = client.post(
                "/files/analyze",
                content=oversized_header,
                headers={**auth, "Content-Type": "multipart/form-data; boundary=test"},
            )
            self.assertEqual(response.status_code, 422, response.text)
            incomplete = b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.json"\r\n\r\n{}'
            response = client.post(
                "/files/analyze",
                content=incomplete,
                headers={**auth, "Content-Type": "multipart/form-data; boundary=test"},
            )
            self.assertEqual(response.status_code, 422, response.text)
        self.assertGreater(len(handles), 0)
        self.assertTrue(all(handle.closed for handle in handles))


if __name__ == "__main__":
    unittest.main()
