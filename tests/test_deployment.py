"""在隔离目录模拟远程部署，验证自动初始化和失败回滚；不连接真实服务器。"""

import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40
OLD_SHA = "b" * 40


@unittest.skipIf(os.name == "nt", "通过 WSL 或 Linux CI 验证 Bash 部署")
class DeploymentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.base = self.home / "gstride"
        self.incoming = self.base / "incoming"
        self.incoming.mkdir(parents=True)
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.log = self.home / "calls"
        self.environment = dict(
            os.environ,
            HOME=str(self.home),
            PATH=f"{self.bin}:/usr/bin:/bin",
            CALL_LOG=str(self.log),
        )
        self.command(
            "docker",
            """#!/bin/bash
printf 'docker sha=%s %s\\n' "${DEPLOY_SHA:-}" "$*" >> "$CALL_LOG"
if [[ "$1" == run ]]; then
  mkdir -p "$HOME/gstride/model_release"
  printf model > "$HOME/gstride/model_release/model.joblib"
  printf manifest > "$HOME/gstride/model_release/manifest.json"
fi
if [[ "${SIMULATE_FAILURE:-}" == up && "$*" == *" up "* && "$DEPLOY_SHA" == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" ]]; then exit 1; fi
""",
        )
        self.command(
            "curl",
            """#!/bin/bash
printf 'curl %s\\n' "$*" >> "$CALL_LOG"
if [[ "${SIMULATE_FAILURE:-}" == tls ]]; then exit 60; fi
if [[ "$*" == *files/config* ]]; then printf '{"requires_access_code":false}'; fi
""",
        )
        self.command("sleep", "#!/bin/sh\nexit 0\n")
        self.command("ufw", "#!/bin/sh\nexit 0\n")
        self.command("firewall-cmd", "#!/bin/sh\nexit 1\n")
        self.archive()

    def command(self, name, content):
        path = self.bin / name
        path.write_text(content)
        path.chmod(0o755)

    def archive(self):
        with tarfile.open(self.incoming / f"{SHA}.tar.gz", "w:gz") as handle:
            handle.add(ROOT / "deploy", arcname="deploy")

    def run_deploy(self, failure=""):
        return subprocess.run(
            ["bash", str(ROOT / "deploy/remote_deploy.sh"), SHA, "8.8.8.8", "80"],
            env=dict(self.environment, SIMULATE_FAILURE=failure),
            text=True,
            capture_output=True,
            timeout=15,
        )

    def test_first_deployment_needs_no_server_configuration(self):
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.base / "current").resolve().name, SHA)
        runtime = (self.base / "current/deploy/runtime.env").read_text()
        self.assertIn("UPLOAD_AUTH_MODE=public", runtime)
        self.assertIn("PUBLIC_IP=8.8.8.8", runtime)
        calls = self.log.read_text()
        self.assertIn("docker sha= run", calls)
        self.assertIn("https://8.8.8.8/api/files/analyze", calls)
        self.assertNotIn(" -k ", calls)
        self.assertFalse((self.base / "upload.env").exists())
        self.archive()
        self.assertEqual(self.run_deploy().returncode, 0)
        self.assertEqual(self.log.read_text().count("docker sha= run"), 1)

    def test_bad_tls_never_reports_deployment_success(self):
        result = self.run_deploy("tls")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.base / "current").exists())
        self.assertIn(" down", self.log.read_text())
        self.assertNotIn("部署完成", result.stdout)

    def test_failed_update_restores_previous_release(self):
        old = self.base / "releases" / OLD_SHA
        (old / "deploy").mkdir(parents=True)
        (old / "deploy/compose.yml").write_text("services: {}\n")
        (self.base / "current").symlink_to(old)
        result = self.run_deploy("up")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.base / "current").resolve(), old)
        self.assertIn(f"docker sha={OLD_SHA}", self.log.read_text())

    def test_incomplete_model_is_not_overwritten(self):
        model = self.base / "model_release"
        model.mkdir()
        (model / "model.joblib").write_bytes(b"existing")
        result = self.run_deploy()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((model / "model.joblib").read_bytes(), b"existing")
        self.assertNotIn("docker sha= run", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
