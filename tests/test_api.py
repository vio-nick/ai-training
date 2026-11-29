"""HTTP integration against a temporary real trained model release."""

import csv
import importlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

api = importlib.import_module("api.main")
ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = dict(
    step_speed_m_s=0.82,
    cadence_strides_per_min=52,
    stride_length_m=0.95,
    double_support_pct=24,
    swing_to_stance_ratio=0.31,
    stride_time_cv_pct=8.5,
)


class APITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/release_gstride_fall_model.py"),
                "--output-dir",
                cls.temp.name,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            cwd=ROOT,
        )
        cls.release_patch = patch.object(api, "RELEASE_DIR", Path(cls.temp.name))
        cls.release_patch.start()
        cls.token_patch = patch.dict(
            "os.environ",
            {
                "UPLOAD_ACCESS_TOKEN": "test-upload-token-" + "a" * 32,
                "UPLOAD_AUTH_MODE": "token",
            },
        )
        cls.token_patch.start()
        cls.rate_patch = patch("api.upload_security.UPLOADS_PER_MINUTE", 10000)
        cls.rate_patch.start()
        cls.client_context = TestClient(api.app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        cls.release_patch.stop()
        cls.token_patch.stop()
        cls.rate_patch.stop()
        cls.temp.cleanup()

    def test_real_prediction_and_contribution_sum(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        response = self.client.post("/predict", json=PAYLOAD)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(result["feature_contributions"]), 6)
        total = result["feature_contribution_baseline_probability"] + sum(
            c["contribution_probability"] for c in result["feature_contributions"]
        )
        self.assertAlmostEqual(total, result["predicted_probability"])
        self.assertIsNone(result["participant_id"])
        batch = self.client.post("/predict/batch", json=[PAYLOAD, PAYLOAD])
        self.assertEqual(batch.status_code, 200)
        self.assertEqual(batch.json()[0], result)

    def test_invalid_input_is_json_422(self):
        for payload in [
            {},
            dict(PAYLOAD, step_speed_m_s=-1),
            dict(PAYLOAD, double_support_pct=101),
            dict(PAYLOAD, step_speed_m_s="Infinity"),
            dict(PAYLOAD, unexpected=1),
        ]:
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertIn("detail", response.json())
        for payload in [[], [PAYLOAD] * 101]:
            self.assertEqual(
                self.client.post("/predict/batch", json=payload).status_code, 422
            )

    def test_missing_model(self):
        with patch.object(api.app.state, "model", None):
            self.assertEqual(self.client.get("/health").status_code, 503)
            self.assertEqual(
                self.client.post("/predict", json=PAYLOAD).status_code, 503
            )

    def test_response_contract(self):
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(
            schema["paths"]["/predict"]["post"]["responses"]["200"]["content"][
                "application/json"
            ]["schema"]["$ref"],
            "#/components/schemas/Prediction",
        )
        upload_schema = schema["paths"]["/files/analyze"]["post"]
        self.assertIn("HTTPBearer", upload_schema["security"][0])
        self.assertIn("multipart/form-data", upload_schema["requestBody"]["content"])

    def upload(self, content, name="records.json"):
        return self.client.post(
            "/files/analyze",
            files={"file": (name, content)},
            headers={"Authorization": "Bearer test-upload-token-" + "a" * 32},
        )

    def test_file_json_and_csv_use_existing_model(self):
        prediction = self.client.post("/predict", json=PAYLOAD).json()
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=["participant_id", *PAYLOAD])
        writer.writeheader()
        writer.writerow(dict(PAYLOAD, participant_id="001"))
        for content, name in [
            (json.dumps(dict(PAYLOAD, participant_id="001")).encode(), "records.json"),
            (output.getvalue().encode("utf-8-sig"), "records.csv"),
        ]:
            response = self.upload(content, name)
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result["schema_version"], "file_analysis_v1")
            self.assertEqual(result["file_name"], name)
            self.assertEqual(result["records"][0]["title"], "001")
            self.assertEqual(
                result["records"][0]["metrics"][0]["value"],
                round(prediction["predicted_probability_percent"], 1),
            )
            self.assertEqual(
                result["records"][0]["prediction"]["feature_contributions"],
                prediction["feature_contributions"],
            )
        batch = self.upload(json.dumps([PAYLOAD, PAYLOAD]))
        self.assertEqual(len(batch.json()["records"]), 2)

    def test_large_parameter_file_is_not_rejected_at_256_kib(self):
        response = self.upload(b" " * (300 * 1024) + json.dumps(PAYLOAD).encode())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("prediction", response.json()["records"][0])

    def test_dual_log_without_units_uses_default_units_and_discloses_assumption(self):
        from tests.test_imu_upload import dual_csv

        response = self.upload(dual_csv(3601), "DUAL034.CSV")
        self.assertEqual(response.status_code, 200, response.text)
        records = response.json()["records"]
        self.assertEqual(len(records), 2)
        self.assertTrue(
            all(record["quality_status"] in {"pass", "fail"} for record in records)
        )
        self.assertTrue(
            any("单位假设" in warning for warning in response.json()["warnings"])
        )
        for record in records:
            self.assertIn({"label": "加速度单位", "value": "m/s2"}, record["metrics"])
            self.assertIn({"label": "角速度单位", "value": "deg/s"}, record["metrics"])

    def test_imu_unit_headers_reach_isolated_analysis(self):
        from tests.test_imu_upload import dual_csv

        response = self.client.post(
            "/files/analyze",
            files={"file": ("dual.csv", dual_csv())},
            headers={
                "Authorization": "Bearer test-upload-token-" + "a" * 32,
                "X-IMU-Acceleration-Unit": "m/s2",
                "X-IMU-Gyroscope-Unit": "rad/s",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        records = response.json()["records"]
        self.assertTrue(all(record["quality_status"] == "fail" for record in records))
        for record in records:
            self.assertIn({"label": "角速度单位", "value": "rad/s"}, record["metrics"])

    def test_file_rejects_invalid_data_before_scoring(self):
        cases = [
            (b"", "empty.csv", 422),
            (b"contents", "report.pdf", 415),
            (b"\xff", "invalid.csv", 422),
            (b"{", "invalid.json", 422),
            (b"[]", "empty.json", 422),
            (b"[1]", "invalid.json", 422),
            (b"a,a\n1,2", "duplicate.csv", 422),
            (b"a\n1,2", "extra.csv", 422),
            (json.dumps([PAYLOAD] * 101), "large.json", 422),
            (
                json.dumps([PAYLOAD, dict(PAYLOAD, step_speed_m_s=-1)]),
                "invalid.json",
                422,
            ),
            (json.dumps(dict(PAYLOAD, faller_last_year=1)), "label.json", 422),
        ]
        with patch.object(api, "score") as scorer:
            for content, name, status in cases:
                with self.subTest(name=name):
                    response = self.upload(content, name)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertIsInstance(response.json()["detail"], str)
            scorer.assert_not_called()
        self.assertEqual(self.client.post("/files/analyze").status_code, 401)
        with patch.object(api, "MAX_FILE_BYTES", 5):
            self.assertEqual(self.upload(b"123456").status_code, 413)

    def test_file_model_unavailable_has_no_result(self):
        with patch.object(api.app.state, "model", None):
            response = self.upload(json.dumps(PAYLOAD))
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("records", response.json())

    def test_public_deployment_upload_works_without_credentials(self):
        with patch.dict(
            "os.environ", {"UPLOAD_AUTH_MODE": "public", "UPLOAD_ACCESS_TOKEN": ""}
        ):
            config = self.client.get("/files/config")
            self.assertEqual(config.json(), {"requires_access_code": False})
            response = self.client.post(
                "/files/analyze", files={"file": ("record.json", json.dumps(PAYLOAD))}
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(response.json()["records"]), 1)
