"""大于旧限制的双脚 CSV、单位换算和质量失败时不评分。"""

import csv
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from fastapi import HTTPException

from api.file_analysis import MAX_FILE_BYTES, parse_records
from api.imu_analysis import analyze_dual_log, is_dual_log, load_dual_log

FEATURES = dict(
    step_speed_m_s=0.82,
    cadence_strides_per_min=52,
    stride_length_m=0.95,
    double_support_pct=24,
    swing_to_stance_ratio=0.31,
    stride_time_cv_pct=8.5,
)


def dual_csv(
    count=2201, *, units="", gap=False, invalid_channel=False, duplicate=False
):
    stream = io.StringIO()
    stream.write("# ESP32-S3 dual-IMU gait log\n# axis: Y前 / Z上 / X外侧\n")
    stream.write("# fs=100Hz still=20s clock=shared millis()\n")
    if units:
        stream.write(f"# {units}\n")
    writer = csv.writer(stream)
    writer.writerow(
        ["t", "ch", "ax", "ay", "az", "gx", "gy", "gz", "roll", "pitch", "yaw"]
    )
    for i in range(count):
        t = i * 10 + (40 if gap and i > 1000 else 0)
        if duplicate and i == 100:
            t -= 10
        for ch in ("L_ANKLE", "R_ANKLE"):
            writer.writerow(
                [
                    t,
                    "other" if invalid_channel else ch,
                    0,
                    0,
                    9.80665,
                    1 if i < 2000 else 100,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]
            )
    return stream.getvalue().encode()


class IMUUploadTest(unittest.TestCase):
    def test_parameter_files_accept_advertised_limit_and_reject_larger(self):
        record = json.dumps(FEATURES).encode()
        content = b" " * (MAX_FILE_BYTES - len(record)) + record
        self.assertEqual(parse_records(content, "a.json"), [FEATURES])
        with self.assertRaises(HTTPException) as caught:
            parse_records(content + b" ", "a.json")
        self.assertEqual(caught.exception.status_code, 413)

    def test_large_dual_csv_uses_defaults_but_still_rejects_static_capture(self):
        content = (
            dual_csv(3601)
            .replace(b",1,0,0,0,0,0", b",0,0,0,0,0,0")
            .replace(b",100,0,0,0,0,0", b",0,0,0,0,0,0")
        )
        self.assertGreater(len(content), 256 * 1024)
        self.assertTrue(is_dual_log(content, "DUAL034.CSV"))
        model = Mock()
        output = analyze_dual_log(content, "DUAL034.CSV", model, {})
        self.assertEqual(len(output["records"]), 2)
        for record in output["records"]:
            self.assertEqual(record["quality_status"], "fail")
            self.assertNotIn("prediction", record)
            self.assertIn({"label": "加速度单位", "value": "m/s2"}, record["metrics"])
            self.assertIn({"label": "角速度单位", "value": "deg/s"}, record["metrics"])
        self.assertTrue(any("单位假设" in warning for warning in output["warnings"]))
        model.predict_frame.assert_not_called()

    def test_file_unit_declarations_override_defaults(self):
        model = Mock()
        result = analyze_dual_log(
            dual_csv(units="acc_unit=g gyro_unit=rad/s"), "a.csv", model, {}
        )
        for record in result["records"]:
            self.assertIn({"label": "加速度单位", "value": "g"}, record["metrics"])
            self.assertIn({"label": "角速度单位", "value": "rad/s"}, record["metrics"])
        self.assertFalse(any("单位假设" in warning for warning in result["warnings"]))
        model.predict_frame.assert_not_called()

    def test_channel_timestamp_and_nonfinite_validation(self):
        for content in (
            dual_csv(invalid_channel=True),
            dual_csv(duplicate=True),
            dual_csv().replace(b"9.80665", b"NaN", 1),
        ):
            with self.assertRaises(HTTPException) as caught:
                load_dual_log(content)
            self.assertEqual(caught.exception.status_code, 422)

    def test_embedded_device_status_comments_are_not_treated_as_samples(self):
        content = dual_csv(10).replace(
            b"50,L_ANKLE", b"# win t=50 lost=0 ovf=0 bad=0\n50,L_ANKLE"
        )
        parsed = load_dual_log(content)
        self.assertEqual(parsed.embedded_comment_count, 1)
        self.assertEqual([len(rows) for rows in parsed.channels.values()], [10, 10])

    def test_conflicting_units_rejected_without_scoring(self):
        model = Mock()
        with self.assertRaises(HTTPException):
            analyze_dual_log(
                dual_csv(units="acc_unit=m/s2 gyro_unit=deg/s"),
                "a.csv",
                model,
                {},
                acceleration_unit="g",
            )
        model.predict_frame.assert_not_called()

    def test_gap_or_wrong_static_units_prevent_scoring(self):
        model = Mock()
        for content, gyr in ((dual_csv(gap=True), "deg/s"), (dual_csv(), "rad/s")):
            result = analyze_dual_log(
                content,
                "a.csv",
                model,
                {},
                acceleration_unit="m/s2",
                gyroscope_unit=gyr,
            )
            self.assertTrue(
                all(record["quality_status"] == "fail" for record in result["records"])
            )
            self.assertTrue(
                all("prediction" not in record for record in result["records"])
            )
        model.predict_frame.assert_not_called()

    def test_default_and_declared_units_convert_and_score_each_foot(self):
        imus = []
        adapter = SimpleNamespace(
            CalibratedIMU=lambda **kwargs: SimpleNamespace(**kwargs),
            run_gait_algorithm=lambda imu, name: imus.append(imu),
            summarize_gait=lambda *args, **kwargs: dict(
                features=FEATURES,
                detected_cycle_count=6,
                valid_cycle_count=4,
                quality_rejected_cycles=[{}, {}],
            ),
            InputQualityError=ValueError,
        )

        def predict(frame, **kwargs):
            return pd.DataFrame(
                [
                    dict(
                        participant_id=frame.iloc[0]["participant_id"],
                        predicted_probability=0.646,
                        predicted_probability_percent=64.6,
                        risk_level="medium",
                        risk_level_display="中风险",
                        predicted_label=1,
                        decision_threshold=0.5,
                        data_version="gstride_fall_v1",
                        model_name="test",
                        feature_contributions=[
                            dict(
                                feature=key,
                                display_name=key,
                                unit="",
                                value=value,
                                contribution_probability=0.0,
                                contribution_probability_percent=0.0,
                                direction="neutral",
                                direction_display="中性",
                            )
                            for key, value in FEATURES.items()
                        ],
                        feature_contribution_method="test",
                        feature_contribution_baseline_probability=0.646,
                        feature_contribution_reconstructed_probability=0.646,
                    )
                ]
            )

        model = Mock()
        model.predict_frame.side_effect = predict
        with patch("api.imu_analysis._algorithm", return_value=adapter):
            result = analyze_dual_log(
                dual_csv(units="acc_unit=m/s2 gyro_unit=deg/s"),
                "a.csv",
                model,
                {"data_version": "gstride_fall_v1"},
            )
        self.assertEqual(model.predict_frame.call_count, 2)
        self.assertEqual(len(imus), 2)
        np.testing.assert_allclose(imus[0].gyr[:1500, 0], np.pi / 180)
        np.testing.assert_allclose(imus[0].gyr[-1, 0], 100 * np.pi / 180)
        self.assertEqual(
            [record["quality_status"] for record in result["records"]], ["pass", "pass"]
        )
        ids = [record["prediction"]["participant_id"] for record in result["records"]]
        self.assertEqual(ids, ["a-L_ANKLE", "a-R_ANKLE"])
        self.assertEqual(
            len(result["records"][0]["prediction"]["feature_contributions"]), 6
        )
        self.assertIn(
            {"label": "有效周期数", "value": 4.0}, result["records"][0]["metrics"]
        )
        self.assertFalse(any("单位假设" in warning for warning in result["warnings"]))
        model.reset_mock()
        imus.clear()
        with patch("api.imu_analysis._algorithm", return_value=adapter):
            default_result = analyze_dual_log(
                dual_csv(), "a.csv", model, {"data_version": "gstride_fall_v1"}
            )
        self.assertEqual(default_result["records"], result["records"])
        self.assertEqual(model.predict_frame.call_count, 2)
        np.testing.assert_allclose(imus[0].gyr[:1500, 0], np.pi / 180)
        self.assertIn(
            "单位假设：加速度按 m/s²，角速度按 °/s处理；默认单位尚未由设备程序确认。",
            default_result["warnings"],
        )

    def test_real_algorithm_static_record_returns_quality_failure(self):
        content = (
            dual_csv()
            .replace(b",1,0,0,0,0,0", b",0,0,0,0,0,0")
            .replace(b",100,0,0,0,0,0", b",0,0,0,0,0,0")
        )
        model = Mock()
        result = analyze_dual_log(
            content,
            "static.csv",
            model,
            {},
            acceleration_unit="m/s2",
            gyroscope_unit="rad/s",
        )
        self.assertTrue(
            all(record["quality_status"] == "fail" for record in result["records"])
        )
        model.predict_frame.assert_not_called()


if __name__ == "__main__":
    unittest.main()
