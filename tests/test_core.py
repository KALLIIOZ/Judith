"""Pruebas sin camara de los componentes principales.

Ejecutar desde la raiz:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from config import (
    ActivityConfig,
    AppConfig,
    GeometryConfig,
    LoggingConfig,
    MotionConfig,
    OpticalFlowConfig,
    PersonConfig,
    PostureConfig,
    PROJECT_ROOT,
)
from src.activity import ActivityClassifier, SpeedEstimator
from src.domain import Activity, BoundingBox, Posture, SilhouetteGeometry
from src.events import AnalysisLogger
from src.geometry import GeometryExtractor
from src.hog import HOGConfig, HOGFeatureExtractor
from src.motion import MotionDetector
from src.optical_flow import OpticalFlowAnalyzer
from src.pipeline import MonitoringPipeline
from src.posture import (
    POSTURE_FEATURE_NAMES,
    PostureClassifier,
    posture_features,
    posture_features_from_row,
)


class HOGTests(unittest.TestCase):
    def test_feature_length_and_window_reuse(self) -> None:
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (128, 64), dtype=np.uint8)
        extractor = HOGFeatureExtractor(HOGConfig())
        feature = extractor.describe(image)
        self.assertEqual(feature.shape, (3780,))
        np.testing.assert_allclose(feature, extractor.describe(image))

        windows, positions = extractor.describe_windows(image, stride_cells=2)
        self.assertEqual(windows.shape, (1, 3780))
        self.assertEqual(positions, [(0, 0)])
        np.testing.assert_allclose(windows[0], feature, atol=1e-6)


class GeometryTests(unittest.TestCase):
    def test_upright_rectangle_geometry(self) -> None:
        mask = np.zeros((240, 320), np.uint8)
        cv2.rectangle(mask, (140, 40), (180, 210), 255, -1)
        extractor = GeometryExtractor(GeometryConfig())
        geometry = extractor.extract(mask, BoundingBox(100, 20, 120, 210))
        self.assertIsNotNone(geometry)
        assert geometry is not None
        self.assertLess(geometry.aspect_ratio, 1.0)
        self.assertEqual(geometry.hu_moments.shape, (7,))
        self.assertIsNotNone(geometry.torso_angle_deg)
        self.assertLess(abs(geometry.torso_angle_deg or 0.0), 15.0)
        self.assertGreater(geometry.fill_ratio, 0.5)

    def test_ellipse_is_available_for_blob(self) -> None:
        mask = np.zeros((240, 320), np.uint8)
        cv2.ellipse(mask, (160, 120), (80, 55), 0, 0, 360, 255, -1)
        extractor = GeometryExtractor(GeometryConfig())
        geometry = extractor.extract(mask, BoundingBox(0, 0, 320, 240))
        self.assertIsNotNone(geometry)
        assert geometry is not None
        self.assertIsNotNone(geometry.ellipse_axes)
        self.assertAlmostEqual(geometry.centroid[0], 160.0, delta=2.0)
        self.assertAlmostEqual(geometry.centroid[1], 120.0, delta=2.0)


class ActivityTests(unittest.TestCase):
    def test_speed_estimator_moves_and_stops(self) -> None:
        config = ActivityConfig(speed_window_s=1.0, speed_min_span_s=0.2)
        estimator = SpeedEstimator(config)
        speed = None
        for index in range(20):
            x = 100 + index * 12
            speed = estimator.update(index * 0.05, BoundingBox(x, 100, 50, 100))
        self.assertIsNotNone(speed)
        assert speed is not None
        self.assertGreater(speed, 1.0)

        for index in range(20, 40):
            estimator.update(index * 0.05, BoundingBox(328, 100, 50, 100))
        stopped = estimator.update(40 * 0.05, BoundingBox(328, 100, 50, 100))
        self.assertIsNotNone(stopped)
        assert stopped is not None
        # El suavizado del centro agrega un pequeno retardo al frenar; lo
        # importante es que quede por debajo del umbral de caminar.
        self.assertLess(stopped, config.walking_speed_threshold)
        self.assertLess(stopped, speed)

    def test_activity_requires_confirmation(self) -> None:
        config = ActivityConfig(
            confirm_frames=2,
            walking_speed_threshold=0.18,
            horizontal_alert_s=0.2,
        )
        classifier = ActivityClassifier(config)
        state = None
        for index in range(3):
            state = classifier.update(
                timestamp=index * 0.1,
                session_active=True,
                upright_confirmed=True,
                geometry=None,
                geometry_fresh=False,
                speed=0.4,
            )
        assert state is not None
        self.assertEqual(state.label, Activity.WALKING)

        for index in range(3, 6):
            state = classifier.update(
                timestamp=index * 0.1,
                session_active=True,
                upright_confirmed=True,
                geometry=None,
                geometry_fresh=False,
                speed=0.0,
            )
        assert state is not None
        self.assertEqual(state.label, Activity.STANDING)

        mask = np.zeros((160, 240), np.uint8)
        cv2.rectangle(mask, (30, 70), (210, 100), 255, -1)
        geometry = GeometryExtractor(GeometryConfig()).extract(
            mask, BoundingBox(0, 0, 240, 160)
        )
        assert geometry is not None
        for index in range(6, 12):
            state = classifier.update(
                timestamp=index * 0.1,
                session_active=True,
                upright_confirmed=False,
                geometry=geometry,
                geometry_fresh=True,
                speed=None,
            )
        assert state is not None
        self.assertEqual(state.label, Activity.HORIZONTAL)
        self.assertTrue(state.horizontal_alert)

    def test_horizontal_needs_wide_silhouette(self) -> None:
        config = ActivityConfig(confirm_frames=1)
        classifier = ActivityClassifier(config)
        fragment = SilhouetteGeometry(
            bbox=BoundingBox(10, 10, 26, 43),
            area=900,
            fill_ratio=0.9,
            centroid=(23.0, 31.0),
            aspect_ratio=0.60,
            torso_angle_deg=90.0,
            hu_moments=np.zeros(7),
            hu_moments_log=np.zeros(7),
            ellipse_center=None,
            ellipse_axes=None,
            ellipse_angle_deg=None,
        )
        state = classifier.update(
            timestamp=0.0,
            session_active=True,
            upright_confirmed=False,
            geometry=fragment,
            geometry_fresh=True,
            speed=None,
        )
        self.assertEqual(state.label, Activity.UNKNOWN)

        wide = replace(fragment, aspect_ratio=3.2, torso_angle_deg=0.0)
        state = classifier.update(
            timestamp=0.1,
            session_active=True,
            upright_confirmed=False,
            geometry=wide,
            geometry_fresh=True,
            speed=None,
        )
        self.assertEqual(state.label, Activity.HORIZONTAL)


class OpticalFlowTests(unittest.TestCase):
    @staticmethod
    def _fall_frames():
        rng = np.random.default_rng(1)
        patch = rng.integers(30, 220, (100, 50, 3), dtype=np.uint8)
        patch = cv2.GaussianBlur(patch, (3, 3), 0)
        for index in range(14):
            frame = np.full((240, 320, 3), 200, np.uint8)
            cv2.rectangle(frame, (0, 200), (319, 239), (120, 120, 120), -1)
            y = 30 if index < 3 else 30 + min(index - 2, 6) * 18
            frame[y : y + 100, 130:180] = patch
            box = BoundingBox(120, max(0, y - 8), 70, 116)
            yield frame, index * 0.04, box

    def test_farneback_detects_peak_then_stop(self) -> None:
        config = OpticalFlowConfig(
            method="farneback",
            process_scale=1.0,
            min_points=8,
            fall_peak_speed=1.0,
            fall_stop_speed=0.3,
        )
        analyzer = OpticalFlowAnalyzer(config)
        results = [
            analyzer.update(frame, timestamp, box, None)
            for frame, timestamp, box in self._fall_frames()
        ]
        self.assertTrue(any(result.valid for result in results))
        speeds = [
            result.vertical_speed_body_heights_s or 0.0 for result in results
        ]
        self.assertGreater(max(speeds), 1.5)
        self.assertTrue(any(result.peak_detected for result in results))
        self.assertTrue(any(result.alert_triggered for result in results))
        self.assertTrue(any(result.fall_pattern for result in results))

    def test_lucas_kanade_tracks_vertical_motion(self) -> None:
        config = OpticalFlowConfig(
            method="lk",
            process_scale=1.0,
            min_points=8,
            lk_quality=0.001,
            lk_min_distance=2.0,
            fall_peak_speed=1.0,
            fall_stop_speed=0.3,
        )
        analyzer = OpticalFlowAnalyzer(config)
        results = [
            analyzer.update(frame, timestamp, box, None)
            for frame, timestamp, box in self._fall_frames()
        ]
        self.assertTrue(any(result.valid for result in results))
        speeds = [
            result.vertical_speed_body_heights_s or 0.0 for result in results
        ]
        self.assertGreater(max(speeds), 1.5)
        self.assertTrue(any(result.alert_triggered for result in results))

    def test_disabled_flow_reports_unavailable(self) -> None:
        analyzer = OpticalFlowAnalyzer(OpticalFlowConfig(method="none"))
        self.assertEqual(analyzer.method, "none")
        self.assertFalse(analyzer.available)
        result = analyzer.update(
            np.zeros((120, 160, 3), np.uint8),
            0.0,
            BoundingBox(10, 10, 40, 80),
        )
        self.assertFalse(result.valid)
        self.assertFalse(result.available)


class PostureTests(unittest.TestCase):
    @staticmethod
    def _geometry(wide: bool) -> SilhouetteGeometry:
        mask = np.zeros((160, 240), np.uint8)
        if wide:
            cv2.rectangle(mask, (30, 70), (210, 100), 255, -1)
        else:
            cv2.rectangle(mask, (110, 20), (140, 150), 255, -1)
        geometry = GeometryExtractor(GeometryConfig()).extract(
            mask, BoundingBox(0, 0, 240, 160)
        )
        assert geometry is not None
        return geometry

    def test_feature_schema_and_row_alignment(self) -> None:
        geometry = self._geometry(False)
        vector = posture_features(geometry, 0.3, None, 240, 160)
        assert vector is not None
        self.assertEqual(vector.shape, (len(POSTURE_FEATURE_NAMES),))

        row = {
            "aspect_ratio": geometry.aspect_ratio,
            "torso_angle_deg": geometry.torso_angle_deg,
            "fill_ratio": geometry.fill_ratio,
            "ellipse_axis_a": geometry.ellipse_axes[0],
            "ellipse_axis_b": geometry.ellipse_axes[1],
            "w": geometry.bbox.w,
            "h": geometry.bbox.h,
            "frame_width": 240,
            "frame_height": 160,
            "speed_body_heights_s": 0.3,
            "flow_vertical_body_heights_s": None,
            "flow_magnitude_body_heights_s": None,
            **{f"hu_{i}": geometry.hu_moments_log[i - 1] for i in range(1, 8)},
        }
        from_row = posture_features_from_row(row)
        assert from_row is not None
        self.assertEqual(from_row.shape, vector.shape)
        self.assertAlmostEqual(from_row[0], vector[0], places=6)

    def test_heuristic_without_model(self) -> None:
        classifier = PostureClassifier(
            PostureConfig(use_custom_model=False, confirm_frames=1)
        )
        wide = classifier.update(
            0.0, True, self._geometry(True), True, 0.0, None, False, 240, 160
        )
        self.assertEqual(wide.label, Posture.LYING)
        self.assertEqual(wide.source, "heuristic")

        upright = classifier.update(
            0.1, True, self._geometry(False), True, 0.0, None, True, 240, 160
        )
        self.assertEqual(upright.label, Posture.STANDING)

    def test_model_bundle_loads_and_predicts(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=(45, len(POSTURE_FEATURE_NAMES)))
        y = np.asarray(["standing", "sitting", "lying"] * 15)
        model = RandomForestClassifier(n_estimators=10, random_state=0).fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "posture_classifier.joblib"
            joblib.dump(
                {
                    "format_version": 1,
                    "kind": "posture_classifier",
                    "feature_schema_version": 1,
                    "feature_names": list(POSTURE_FEATURE_NAMES),
                    "model_type": "random_forest",
                    "classes": list(model.classes_),
                    "synthetic_demo": False,
                    "model": model,
                },
                path,
            )
            classifier = PostureClassifier(
                PostureConfig(
                    custom_model_path=path,
                    use_custom_model=True,
                    min_confidence=0.0,
                    confirm_frames=1,
                )
            )
            self.assertEqual(classifier.backend, "custom-random_forest")
            state = classifier.update(
                0.0,
                True,
                self._geometry(False),
                True,
                0.0,
                None,
                True,
                240,
                160,
            )
            self.assertIn(
                state.label, (Posture.STANDING, Posture.SITTING, Posture.LYING)
            )
            self.assertEqual(state.source, "custom-random_forest")


class MotionTests(unittest.TestCase):
    def test_motion_entry_and_exit(self) -> None:
        config = MotionConfig(
            history=100,
            var_threshold=8.0,
            warmup_frames=0,
            presence_frames=2,
            absence_seconds=0.3,
            min_area_ratio=0.001,
            min_area_px=100,
        )
        detector = MotionDetector(config)
        entered = False
        left = False
        frame_count = 0
        for index in range(40):
            frame = np.full((240, 320, 3), 200, np.uint8)
            if 2 <= index < 20:
                x = 40 + index * 5
                cv2.rectangle(frame, (x, 70), (x + 35, 200), (40, 40, 40), -1)
            result = detector.update(frame, index / 20.0)
            entered = entered or result.just_entered
            left = left or result.just_left
            frame_count += 1

        self.assertTrue(entered)
        self.assertTrue(left)
        self.assertEqual(frame_count, 40)


class PipelineTests(unittest.TestCase):
    def test_pipeline_runs_without_hog_and_writes_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = replace(
                AppConfig(),
                motion=MotionConfig(
                    history=100,
                    var_threshold=8.0,
                    warmup_frames=0,
                    presence_frames=2,
                    absence_seconds=0.2,
                    min_area_ratio=0.001,
                    min_area_px=100,
                ),
                person=PersonConfig(
                    use_custom_model=False,
                    allow_opencv_default=False,
                ),
                posture=PostureConfig(use_custom_model=False),
                activity=ActivityConfig(exit_timeout_s=0.1),
                logging=LoggingConfig(
                    events_path=tmp_path / "events.csv",
                    features_path=tmp_path / "features.csv",
                    flush_every=5,
                ),
            )
            pipeline = MonitoringPipeline(config)
            for index in range(12):
                frame = np.full((240, 320, 3), 200, np.uint8)
                if 2 <= index < 8:
                    x = 40 + index * 10
                    cv2.rectangle(frame, (x, 70), (x + 35, 200), (40, 40, 40), -1)
                pipeline.process(frame, index / 20.0, index)
            pipeline.close()

            self.assertEqual(pipeline.stats.frames, 12)
            self.assertGreaterEqual(pipeline.logger.event_count, 1)
            self.assertGreater(pipeline.logger.feature_count, 0)
            self.assertTrue((tmp_path / "events.csv").exists())
            self.assertTrue((tmp_path / "features.csv").exists())
            features = pd.read_csv(tmp_path / "features.csv")
            for column in (
                "session_id",
                "frame_width",
                "flow_method",
                "flow_vertical_body_heights_s",
                "flow_fall_pattern",
                "fall_alert",
                "posture_prediction",
                "posture_source",
            ):
                self.assertIn(column, features.columns)
            self.assertEqual(set(features["flow_method"].astype(str)), {"farneback"})
            self.assertEqual(int(features["flow_valid"].max()), 1)
            self.assertTrue(
                (features["posture_source"].astype(str) == "heuristic").all()
            )

    def test_old_csv_schema_is_backed_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy = tmp_path / "events.csv"
            legacy.write_text("old_column\n1\n", encoding="utf-8")
            logger = AnalysisLogger(LoggingConfig(events_path=legacy))
            self.assertTrue(logger._prepare_path(legacy))
            self.assertFalse(legacy.exists())
            backups = list(tmp_path.glob("events.legacy-*.csv"))
            self.assertEqual(len(backups), 1)
            self.assertIn("old_column", backups[0].read_text(encoding="utf-8"))

    def test_pipeline_model_path_does_not_exist(self) -> None:
        model_path = PROJECT_ROOT / "models" / "modelo_que_no_existe.joblib"
        self.assertFalse(model_path.exists())


if __name__ == "__main__":
    unittest.main()
