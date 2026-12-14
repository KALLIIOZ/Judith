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
import numpy as np

from config import (
    ActivityConfig,
    AppConfig,
    GeometryConfig,
    LoggingConfig,
    MotionConfig,
    PersonConfig,
    PROJECT_ROOT,
)
from src.activity import ActivityClassifier, SpeedEstimator
from src.domain import Activity, BoundingBox, SilhouetteGeometry
from src.geometry import GeometryExtractor
from src.hog import HOGConfig, HOGFeatureExtractor
from src.motion import MotionDetector
from src.pipeline import MonitoringPipeline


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

    def test_pipeline_model_path_does_not_exist(self) -> None:
        model_path = PROJECT_ROOT / "models" / "modelo_que_no_existe.joblib"
        self.assertFalse(model_path.exists())


if __name__ == "__main__":
    unittest.main()
