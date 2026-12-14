import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.camera.feature_extraction import (
    body_geometry,
    derive_temporal_features,
    normalize_landmarks,
    temporal_feature_names,
)


class SimpleLandmark:
    def __init__(self, x: float, y: float, visibility: float = 1.0) -> None:
        self.x = x
        self.y = y
        self.visibility = visibility


class CameraFeatureExtractionTests(unittest.TestCase):
    def test_normalization_is_body_centered_and_scale_aware(self) -> None:
        pose = [SimpleLandmark(0.4, 0.3), SimpleLandmark(0.6, 0.3)]
        pose.extend([SimpleLandmark(0.45, 0.7), SimpleLandmark(0.55, 0.7)])
        pose.extend([SimpleLandmark(0.5, 0.9), SimpleLandmark(0.5, 0.9)])
        pose.extend([SimpleLandmark(0.45, 1.0), SimpleLandmark(0.55, 1.0)])

        normalized, visibility, valid_mask = normalize_landmarks(pose)

        self.assertEqual(normalized.shape, (8, 2))
        self.assertEqual(visibility.shape, (8,))
        self.assertTrue(valid_mask.all())
        hip_origin = normalized[2:4].mean(axis=0)
        np.testing.assert_allclose(hip_origin, [0.0, 0.0], atol=1e-6)

    def test_low_visibility_landmark_is_not_fabricated(self) -> None:
        pose = [SimpleLandmark(0.4, 0.3), SimpleLandmark(0.6, 0.3)]
        pose.extend([SimpleLandmark(0.45, 0.7), SimpleLandmark(0.55, 0.7)])
        pose.extend([SimpleLandmark(0.5, 0.9, 0.1)])
        pose.extend([SimpleLandmark(0.5, 0.9), SimpleLandmark(0.45, 1.0)])
        pose.extend([SimpleLandmark(0.55, 1.0, 0.1)])

        normalized, visibility, valid_mask = normalize_landmarks(pose)

        self.assertTrue(np.isnan(normalized[4]).all())
        self.assertTrue(np.isnan(normalized[7]).all())
        self.assertLess(visibility[4], 0.5)
        self.assertFalse(valid_mask[4])

    def test_missing_hip_returns_safe_nan_result(self) -> None:
        pose = [SimpleLandmark(0.4, 0.3), SimpleLandmark(0.6, 0.3)]
        pose.extend([SimpleLandmark(0.45, 0.7, 0.1), SimpleLandmark(0.55, 0.7, 0.1)])
        pose.extend([SimpleLandmark(0.5, 0.9)] * 4)

        normalized, visibility, valid_mask = normalize_landmarks(pose)
        geometry = body_geometry(normalized, visibility, valid_mask)

        self.assertTrue(np.isnan(normalized).all())
        self.assertTrue(np.isnan(geometry["body_tilt_degrees"]))
        self.assertFalse(valid_mask.any())
        self.assertFalse(geometry["pose_present"])

    def test_temporal_feature_shape_and_names_match(self) -> None:
        normalized_positions = np.zeros((5, 8, 3), dtype=np.float32)
        normalized_positions[:, :, 2] = 1.0
        geometry = np.zeros((5, 7), dtype=np.float32)
        geometry[:, 0] = [0.0, 0.1, 0.2, 0.3, 0.4]
        timestamps = np.array([0, 100, 200, 300, 400], dtype=np.int64)

        features = derive_temporal_features(
            normalized_positions,
            geometry,
            timestamps,
        )

        self.assertEqual(features.shape, (5, 52))
        self.assertEqual(len(temporal_feature_names()), 52)

    def test_missing_first_pose_has_nan_temporal_baseline(self) -> None:
        normalized_positions = np.full((2, 8, 3), np.nan, dtype=np.float32)
        geometry = np.full((2, 7), np.nan, dtype=np.float32)
        timestamps = np.array([0, 100], dtype=np.int64)

        features = derive_temporal_features(
            normalized_positions,
            geometry,
            timestamps,
        )

        feature_names = temporal_feature_names()
        names = {
            name: feature_names.index(name)
            for name in (
                "joint_velocity_mean",
                "body_horizontal_velocity",
                "body_vertical_velocity",
                "sudden_body_position_change",
            )
        }
        for feature_index in names.values():
            self.assertTrue(np.isnan(features[0, feature_index]))


if __name__ == "__main__":
    unittest.main()
