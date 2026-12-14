import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.sensor_cnn import build_sensor_cnn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "sensor" / "fall_detection_1dcnn.keras"
VALIDATION_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall" / "validation.npz"
)


class SensorCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                "Train the sensor model before running tests: "
                "python -m src.train_sensor_cnn"
            )
        cls.model = tf.keras.models.load_model(MODEL_PATH)
        with np.load(VALIDATION_PATH, allow_pickle=False) as data:
            cls.input_sample = data["X"][:1]

    def test_model_input_and_output_dimensions(self) -> None:
        model = build_sensor_cnn((3000, 3))

        self.assertEqual(tuple(model.input_shape[1:]), (3000, 3))
        self.assertEqual(tuple(model.output_shape[1:]), (1,))

    def test_model_loading_and_real_preprocessor_input(self) -> None:
        self.assertEqual(tuple(self.model.input_shape[1:]), self.input_sample.shape[1:])
        self.assertEqual(self.input_sample.shape, (1, 3000, 3))

    def test_prediction_is_a_valid_probability(self) -> None:
        probabilities = self.model.predict(self.input_sample, verbose=0)

        self.assertEqual(probabilities.shape, (1, 1))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertTrue(np.all(probabilities <= 1.0))


if __name__ == "__main__":
    unittest.main()
