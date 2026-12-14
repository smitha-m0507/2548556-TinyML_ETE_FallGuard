import json
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.quantize_sensor_tflite import (
    METADATA_PATH,
    TFLITE_MODEL_PATH,
    _dequantize_output,
    _quantize_input,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall" / "train.npz"
CONFIG_PATH = PROJECT_ROOT / "reports" / "sensor_quantisation_config.json"


class SensorTFLiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TFLITE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                "Create the INT8 model before running tests: "
                "python -m src.quantize_sensor_tflite"
            )
        cls.interpreter = tf.lite.Interpreter(model_path=str(TFLITE_MODEL_PATH))
        cls.interpreter.allocate_tensors()
        cls.input_detail = cls.interpreter.get_input_details()[0]
        cls.output_detail = cls.interpreter.get_output_details()[0]
        with np.load(TRAIN_PATH, allow_pickle=False) as data:
            cls.training_sample = data["X"][:1]

    def test_external_tensors_are_int8_with_expected_shapes(self) -> None:
        self.assertEqual(self.input_detail["dtype"], np.int8)
        self.assertEqual(self.output_detail["dtype"], np.int8)
        self.assertEqual(tuple(self.input_detail["shape"]), (1, 3000, 3))
        self.assertEqual(tuple(self.output_detail["shape"]), (1, 1))

    def test_interpreter_runs_and_dequantizes_probability(self) -> None:
        input_scale, input_zero_point = self.input_detail["quantization"]
        quantized = _quantize_input(
            self.training_sample,
            float(input_scale),
            int(input_zero_point),
        )
        self.interpreter.set_tensor(self.input_detail["index"], quantized)
        self.interpreter.invoke()
        raw_output = self.interpreter.get_tensor(self.output_detail["index"])
        output_scale, output_zero_point = self.output_detail["quantization"]
        probability = _dequantize_output(
            raw_output,
            float(output_scale),
            int(output_zero_point),
        )

        self.assertEqual(quantized.dtype, np.int8)
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(np.all(probability >= 0.0))
        self.assertTrue(np.all(probability <= 1.0))

    def test_internal_tensors_are_integer_only(self) -> None:
        dtypes = {
            np.dtype(detail["dtype"])
            for detail in self.interpreter.get_tensor_details()
        }

        self.assertTrue(dtypes.issubset({np.dtype(np.int8), np.dtype(np.int32)}))
        self.assertNotIn(np.dtype(np.float32), dtypes)

    def test_metadata_records_train_only_calibration_and_normalization(self) -> None:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

        self.assertEqual(metadata["calibration_source"], "training split only")
        self.assertEqual(metadata["input_normalization"]["fitted_on"], "train")
        self.assertEqual(config["representative_dataset"]["recordings_used"], 514)
        self.assertEqual(config["supported_ops"], ["TFLITE_BUILTINS_INT8"])
        self.assertNotIn("float32", config["tensor_dtype_counts"])
        self.assertGreater(config["input_tensor"]["scale"], 0.0)
        self.assertGreater(config["output_tensor"]["scale"], 0.0)


if __name__ == "__main__":
    unittest.main()
