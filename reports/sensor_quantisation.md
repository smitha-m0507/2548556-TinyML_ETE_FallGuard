# Sensor model full-INT8 quantisation

> This is an offline software conversion and evaluation. No physical
> hardware deployment or medical validation is claimed.

## What was converted

- Original model: `models/sensor/fall_detection_1dcnn.keras`.
- Quantized model: `models/sensor/fallguard_sensor_int8.tflite`.
- Input shape: `(3000, 3)` per sequence; TFLite batch shape
  is `[1, 3000, 3]`.
- Calibration: all 514 genuine training recordings, already processed
  by the same resampling and train-fitted normalization pipeline used
  for model training (374 NON-FALL and 140 FALL).
- Validation and test splits were not used for representative calibration.
- Best-checkpoint verification: Keras weights exactly match epoch 25 with the lowest recorded validation loss.

## Quantisation overview

Quantisation represents floating-point values with a smaller integer
range plus a scale and zero point. INT8 weights and activations usually
reduce storage and can improve inference efficiency on supported
processors. Representative calibration runs real training inputs
through the float model to estimate activation ranges; it does not
retrain the network.

During conversion, learned floating-point weights are mapped to INT8 values
using quantization scales and zero points. Calibration samples establish
activation ranges so intermediate activations can also be represented as
INT8; accumulator and shape-related tensors may remain INT32.

The converter was restricted to `TFLITE_BUILTINS_INT8`, with INT8 input
and output types. It was not allowed to fall back to Select TF Ops or
floating-point operators. Training-time per-axis standardization
remains part of the application input pipeline; the TFLite input scale
and zero point are applied after that normalization.

## Tensor and operator verification

- Input: `int8`, shape `[1, 3000, 3]`,
  scale `0.07556993514`, zero point `0`.
- Output: `int8`, shape `[1, 1]`,
  scale `0.00390625`, zero point `-128`.
- Tensor data types: `{'int8': 25, 'int32': 12}`.
- Built-in operators: `CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, LOGISTIC, MAX_POOL_2D, MEAN, RESHAPE`.
- The 0.5 FALL threshold corresponds to INT8 output code `0`.
- No floating-point tensors remained in the converted interpreter graph.
- Original Keras model SHA-256 was unchanged by conversion.
- Interpreter inference succeeded; dequantized sigmoid scores were finite
  and within [0, 1].

To use the quantized model, first apply the saved training mean and
standard deviation to raw x/y/z sensor values, then quantize each
normalized value with `round(value / input_scale + input_zero_point)`
and clamp to the INT8 range. Convert the output score using
`(int8_value - output_zero_point) * output_scale`.

## Test-set comparison

Both models were evaluated on the same untouched 125-recording test
split at threshold 0.5. The test data was loaded only after the
representative dataset and TFLite model were created.

| Metric | Keras float32 | TFLite INT8 | Change |
|---|---:|---:|---:|
| Accuracy | 0.9680 | 0.9680 | +0.0000 |
| Precision | 0.9062 | 0.9062 | +0.0000 |
| FALL recall | 0.9667 | 0.9667 | +0.0000 |
| F1-score | 0.9355 | 0.9355 | +0.0000 |
| Specificity | 0.9684 | 0.9684 | +0.0000 |
| ROC-AUC | 0.9916 | 0.9916 | -0.0000 |

### Confusion matrices

Rows are true labels and columns are predicted labels; order is
`NON-FALL`, `FALL`.

- Keras float32: `[[92, 3], [1, 29]]`.
- TFLite INT8: `[[92, 3], [1, 29]]`.

### Model sizes

- Keras model: 159,409 bytes.
- TFLite model: 20,856 bytes.
- Size reduction: 138,553 bytes (86.92%).

The same 0.5 threshold was applied after dequantizing the INT8
sigmoid output. Quantized scores have finite resolution, described
by the output scale; scores near 0.5 can therefore move across the
classification threshold. The saved output scale/zero point allow
the corresponding integer threshold to be reproduced.

## Limitations

- Model evaluation is trial-level because the source labels do not
  include fall onset/offset times.
- The test set contains recordings from four held-out participants;
  performance may differ on other people, devices, or sensor placement.
- INT8 suitability does not demonstrate latency, power use, or
  successful deployment on a target microcontroller.
- Quantized scores and the threshold require validation on target
  hardware before any real-world use.
- TensorFlow 2.21 reports that `tf.lite.Interpreter` is deprecated in favor
  of LiteRT's interpreter API for future runtime migrations.
- This project is not medically validated.

Quantization settings and tensor scales are in
`reports/sensor_quantisation_config.json`; model/test metrics are in
`reports/sensor_quantisation_metrics.json`.
