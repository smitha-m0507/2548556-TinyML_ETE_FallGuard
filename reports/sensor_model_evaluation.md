# Sensor 1D CNN evaluation

> Research prototype only. This model is not medically validated and
> must not be used as a substitute for emergency or clinical services.

## Model and experiment

- Input shape per recording: `(3000, 3)` (time steps, features).
- Input features: smartphone accelerometer x, y, and z axes.
- Target: recording-level FALL vs NON-FALL; timestamp-level fall
  onset/offset annotations are not present in UMAFall.
- Architecture: Conv1D(16, kernel 7) -> MaxPool -> Dropout(0.20) ->
  Conv1D(32, kernel 5) -> MaxPool -> Dropout(0.20) ->
  Conv1D(48, kernel 3) -> GlobalAveragePooling -> Dense(24) ->
  Dropout(0.30) -> Dense(1, sigmoid).
- Trainable parameters: 8,801.
- Saved Keras model size: 159,409 bytes.
- Epochs completed: 33.
- Best checkpoint epoch (lowest validation loss): 25.
- Training accuracy at best checkpoint: 0.9767.
- Validation accuracy at best checkpoint: 0.9720.
- Training loss at best checkpoint: 0.0647.
- Validation loss at best checkpoint: 0.0951.
- Class weighting: balanced using the training split only.
- Test data was loaded only after training and checkpoint selection.

## Held-out test results

- Recordings: 125.
- Class counts: 95 NON-FALL and 30 FALL.
- Threshold: 0.50.
- Accuracy: 0.9680.
- Precision: 0.9062.
- FALL recall (sensitivity): 0.9667.
- F1-score: 0.9355.
- Specificity: 0.9684.
- ROC-AUC: 0.9916.

### Confusion matrix

Rows are true labels and columns are predicted labels; order is
`NON-FALL`, `FALL`.

- True negatives: 92
- False positives: 3
- False negatives: 1
- True positives: 29

### False-negative fall recordings

| Participant | Recording | Predicted FALL probability |
|---|---|---:|
| Subject_07 | `UMAFall_Subject_07_Fall_backwardFall_1_2016-06-13_18-37-28` | 0.0349 |

## Metric interpretation

- FALL recall measures the fraction of fall recordings detected;
  low recall means more missed falls.
- Specificity measures the fraction of non-fall recordings correctly
  rejected; lower specificity means more false alarms.
- Precision measures how many predicted falls were actual falls.
- F1 balances precision and recall. ROC-AUC measures ranking across
  probability thresholds; it does not select a safe alert threshold.

## Limitations

- The evaluation unit is a complete recording, not an event-timed
  short window. No inference about detection latency is supported.
- The test set contains recordings from four held-out participants;
  results may not generalize to other populations or devices.
- Sensor input is dataset-derived and is not live hardware data.
- This experiment is not medical validation.

## Figures

- `reports/figures/training_accuracy.png`
- `reports/figures/validation_accuracy.png`
- `reports/figures/training_loss.png`
- `reports/figures/validation_loss.png`
- `reports/figures/confusion_matrix.png`

Machine-readable history and metrics are saved as
`reports/sensor_training_history.json` and
`reports/sensor_model_evaluation.json`.
