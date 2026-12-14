# UMAFall sensor preprocessing report

## Source and input

- Source: `dataset\raw\UMAFall_Dataset_corrected_version` (corrected UMAFall copy)
- Recordings: 746 from 19 participants.
- Labels: `FALSE` = non-fall; `TRUE` = fall, taken from recording metadata.
- Class counts: {'non_fall': 538, 'fall': 208}.
- Sensor: smartphone accelerometer (`sensor_type=0`, `sensor_id=0`),
  which is consistently present in the inspected recordings.
- Features: x_axis, y_axis, z_axis.
- Output sequence shape per recording: (3000, 3).
- Each complete recording is interpolated across its observed timestamp
  range. The source does not specify timestamp units; no unit conversion
  or absolute sampling-rate claim is made.

## Labels and limitations

- Labels apply to whole recordings. The source does not provide fall
  onset/offset timestamps, so this dataset supports trial-level
  classification, not verified event-localized window labels.
- All data rows passed strict numeric/schema checks after trimming
  trailing empty CSV fields; no malformed rows were skipped.
- This is a research prototype and is not medically validated.

## Participant-disjoint splits

| Split | Recordings | Non-fall | Fall | Participants |
|---|---:|---:|---:|---|
| train | 514 | 374 | 140 | Subject_01, Subject_02, Subject_04, Subject_06, Subject_09, Subject_10, Subject_13, Subject_15, Subject_16, Subject_18, Subject_19 |
| validation | 107 | 69 | 38 | Subject_03, Subject_11, Subject_14, Subject_17 |
| test | 125 | 95 | 30 | Subject_05, Subject_07, Subject_08, Subject_12 |

Participants are assigned as whole groups before model input is
normalized. The mean and standard deviation are fitted only on the
training split and then applied unchanged to validation and test.

## Artifacts

- `train.npz`, `validation.npz`, `test.npz`: normalized `X`, binary
  `y`, participant IDs, recording IDs, and feature names.
- `normalization.npz`: training-only per-feature mean and standard
  deviation.
- `preprocessing_config.json`: machine-readable settings and split
  membership.
