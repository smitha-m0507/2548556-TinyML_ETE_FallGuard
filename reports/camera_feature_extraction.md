# Camera feature extraction report

## Processing decision

- Source labels: {'ADL': 8, 'FALL': 3}.
- Recordings processed: 11.
- Target frame sampling: approximately 10.0 FPS.
- Total sampled frames: 5468.
- Sampled-frame count range: 410 to 525.
- Overall Pose-detected frames: 2707 (49.5%).
- Mean visible landmarks per frame: 3.51.
- Mean landmark visibility: 0.869.
- Pose model: `C:\Users\Admin\OneDrive\Desktop\FallGuard\models\camera\pose_landmarker_lite.task`.
- Landmark set: left/right shoulder, left/right hip, left/right knee
  and left/right ankle.
- Landmarks below visibility 0.5 are stored as NaN and excluded
  from normalization and geometry calculations.
- No missing landmark is interpolated or filled with a learned value.
- No frame is assigned an artificial FALL/NON-FALL label.

## Normalization

- Hip midpoint is the body origin.
- Body scale is the largest usable value among shoulder width, hip
  width and shoulder-to-hip distance.
- X and Y landmark coordinates are divided by body scale after
  subtracting the hip midpoint.
- This makes position and motion independent of person size and
  approximate camera distance.

## Temporal features

- Normalized x/y coordinates for each of eight critical landmarks.
- Visibility for each landmark.
- Body vertical and horizontal position.
- Body vertical displacement relative to the first valid pose.
- Body tilt from the shoulder-to-hip line relative to vertical.
- Hip x/y trajectory.
- Per-landmark and mean joint velocity.
- Horizontal and vertical body velocity.
- Five-frame landmark stability using window standard deviation.
- Absolute change in body vertical position.
- Mean pose visibility and pose-present indicator.

## Output structure

- Combined sequences: `C:\Users\Admin\OneDrive\Desktop\FallGuard\dataset\processed\camera\camera_feature_sequences.npz`.
- Combined array shape: `(11, 540, 52)`.
- Padding is only for the combined fixed-frame array.
- `valid_frame_mask` identifies real frames; padded entries remain NaN.
- Per-recording NPZ files and frame CSV files are in
  `dataset/processed/camera/recordings/`.
- Recording labels remain 0=ADL and 1=FALL. They apply to complete
  recordings only.

## Per-recording summaries

| Recording | Activity | Label | Sampled frames | Pose frames | Pose rate | Mean visible landmarks |
|---|---|---|---:|---:|---:|---:|
| ADL-bending_ | bending | ADL | 505 | 264 | 0.523 | 4.18 |
| ADL-climbing stairs (down)_ | climbing stairs (down) | ADL | 524 | 275 | 0.525 | 3.09 |
| ADL-Climbing stairs (up)_ | Climbing stairs (up) | ADL | 501 | 258 | 0.515 | 3.07 |
| ADL-hopping_ | hopping | ADL | 505 | 260 | 0.515 | 4.12 |
| ADL-Jogging_ | Jogging | ADL | 410 | 161 | 0.393 | 3.05 |
| ADL-Lying down and getting up from a bed_ | Lying down and getting up from a bed | ADL | 516 | 269 | 0.521 | 3.30 |
| ADL-sitting down (and up) on (from) a chair_ | sitting down (and up) on (from) a chair | ADL | 505 | 256 | 0.507 | 3.39 |
| ADL-Walking_ | Walking | ADL | 508 | 261 | 0.514 | 4.11 |
| FALL-Backwards_ | Backwards | FALL | 464 | 219 | 0.472 | 3.18 |
| FALL-Forward_ | Forward | FALL | 525 | 265 | 0.505 | 3.81 |
| FALL-Lateral_ | Lateral | FALL | 505 | 219 | 0.434 | 3.33 |

## Visualizations

- `dataset\processed\camera\visualizations\representative_camera_features.png`.
- `dataset\processed\camera\visualizations\camera_pose_detection_summary.png`.
- `dataset\processed\camera\visualizations\representative_pose_overlays.png`.

## Limitations

- The source has 11 recordings and no participant identifiers.
- No participant-independent split or model evaluation is claimed.
- The title/credit-card portions of clips can reduce or change
  Pose detection quality.
- Knees and ankles have lower visibility than shoulders and hips.
- Low-visibility frames are omitted from geometry rather than
  reconstructed.
- Recording-level labels do not prove that every frame contains
  the named activity.
- This stage creates features only; no camera classifier was trained
  and no camera accuracy was calculated.
- Normalized features are suitable for future temporal modeling
  but have not been medically or scientifically validated.
