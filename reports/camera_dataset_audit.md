# Camera dataset audit

## Video inventory

- ADL videos: 8.
- FALL videos: 3.
- Total videos: 11.
- Formats: {'.mp4': 11}.
- Total size: 85.19 MiB.
- Frames per second: [29.97].
- Frame dimensions: [{'width': 854, 'height': 480}].
- Duration range: 41.04 to 52.55 seconds.
- Decoded frame-count range: 1230 to 1575.
- Unreadable/corrupted videos: none.
- Frame-count mismatches: none.
- Duplicate SHA-256 groups: none.

## Labels and annotations

- Folder names provide the binary ADL/FALL recording labels.
- Filenames provide activity descriptions such as bending, walking
  and forward/lateral/backward fall.
- No participant identifiers or recording identifiers beyond filenames
  were found.
- No annotation, onset, offset, recovery, or participant manifests were
  found in the video folders.
- Precise fall onset and recovery timestamps cannot be claimed.

## Visual and content observations

- The fall clips show a moving person on a rooftop mat and contain
  no detectable second person in the representative Pose samples.
- ADL clips contain opening/closing title and credit cards.
- The camera appears stationary in the inspected clips.
- One person is visible in the representative interior and outdoor
  activity frames; this dataset should not be assumed to contain no
  multi-person footage without checking every frame.
- The activities are distinguishable in representative frames.
- FALL movements are visible in the middle portions of the fall clips;
  title cards occupy the opening and closing portions.

## Dataset quality

- All 11 MP4 files opened and decoded completely.
- Resolution and FPS are internally consistent.
- No exact duplicate files were found from SHA-256 hashes.
- Durations are roughly 41–53 seconds, but title cards create
  uninformative transitions and should be trimmed or excluded.
- Participant IDs are unavailable, so participant-independent camera
  leakage cannot be proven or ruled out.
- There is no true multi-class person identity split source.

## MediaPipe Pose feasibility

- MediaPipe Pose Lite model size: 5777746 bytes.
- Representative videos tested: 6.
- Sampled frames tested: 60.
- Frame-level pose detection success: 65.0%.
- Mean critical-landmark visibility: 0.822.
- Mean consecutive critical-keypoint displacement: 0.0975 in normalized image coordinates.
- Landmark visibility counts: left/right shoulder 39/39 and 39/39;
  left/right hip 39/39 and 39/39; left/right knee 26/39 and 23/39;
  left/right ankle 28/39 and 26/39.

The critical landmarks were shoulders, hips, knees and ankles.
Shoulders and hips were consistently visible in the representative
sample. Knees and ankles had lower visibility in some stair and
climbing frames and should be filtered by visibility in later
feature extraction.

## Recommended implementation

- Use a representative frame sampling rate near 10 FPS. This is
  much lower than the 29.97 FPS source while retaining roughly
  400–500 samples for each 41–53-second clip.
- Use normalized image-coordinate or MediaPipe world-coordinate
  landmarks; prefer the shoulders, hips, knees and ankles after
  confidence/visibility filtering.
- Temporal features are necessary: joint velocities, body tilt
  angle, hip-height trajectory, centroid velocity and landmark
  visibility variance.
- Start with a lightweight 1D CNN or temporal feature classifier.
  A small 1D CNN is suitable for a compact sequence; an LSTM is
  reasonable only after a sufficiently larger, more diverse dataset.
- Split by complete recording, never by extracted frames. With no
  participant IDs, use a file-disjoint stratified split if necessary:
  approximately 7 ADL/2 FALL train, 1/1 validation and 1/1 test.
  This is only a transparent placeholder and cannot prove
  participant-independent generalization.
- Available videos are insufficient for a reliable trained fall
  classifier: only 11 clips, one clip per recorded FALL direction
  and limited ADL coverage.
- First add a significantly larger and participant-labelled dataset
  with precise activity boundaries before interpreting model metrics.

## Reusable inspection command

```powershell
python -m src.camera.video_inspection
```

To add representative Pose inspection:

```powershell
python -m src.camera.video_inspection --pose-model <POSE_LITE_TASK>
```

This stage only inspects data. It does not extract every frame,
generate synthetic video, or train a camera model.
