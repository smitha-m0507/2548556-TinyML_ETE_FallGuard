export type SensorPrediction = {
  input_name: string
  predicted_label: 'ADL' | 'FALL'
  probability_adl: number
  probability_fall: number
  threshold: number
  source_type: 'sensor_upload' | 'sensor_replay'
  created_at: string
}

export type ReplayPrediction = {
  window: number
  source_rows: number
  recording_progress: number
  predicted_label: 'ADL' | 'FALL'
  probability_adl: number
  probability_fall: number
  threshold: number
}

export type SensorReplay = {
  input_name: string
  predictions: ReplayPrediction[]
  note: string
  created_at: string
}

export type StatusResponse = {
  sensor_ready: boolean
  camera_feature_extraction_ready: boolean
  camera_classification_available: false
  sensor_artifacts: {
    tflite_model: boolean
    keras_model: boolean
    normalization: boolean
    preprocessing_config: boolean
    evaluation_report: boolean
    quantisation_report: boolean
  }
  camera_artifacts: {
    pose_model: boolean
    feature_report: boolean
    feature_dataset: boolean
    visualizations: boolean
  }
}

export type ModelInfo = {
  model_available: boolean
  input_shape: number[] | null
  architecture: string
  trainable_parameters: number | null
  keras_model_size_bytes: number | null
  model_size_bytes: number | null
  threshold: number | null
  input_dtype: string | null
  output_dtype: string | null
  size_reduction_percent: number | null
  metrics: {
    accuracy: number | null
    precision: number | null
    recall: number | null
    f1_score: number | null
    specificity: number | null
    roc_auc: number | null
  }
  confusion_matrix: Record<string, unknown>
}

export type CameraAnalysis = {
  analysis_type: 'pose_features_only'
  classification_available: false
  label: 'UNLABELED'
  sampled_frame_count: number
  pose_detected_frames: number
  pose_detection_rate: number
  mean_visible_landmarks: number
  mean_landmark_visibility: number
  source_fps: number
  duration_seconds: number
  source_width: number
  source_height: number
  feature_names: string[]
  frames_returned: number
  features_truncated: boolean
  frame_features: Array<Array<number | null>>
}

export type CameraLiveAnalysis = {
  analysis_type: 'live_pose_heuristic'
  classification_available: true
  experimental_label: 'ADL' | 'FALL' | 'UNCERTAIN'
  experimental_probability_fall: number
  experimental_probability_adl: number
  experimental_reasons: string[]
  pose_present: boolean
  sampled_frame_count: number
  pose_detected_frames: number
  pose_detection_rate: number
  mean_visible_landmarks: number
  mean_landmark_visibility: number
  source_fps: number
  duration_seconds: number
  source_width: number
  source_height: number
  feature_names: string[]
  frames_returned: number
  features_truncated: boolean
  frame_features: Array<Record<string, number | null>>
  bbox: [number, number, number, number] | null
}

export type CameraSample = {
  sample_id: string
  name: string
  category: 'ADL' | 'FALL'
  size_bytes: number
  video_url: string
}

export type HistoryResponse = {
  entries: SensorPrediction[]
  count: number
}
