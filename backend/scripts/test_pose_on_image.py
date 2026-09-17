"""
Run a single still image through the same detect -> crop -> landmark -> pose ->
classify path the live camera pipeline uses, so a photo can be checked directly
against the model's output instead of guessing from live video.

    python scripts/test_pose_on_image.py path/to/looking_down.jpg
    python scripts/test_pose_on_image.py path/to/looking_down.jpg path/to/straight.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from app.config import settings
from app.pipeline.engagement_engine import AttentionConfig, AttentionEngine
from app.pipeline.frame_distributor import _crop_with_margin
from app.pipeline.head_pose import HeadPose, angular_deviation, pose_from_matrix
from app.pipeline.mediapipe_init import FacePipelineConfig
from app.pipeline.yunet_detector import YuNetDetector


def analyse(path: str, detector: YuNetDetector, mp_pipeline: FacePipelineConfig, config: AttentionConfig) -> None:
    frame = cv2.imread(path)
    if frame is None:
        print(f"{path}: could not read image")
        return

    detections = detector.detect(frame)
    if not detections:
        print(f"{path}: no face detected")
        return
    det = max(detections, key=lambda d: d.score)

    crop = _crop_with_margin(frame, det, margin=0.35)
    if crop is None:
        print(f"{path}: crop failed")
        return

    result = mp_pipeline.process_crop(crop)
    if not result.facial_transformation_matrixes:
        print(f"{path}: face detected (score={det.score:.2f}, {det.size_px}px) but MediaPipe found no landmarks")
        return

    pose = pose_from_matrix(result.facial_transformation_matrixes[0])
    reference = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)  # demo-mode camera-facing reference
    dev_yaw, dev_pitch = angular_deviation(pose, reference)

    engine = AttentionEngine(config)
    engine.observe(0, 0.0, pose, face_px=det.size_px)
    state = engine.students[0].state

    print(
        f"{path}: face={det.size_px}px  "
        f"raw(yaw={pose.yaw:+.1f} pitch={pose.pitch:+.1f})  "
        f"dev(yaw={dev_yaw:+.1f} pitch={dev_pitch:+.1f})  "
        f"-> {state.value}"
    )


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)

    detector = YuNetDetector(
        settings.YUNET_MODEL_PATH,
        score_threshold=settings.YUNET_SCORE_THRESHOLD,
        nms_threshold=settings.YUNET_NMS_THRESHOLD,
    )
    mp_pipeline = FacePipelineConfig(max_faces=1, crop_pool_size=1)
    config = AttentionConfig.from_settings(settings)
    print(f"config: yaw_enter={config.yaw_enter_deg} yaw_exit={config.yaw_exit_deg} "
          f"desk_work_pitch={config.desk_work_pitch_deg} ema_alpha={config.ema_alpha}\n")

    for path in sys.argv[1:]:
        analyse(path, detector, mp_pipeline, config)


if __name__ == "__main__":
    main()
