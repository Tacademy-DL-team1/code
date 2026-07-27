"""RF-DETR 분할과 EfficientNet-B0 분류를 결합한 영상 추론 파이프라인.

Notion의 '현재 최종 코드' 중 영상 추론 코드를 저장소 구조에 맞게 정리한
버전입니다. 분류 모델은 Custom Pooling과 MLP head를 사용하는
EfficientNet-B0입니다.
"""

import os
from collections import deque
from pathlib import Path

import cv2
import supervision as sv
import torch
import torch.nn.functional as F
from PIL import Image
from rfdetr import RFDETRSegLarge
from torch import nn
from torchvision import models, transforms


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(
    os.environ.get("CONSTRUCTION_SAFETY_PROJECT_ROOT", REPOSITORY_ROOT)
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "pipeline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_VIDEO_PATH = PROJECT_ROOT / "samples" / "videos" / "input_video.mp4"
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "rfdetr_efficientnet_output.mp4"
RFDETR_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "detection"
    / "rfdetr"
    / "checkpoint_best_ema_v2.pth"
)
EFFICIENTNET_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "classification"
    / "efficientnet"
    / "efficientnet_hook_classifier_best.pth"
)


class CustomPooling(nn.Module):
    """Global average pooling과 max pooling의 특징을 결합합니다."""

    def __init__(self):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        return torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)


def build_efficientnet_classifier():
    """Notion 학습 코드와 동일한 EfficientNet-B0 구조를 생성합니다."""

    classifier = models.efficientnet_b0(weights=None)
    classifier.avgpool = CustomPooling()
    classifier.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(1280 * 2, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(),
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(512, 2),
    )
    return classifier


def load_checkpoint_state_dict(checkpoint_path, device):
    """일반 state_dict와 학습 체크포인트 형식을 모두 지원합니다."""

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    return {
        key.removeprefix("module.").removeprefix("model."): value
        for key, value in state_dict.items()
    }


# ============================================================
# 1. AI 모델 로드
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"디바이스: {device}")

for checkpoint_path in (RFDETR_CHECKPOINT_PATH, EFFICIENTNET_CHECKPOINT_PATH):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {checkpoint_path}")

print("1단계: RF-DETR Segmentation 모델을 불러옵니다.")
detection_model = RFDETRSegLarge(
    pretrain_weights=str(RFDETR_CHECKPOINT_PATH)
)

print("2단계: 개조된 EfficientNet-B0 분류 모델을 불러옵니다.")
classification_model = build_efficientnet_classifier()
classification_state_dict = load_checkpoint_state_dict(
    EFFICIENTNET_CHECKPOINT_PATH,
    device,
)
classification_model.load_state_dict(classification_state_dict, strict=True)
classification_model = classification_model.to(device)
classification_model.eval()

classification_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# 2. 클래스 맵 및 추론 설정
# ============================================================
RF_DETR_CLASSES = {
    1: "harness",
    2: "hook",
    3: "lanyard",
    4: "lifeline",
    5: "worker",
}
HOOK_CLASS_IDS = {2}
WORKER_CLASS_IDS = {5}

DETECTION_THRESHOLD = 0.4
CROP_MARGIN_RATIO = 0.5
CONNECTED_THRESHOLD = 0.85
HISTORY_LENGTH = 15

tracker = sv.ByteTrack()
smoother = sv.DetectionsSmoother()
hook_probability_history = {}

mask_annotator = sv.MaskAnnotator()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()


# ============================================================
# 3. 영상 프레임별 처리
# ============================================================
capture = cv2.VideoCapture(str(INPUT_VIDEO_PATH))
if not capture.isOpened():
    raise FileNotFoundError(f"입력 영상을 열 수 없습니다: {INPUT_VIDEO_PATH}")

width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = capture.get(cv2.CAP_PROP_FPS)
total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

print("\n======= 원본 영상 정보 =======")
print(f"해상도: {width}x{height}")
print(f"FPS: {fps}")
print(f"총 프레임: {total_frames}")
print("==============================\n")

if width <= 0 or height <= 0 or fps <= 0:
    capture.release()
    raise ValueError(f"영상 정보가 올바르지 않습니다: {INPUT_VIDEO_PATH}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO_PATH),
    fourcc,
    fps,
    (width, height),
)
if not writer.isOpened():
    capture.release()
    raise RuntimeError(f"출력 영상을 생성할 수 없습니다: {OUTPUT_VIDEO_PATH}")

print("영상 처리를 시작합니다.")
frame_index = 0

try:
    while capture.isOpened():
        success, frame = capture.read()
        if not success:
            break

        frame_index += 1
        if frame_index % 30 == 0 or frame_index == total_frames:
            progress = (
                (frame_index / total_frames) * 100 if total_frames else 0.0
            )
            print(
                f"처리 중: [{frame_index}/{total_frames}] "
                f"({progress:.1f}%)"
            )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        detections = detection_model.predict(
            images=pil_image,
            threshold=DETECTION_THRESHOLD,
        )

        # 일부 supervision 버전에서 smoother가 임의 metadata를 처리하지
        # 못하는 문제를 피하기 위해 Notion 코드와 동일하게 초기화합니다.
        if hasattr(detections, "metadata") and isinstance(
            detections.metadata,
            dict,
        ):
            detections.metadata = {}

        detections = tracker.update_with_detections(detections)
        detections = smoother.update_with_detections(detections)

        active_workers = []
        tracker_ids = detections.tracker_id
        if tracker_ids is not None:
            for index in range(len(detections.xyxy)):
                class_id = int(detections.class_id[index])
                if class_id not in WORKER_CLASS_IDS:
                    continue

                x1, y1, x2, y2 = map(int, detections.xyxy[index])
                worker_id = int(tracker_ids[index])
                active_workers.append(
                    {
                        "id": worker_id,
                        "bbox": (x1, y1, x2, y2),
                        "top_center": (x1 + (x2 - x1) // 2, y1),
                    }
                )

        custom_labels = []
        hook_alerts = []

        for index in range(len(detections.xyxy)):
            xyxy = detections.xyxy[index]
            class_id = int(detections.class_id[index])
            confidence = float(detections.confidence[index])
            tracker_id = (
                int(tracker_ids[index]) if tracker_ids is not None else index
            )
            class_name = RF_DETR_CLASSES.get(
                class_id,
                f"class_{class_id}",
            )

            if class_id not in HOOK_CLASS_IDS:
                if class_id in WORKER_CLASS_IDS:
                    custom_labels.append(f"Worker:{tracker_id}")
                else:
                    custom_labels.append(
                        f"ID:{tracker_id} {class_name} {confidence:.2f}"
                    )
                continue

            xmin, ymin, xmax, ymax = map(int, xyxy)
            hook_center_x = xmin + (xmax - xmin) // 2
            hook_center_y = ymin + (ymax - ymin) // 2

            matched_worker = None
            for worker in active_workers:
                wx1, wy1, wx2, wy2 = worker["bbox"]
                if (
                    wx1 <= hook_center_x <= wx2
                    and wy1 <= hook_center_y <= wy2
                ):
                    matched_worker = worker
                    break

            hook_width = xmax - xmin
            hook_height = ymax - ymin
            margin = int(
                max(hook_width, hook_height) * CROP_MARGIN_RATIO
            )
            crop_xmin = max(0, xmin - margin)
            crop_ymin = max(0, ymin - margin)
            crop_xmax = min(width, xmax + margin)
            crop_ymax = min(height, ymax + margin)
            cropped_image = frame_rgb[
                crop_ymin:crop_ymax,
                crop_xmin:crop_xmax,
            ]

            if cropped_image.size == 0:
                custom_labels.append(
                    f"Hook:{tracker_id} {confidence:.2f} invalid crop"
                )
                continue

            input_tensor = classification_transform(
                Image.fromarray(cropped_image)
            ).unsqueeze(0).to(device)

            with torch.inference_mode():
                logits = classification_model(input_tensor)
                probabilities = F.softmax(logits, dim=1)

            # 학습 코드의 라벨 순서: 0=connected, 1=unconnected
            connected_probability = probabilities[0, 0].item()
            history = hook_probability_history.setdefault(
                tracker_id,
                deque(maxlen=HISTORY_LENGTH),
            )
            history.append(connected_probability)
            average_connected_probability = sum(history) / len(history)

            if average_connected_probability >= CONNECTED_THRESHOLD:
                status = "connected"
                score = average_connected_probability * 100
                custom_labels.append(f"H:{tracker_id} SAFE")
            else:
                status = "unconnected"
                score = (1 - average_connected_probability) * 100
                custom_labels.append(f"H:{tracker_id} DANGER")

            hook_alerts.append(
                (
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                    status,
                    score,
                    tracker_id,
                    matched_worker,
                )
            )

        annotated_frame = mask_annotator.annotate(
            scene=frame.copy(),
            detections=detections,
        )
        annotated_frame = box_annotator.annotate(
            scene=annotated_frame,
            detections=detections,
        )
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame,
            detections=detections,
            labels=custom_labels,
        )

        for (
            xmin,
            ymin,
            xmax,
            ymax,
            status,
            score,
            hook_id,
            worker,
        ) in hook_alerts:
            color = (0, 255, 0) if status == "connected" else (0, 0, 255)
            safety_label = "SAFE" if status == "connected" else "DANGER"

            if worker:
                alert_text = (
                    f"[ W:{worker['id']} - {safety_label} "
                    f"{score:.1f}% ]"
                )
                hook_center = (
                    xmin + (xmax - xmin) // 2,
                    ymin + (ymax - ymin) // 2,
                )
                cv2.line(
                    annotated_frame,
                    worker["top_center"],
                    hook_center,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            else:
                alert_text = (
                    f"[ UNKNOWN W - {safety_label} {score:.1f}% ]"
                )

            cv2.rectangle(
                annotated_frame,
                (xmin, ymin),
                (xmax, ymax),
                color,
                4,
            )
            cv2.putText(
                annotated_frame,
                alert_text,
                (xmin, max(30, ymin - 35)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        writer.write(annotated_frame)
finally:
    capture.release()
    writer.release()

print(f"\n영상 처리가 완료되었습니다: {OUTPUT_VIDEO_PATH}")
