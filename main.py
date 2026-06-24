# -*- coding: utf-8 -*-
"""
main.py
-------
Chương trình chính: đọc webcam, chạy YOLOv8 + tracking, ước lượng khoảng
cách/hướng/tốc độ lại gần của vật cản, và phát cảnh báo giọng nói tiếng Việt
cho người dùng khiếm thị.

CẢI TIẾN so với bản trước:
1. TRACKING (model.track + ByteTrack): mỗi vật cản có 1 track ID ổn định
   xuyên suốt nhiều frame -> cảnh báo không còn "nhấp nháy", và cho phép
   tính tốc độ lại gần/ra xa thực sự (đạo hàm diện tích theo thời gian).
2. LỌC THEO RELEVANT_CLASSES: chỉ xử lý các vật cản thực sự liên quan đến
   an toàn di chuyển (bỏ qua remote, toothbrush, v.v. mà YOLO vẫn nhận diện
   được nhưng vô nghĩa với người dùng).
3. ƯU TIÊN (OBSTACLE_PRIORITY) + MAX_ALERTS_PER_CYCLE: khi có nhiều vật cản
   cùng lúc, chỉ đọc cảnh báo N vật NGUY HIỂM NHẤT, tránh ngập cảnh báo.
4. CẢNH BÁO "ĐANG LẠI GẦN NHANH": phát hiện vật cản tăng tốc tiến tới (vd:
   xe đang chạy tới) và ưu tiên đọc cảnh báo này lên trước, kể cả khi vật
   chưa ở mức "near" theo diện tích tĩnh.
5. TỐI ƯU FPS: dùng half-precision (FP16) khi có GPU CUDA, dùng API
   ultralytics để chọn device thay vì phải import torch riêng.
"""

import time
import threading
import queue as _queue

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    MODEL_NAME,
    CONFIDENCE_THRESHOLD,
    INFERENCE_IMG_SIZE,
    TRACKER_CONFIG,
    USE_HALF_PRECISION_ON_GPU,
    LABEL_VI,
    RELEVANT_CLASSES,
    OBSTACLE_PRIORITY,
    DEFAULT_PRIORITY,
    MAX_ALERTS_PER_CYCLE,
    APPROACH_COOLDOWN_SECONDS,
    NEAR_COOLDOWN_SECONDS,
    ALERT_COOLDOWN_SECONDS,
    ENABLE_FLOW_OBSTACLE_DETECTION,
    FLOW_GRID_COLS,
    FLOW_ALERT_COOLDOWN_SECONDS,
    FLOW_NEAR_ALERT_COOLDOWN_SECONDS,
)
from distance_estimator import (
    estimate_proximity,
    estimate_direction,
    estimate_motion,
    proximity_to_vietnamese,
    direction_to_vietnamese,
    motion_to_vietnamese,
)
from voice_alert import VoiceAlertManager
from flow_obstacle_detector import (
    FlowObstacleDetector,
    column_to_direction,
    proximity_to_vietnamese_generic,
)

# Track ID không tồn tại lâu hơn khoảng này (giây) sẽ bị dọn khỏi lịch sử,
# tránh rò nhớ (memory leak) khi chạy liên tục nhiều giờ.
TRACK_HISTORY_MAX_AGE = 5.0
# Số điểm lịch sử tối đa lưu cho mỗi track (đủ để tính tốc độ, không cần nhiều).
TRACK_HISTORY_MAX_LEN = 10


class AsyncDetector:
    """
    Chạy YOLO tracking trên thread nền để không block luồng hiển thị video.

    - submit_frame(): gửi frame mới nhất để xử lý; nếu thread vẫn đang bận,
      frame cũ chưa kịp xử lý bị bỏ — luôn ưu tiên frame mới nhất.
    - get_latest_detections(): trả về kết quả detection gần nhất (thread-safe).
    """

    def __init__(self, model, device: str, half: bool):
        self._model = model
        self._device = device
        self._half = half
        self._frame_queue = _queue.Queue(maxsize=1)
        self._detections_lock = threading.Lock()
        self._latest_detections = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit_frame(self, frame):
        """Gửi frame mới. Bỏ frame cũ nếu chưa kịp xử lý để không bị trễ."""
        try:
            self._frame_queue.get_nowait()
        except _queue.Empty:
            pass
        self._frame_queue.put(frame.copy())

    def get_latest_detections(self):
        with self._detections_lock:
            return list(self._latest_detections)

    def _run(self):
        while True:
            frame = self._frame_queue.get()
            detections = _track_objects(self._model, frame, self._device, self._half)
            with self._detections_lock:
                self._latest_detections = detections


def build_occupied_mask(candidates, frame_height, frame_width):
    """
    Tạo mask (ma trận bool H x W) đánh dấu các vùng pixel ĐÃ được YOLO nhận
    diện ra vật cụ thể (person, car...). Dùng để loại trừ khi phân tích
    depth map ở wall_detector, tránh báo TRÙNG 2 lần cho cùng 1 vật
    (vd: đã báo "ô tô phía trước" thì không cần báo thêm "có vật cản phía
    trước" ở đúng vị trí ô tô đó).
    """
    mask = np.zeros((frame_height, frame_width), dtype=bool)
    for c in candidates:
        x1, y1, x2, y2 = c["box"]
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(x2), frame_width), min(int(y2), frame_height)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def process_flow_alerts(flow_regions, voice_alert):
    """
    Phát cảnh báo "vật cản chung" (tường/cây/cột/vật lạ...) dựa trên kết quả
    phân tích optical flow theo từng hướng (trái/giữa/phải).
    """
    for region in flow_regions:
        proximity = region["proximity"]
        if proximity == "far":
            continue

        direction = column_to_direction(region["column"], FLOW_GRID_COLS)
        direction_vi = direction_to_vietnamese(direction)
        proximity_vi = proximity_to_vietnamese_generic(proximity)

        message = f"{proximity_vi} {direction_vi}".strip()
        urgent = (proximity == "near")
        cooldown = FLOW_NEAR_ALERT_COOLDOWN_SECONDS if urgent else FLOW_ALERT_COOLDOWN_SECONDS

        # Khóa cảnh báo riêng theo HƯỚNG (không có track ID vì đây là vùng
        # ảnh chung, không phải 1 vật cụ thể có thể theo dõi qua từng frame).
        alert_key = f"flow_{direction}"
        voice_alert.maybe_alert(alert_key, message, urgent=urgent, cooldown=cooldown)


def draw_flow_overlay(frame, flow_regions, frame_width, frame_height):
    """Vẽ các ô màu mờ ở phần dưới khung hình minh họa vùng vật cản chung
    (tường/cây/vật lạ) mà optical flow phát hiện được, để demo/báo cáo."""
    from config import FLOW_REGION_BOTTOM_RATIO

    region_top = int(frame_height * (1 - FLOW_REGION_BOTTOM_RATIO))
    col_width = frame_width // FLOW_GRID_COLS

    color_map = {
        "near": (0, 0, 255),
        "medium": (0, 200, 255),
        "far": None,
    }

    overlay = frame.copy()
    for region in flow_regions:
        color = color_map.get(region["proximity"])
        if color is None:
            continue
        col_idx = region["column"]
        x_start = col_idx * col_width
        x_end = frame_width if col_idx == FLOW_GRID_COLS - 1 else (col_idx + 1) * col_width
        cv2.rectangle(overlay, (x_start, region_top), (x_end, frame_height), color, -1)

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)


def translate_label(label_en: str) -> str:
    return LABEL_VI.get(label_en, label_en)


def get_priority(label_en: str) -> int:
    return OBSTACLE_PRIORITY.get(label_en, DEFAULT_PRIORITY)


def get_box_color(proximity: str, motion: str):
    # Vật đang lại gần nhanh -> luôn tô đỏ để cảnh báo trực quan, bất kể
    # khoảng cách tĩnh hiện tại, vì đây là tín hiệu nguy hiểm sớm.
    if motion == "approaching" or proximity == "near":
        return (0, 0, 255)
    elif proximity == "medium":
        return (0, 255, 255)
    else:
        return (0, 255, 0)


def get_device_and_half():
    """
    Chọn device (cuda/cpu) và quyết định có dùng FP16 (half precision) hay
    không. Dùng API nội bộ của ultralytics (torch đã là dependency của nó)
    nên không cần import torch riêng trong main.py.
    """
    import torch  # ultralytics luôn kèm torch, import ở đây chỉ để check CUDA

    if torch.cuda.is_available():
        device = "cuda"
        half = USE_HALF_PRECISION_ON_GPU
        print(f"[INFO] Phát hiện GPU: {torch.cuda.get_device_name(0)} -> dùng GPU"
              f"{' (FP16)' if half else ''}.")
    else:
        device = "cpu"
        half = False  # FP16 không có lợi (thậm chí chậm hơn) trên CPU
        print("[INFO] Không có GPU -> dùng CPU.")
    return device, half


def _track_objects(model, frame, device: str, half: bool):
    """
    Chạy YOLO + tracker (ByteTrack) trên 1 frame, trả về list dict mô tả
    từng vật thể kèm track ID ổn định (None nếu tracker chưa gán được ID
    cho phát hiện đó ở frame này).
    """
    results = model.track(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=INFERENCE_IMG_SIZE,
        device=device,
        half=half,
        tracker=TRACKER_CONFIG,
        persist=True,
        verbose=False,
    )[0]

    detections = []
    boxes = results.boxes
    if boxes is None:
        return detections

    track_ids = boxes.id
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        class_id = int(box.cls[0])
        label_en = model.names[class_id]
        confidence = float(box.conf[0])
        track_id = int(track_ids[i].item()) if track_ids is not None else None

        detections.append({
            "box": (x1, y1, x2, y2),
            "label_en": label_en,
            "confidence": confidence,
            "track_id": track_id,
        })
    return detections


class TrackHistoryStore:
    """
    Lưu lịch sử (thời gian, diện tích bounding box) cho từng track ID, dùng
    để ước lượng tốc độ lại gần/ra xa (estimate_motion trong distance_estimator).
    Tự dọn dẹp track cũ không còn xuất hiện để tránh rò nhớ.
    """

    def __init__(self):
        self._history = {}  # track_id -> list[(timestamp, box_area)]

    def update(self, track_id, box_area: float, timestamp: float):
        if track_id is None:
            return
        hist = self._history.setdefault(track_id, [])
        hist.append((timestamp, box_area))
        if len(hist) > TRACK_HISTORY_MAX_LEN:
            del hist[0]

    def get(self, track_id):
        if track_id is None:
            return []
        return self._history.get(track_id, [])

    def cleanup(self, active_track_ids, now: float):
        stale = [
            tid for tid, hist in self._history.items()
            if tid not in active_track_ids
            and hist
            and (now - hist[-1][0]) > TRACK_HISTORY_MAX_AGE
        ]
        for tid in stale:
            del self._history[tid]


def process_detections(detections, frame, frame_width, frame_height,
                        voice_alert, history_store):
    """
    Lọc vật cản liên quan, ước lượng khoảng cách/hướng/tốc độ lại gần, chọn
    ra các vật cản đáng cảnh báo nhất trong chu kỳ này (theo độ ưu tiên),
    phát cảnh báo giọng nói, và vẽ bounding box lên frame.
    """
    frame_area = frame_width * frame_height
    now = time.time()

    # Bước 1: lọc theo RELEVANT_CLASSES + cập nhật lịch sử track + tính các
    # thuộc tính (proximity, direction, motion) cho từng vật.
    candidates = []
    active_track_ids = set()

    for det in detections:
        label_en = det["label_en"]
        if label_en not in RELEVANT_CLASSES:
            continue

        x1, y1, x2, y2 = det["box"]
        box_area = (x2 - x1) * (y2 - y1)
        box_center_x = (x1 + x2) / 2
        track_id = det["track_id"]

        if track_id is not None:
            active_track_ids.add(track_id)
            history_store.update(track_id, box_area, now)

        proximity = estimate_proximity(box_area, frame_area)
        direction = estimate_direction(box_center_x, frame_width)
        motion, speed = estimate_motion(history_store.get(track_id), frame_area)

        candidates.append({
            **det,
            "box_area": box_area,
            "proximity": proximity,
            "direction": direction,
            "motion": motion,
            "speed": speed,
        })

    history_store.cleanup(active_track_ids, now)

    # Bước 2: chọn vật cần CẢNH BÁO BẰNG GIỌNG NÓI trong chu kỳ này.
    # Ưu tiên: vật đang lại gần nhanh > vật "near" > vật "medium",
    # và trong cùng mức thì ưu tiên theo OBSTACLE_PRIORITY (xe > người > ghế...).
    alertable = [c for c in candidates if c["proximity"] in ("near", "medium")
                 or c["motion"] == "approaching"]

    def sort_key(c):
        urgency_rank = 0
        if c["motion"] == "approaching":
            urgency_rank = 3
        elif c["proximity"] == "near":
            urgency_rank = 2
        elif c["proximity"] == "medium":
            urgency_rank = 1
        return (urgency_rank, get_priority(c["label_en"]))

    alertable.sort(key=sort_key, reverse=True)
    to_alert = alertable[:MAX_ALERTS_PER_CYCLE]
    alert_ids = {id(c) for c in to_alert}

    # Bước 3: phát cảnh báo cho các vật đã chọn.
    for c in to_alert:
        label_vi = translate_label(c["label_en"])
        direction_vi = direction_to_vietnamese(c["direction"])

        if c["motion"] == "approaching":
            # Câu cảnh báo nhấn mạnh tốc độ lại gần — quan trọng nhất.
            message = f"Chú ý, {label_vi} {direction_vi} đang lại gần nhanh"
            urgent = True
            cooldown = APPROACH_COOLDOWN_SECONDS
        else:
            proximity_vi = proximity_to_vietnamese(c["proximity"])
            message = f"{label_vi} {direction_vi}, {proximity_vi}"
            urgent = (c["proximity"] == "near")
            cooldown = NEAR_COOLDOWN_SECONDS if urgent else ALERT_COOLDOWN_SECONDS

        # Dùng track_id làm khóa cảnh báo nếu có (ổn định, tránh nhầm vật);
        # fallback về nhãn+hướng nếu tracker chưa gán được ID (hiếm, frame đầu).
        alert_key = c["track_id"] if c["track_id"] is not None else f"{c['label_en']}_{c['direction']}"

        voice_alert.maybe_alert(alert_key, message, urgent=urgent, cooldown=cooldown)

    voice_alert.cleanup_stale_keys(active_track_ids)

    # Bước 4: vẽ bounding box cho TẤT CẢ vật liên quan (không chỉ vật được
    # đọc cảnh báo), để phục vụ demo/báo cáo trực quan.
    for c in candidates:
        x1, y1, x2, y2 = c["box"]
        color = get_box_color(c["proximity"], c["motion"])
        thickness = 3 if id(c) in alert_ids else 2
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

        motion_vi = motion_to_vietnamese(c["motion"])
        track_label = f"#{c['track_id']}" if c["track_id"] is not None else ""
        display_text = (
            f"{c['label_en']}{track_label} {c['confidence']:.2f} "
            f"[{c['proximity']}/{c['direction']}]"
            + (f" {motion_vi}" if motion_vi else "")
        )
        cv2.putText(
            frame, display_text,
            (int(x1), max(int(y1) - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
        )

    return candidates


def open_camera(camera_index: int):
    """
    Mở webcam, ưu tiên backend DirectShow (CAP_DSHOW) trên Windows vì
    backend mặc định MSMF (Media Foundation) hay gặp lỗi "can't grab frame"
    với một số webcam/driver (lỗi -1072873822, OnReadSample error...).
    Nếu CAP_DSHOW không mở được (vd: trên Linux/macOS không có backend này),
    tự động fallback về cách mở mặc định.
    """
    import sys

    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
        print("[CẢNH BÁO] Không mở được webcam qua CAP_DSHOW, thử cách mặc định...")

    return cv2.VideoCapture(camera_index)


def main():
    device, half = get_device_and_half()

    print("[INFO] Đang tải model YOLOv8...")
    model = YOLO(MODEL_NAME)

    print("[INFO] Đang khởi tạo webcam...")
    cap = open_camera(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("[LỖI] Không thể mở webcam. Kiểm tra:")
        print("      1. CAMERA_INDEX trong config.py (thử đổi 0 -> 1 hoặc 2)")
        print("      2. Có app khác (Zoom/Teams/Camera) đang dùng webcam không -> tắt hết rồi thử lại")
        print("      3. Webcam có hoạt động bình thường trong app Camera của Windows không")
        return

    voice_alert = VoiceAlertManager()
    detector = AsyncDetector(model, device, half)
    history_store = TrackHistoryStore()

    # Khởi tạo module phát hiện vật cản chung bằng optical flow (nhẹ, không
    # cần model AI, không cần internet, không cần thread riêng).
    flow_detector = None
    if ENABLE_FLOW_OBSTACLE_DETECTION:
        flow_detector = FlowObstacleDetector()
        print("[INFO] Đã bật phát hiện vật cản chung bằng optical flow "
              "(tường/cây/cột... khi đang di chuyển tới).")

    voice_alert.maybe_alert("system_start", "Hệ thống đã sẵn sàng", urgent=False)
    print("[INFO] Hệ thống đang chạy. Nhấn 'q' để thoát.")

    prev_time = time.time()
    consecutive_failures = 0
    MAX_CONSECUTIVE_FAILURES = 30  # ~1 giây ở 30fps trước khi coi là webcam hỏng thật

    while True:
        ret, frame = cap.read()
        if not ret:
            consecutive_failures += 1
            print(f"[CẢNH BÁO] Không đọc được frame ({consecutive_failures}/"
                  f"{MAX_CONSECUTIVE_FAILURES}) - lỗi tạm thời, đang thử lại...")
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print("[LỖI] Webcam không phản hồi liên tục. Dừng chương trình.")
                print("      Kiểm tra: app khác đang chiếm webcam, dây cắm/driver, "
                      "hoặc đổi CAMERA_INDEX trong config.py.")
                break
            time.sleep(0.05)
            continue
        consecutive_failures = 0

        frame_height, frame_width = frame.shape[:2]

        # Gửi frame mới nhất cho detector thread (không block)
        detector.submit_frame(frame)

        # Lấy kết quả detection mới nhất để cảnh báo + vẽ ngay
        detections = detector.get_latest_detections()
        candidates = process_detections(detections, frame, frame_width, frame_height,
                                         voice_alert, history_store)

        # --- Phát hiện vật cản chung (tường/cây/cột...) bằng optical flow ---
        if flow_detector is not None:
            occupied_mask = build_occupied_mask(candidates, frame_height, frame_width)
            flow_regions = flow_detector.process(frame, occupied_mask=occupied_mask)
            process_flow_alerts(flow_regions, voice_alert)
            draw_flow_overlay(frame, flow_regions, frame_width, frame_height)

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if current_time != prev_time else 0.0
        prev_time = current_time
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}  |  Device: {device}{' (FP16)' if half else ''}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

        cv2.imshow("He thong phat hien vat can cho nguoi mu - Nhan 'q' de thoat", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Người dùng yêu cầu thoát.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
