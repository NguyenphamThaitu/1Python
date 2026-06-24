# -*- coding: utf-8 -*-
"""
wall_detector.py
----------------
Module phát hiện "VẬT CẢN CHUNG" (tường, cây, cột, hộp, hoặc bất kỳ vật gì
KHÔNG nằm trong 80 nhãn mà YOLO được train để nhận diện).

TẠI SAO CẦN MODULE NÀY?
------------------------
YOLOv8 (và hầu hết model object detection) chỉ phát hiện được các vật thể
thuộc danh sách nhãn nó đã được HUẤN LUYỆN trước (ở đây là bộ dữ liệu COCO,
80 loại: person, car, chair, bottle...). "Tường", "cây", "cột điện", "bờ
rào"... KHÔNG có trong danh sách này, nên dù chiếm toàn bộ khung hình, YOLO
vẫn không trả ra bounding box nào cho chúng -> hệ thống không cảnh báo,
dù người dùng đang đi thẳng vào tường.

GIẢI PHÁP: MONOCULAR DEPTH ESTIMATION (MiDaS)
-----------------------------------------------
Thay vì hỏi "đây là vật gì?" (object detection), ta hỏi một câu khác hoàn
toàn: "ĐIỂM ẢNH NÀY GẦN HAY XA?" (depth estimation). Đây là bài toán khác
về bản chất — không cần biết tên vật, chỉ cần biết khoảng cách tương đối.

MiDaS (Multi-scale Dense prediction) là model AI mã nguồn mở (Intel ISL) dự
đoán "bản đồ độ sâu" (depth map) từ MỘT ảnh camera thường (không cần camera
depth chuyên dụng). Mỗi pixel trong depth map có 1 giá trị: giá trị CÀNG
LỚN -> điểm đó CÀNG GẦN ống kính (quy ước của MiDaS).

Ta dùng bản "MiDaS_small" — bản nhẹ nhất, chạy được trên CPU laptop với tốc
độ chấp nhận được cho đồ án (không cần real-time tuyệt đối vì đã chạy trên
thread riêng, không block hiển thị video).

CÁCH KẾT HỢP VỚI YOLO:
------------------------
- YOLO: trả lời "CÁI GÌ" (person, car...) cho vật thể có trong 80 nhãn.
- MiDaS: trả lời "CÓ VẬT CẢN KHÔNG, Ở ĐÂU" cho TẤT CẢ mọi thứ, kể cả vật
  không có tên trong COCO (tường, cây, cột...).
=> main.py sẽ ưu tiên đọc tên cụ thể nếu YOLO nhận diện được; nếu không,
   dùng cảnh báo chung "vật cản phía trước/trái/phải" từ MiDaS.

GIỚI HẠN (nên ghi vào báo cáo, mục "Hạn chế"):
- MiDaS dự đoán độ sâu TƯƠNG ĐỐI, không phải khoảng cách thật (mét), nên
  ngưỡng "gần" ở đây được hiệu chỉnh thủ công (xem WALL_NEAR_THRESHOLD
  trong config.py), có thể cần tinh chỉnh tùy độ cao đặt camera, góc nhìn.
- Độ chính xác kém hơn camera depth thật (LiDAR, stereo) hoặc cảm biến
  siêu âm/hồng ngoại chuyên dụng, nhưng phù hợp với đồ án dùng webcam đơn.
- Mặt phẳng đồng màu, ít chi tiết (tường trắng trơn) có thể khiến model dự
  đoán độ sâu kém ổn định hơn vật có texture rõ. Hướng phát triển có thể bổ
  sung cảm biến siêu âm (ultrasonic sensor) giá rẻ để chéo kiểm (cross-check).
"""

import time
import threading
import queue as _queue

import numpy as np
import cv2
import torch

from config import (
    WALL_NEAR_THRESHOLD,
    WALL_MEDIUM_THRESHOLD,
    WALL_REGION_BOTTOM_RATIO,
    WALL_GRID_COLS,
    WALL_MIN_COVERAGE_RATIO,
)


def load_midas_model(device: str):
    """
    Tải model MiDaS_small qua torch.hub (tự động download lần đầu, ~80MB,
    cần internet ở lần chạy đầu tiên; các lần sau dùng cache local).

    Trả về: (model, transform) — transform là phép biến đổi ảnh đầu vào
    bắt buộc phải dùng đúng cách MiDaS yêu cầu (resize, normalize...).
    """
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    model.to(device)
    model.eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform

    return model, transform


def compute_depth_map(model, transform, frame_bgr, device: str):
    """
    Chạy MiDaS trên 1 frame BGR (OpenCV), trả về depth map đã resize lại
    đúng kích thước frame gốc (H x W), giá trị float — CÀNG LỚN CÀNG GẦN.

    Lưu ý: depth map là giá trị THÔ (chưa chuẩn hóa cố định), vì MiDaS chỉ
    đảm bảo TÍNH TƯƠNG ĐỐI đúng trong CÙNG 1 frame, không đảm bảo thang đo
    giống nhau giữa các frame khác nhau. Vì vậy ta CHUẨN HÓA VỀ [0, 1] cho
    từng frame trước khi áp ngưỡng (xem normalize=True ở dưới).
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # Chuẩn hóa về [0, 1] theo MIN-MAX của CHÍNH frame này, để ngưỡng trong
    # config.py có ý nghĩa ổn định bất kể điều kiện sáng/cảnh thay đổi.
    d_min, d_max = depth_map.min(), depth_map.max()
    if d_max - d_min > 1e-6:
        depth_map = (depth_map - d_min) / (d_max - d_min)
    else:
        depth_map = np.zeros_like(depth_map)

    return depth_map


def analyze_depth_regions(depth_map, occupied_mask=None):
    """
    Chia phần DƯỚI khung hình (nơi vật cản tầm người đi thường xuất hiện —
    tường, cây, cột, người... đều có phần thân nằm ở nửa dưới khung hình
    nhiều hơn nửa trên là trời/trần) thành WALL_GRID_COLS cột theo chiều
    ngang (ví dụ 3 cột: trái/giữa/phải), rồi tính mức độ "gần" trung bình
    của từng cột.

    Tham số:
        depth_map: ma trận 2D (H x W), giá trị [0,1], càng lớn càng gần.
        occupied_mask: ma trận 2D cùng kích thước (bool), True ở những pixel
            ĐÃ được YOLO nhận diện ra vật cụ thể rồi (để loại trừ, tránh
            báo trùng 2 lần cho cùng 1 vật — vd: YOLO đã báo "ô tô" thì
            không cần module này báo thêm "vật cản" ở đúng vị trí đó).

    Trả về: list dict, mỗi dict ứng với 1 cột:
        {
            "column": int (0 = trái nhất),
            "direction": "left"/"center"/"right" (xem config WALL_GRID_COLS),
            "proximity": "near"/"medium"/"far",
            "coverage_ratio": tỉ lệ pixel "gần" trong cột này (0..1),
        }
    """
    h, w = depth_map.shape
    region_top = int(h * (1 - WALL_REGION_BOTTOM_RATIO))
    region = depth_map[region_top:h, :]

    if occupied_mask is not None:
        region_mask = occupied_mask[region_top:h, :]
    else:
        region_mask = None

    col_width = w // WALL_GRID_COLS
    results = []

    for col_idx in range(WALL_GRID_COLS):
        x_start = col_idx * col_width
        x_end = w if col_idx == WALL_GRID_COLS - 1 else (col_idx + 1) * col_width

        col_region = region[:, x_start:x_end]

        if region_mask is not None:
            col_mask = region_mask[:, x_start:x_end]
            # Chỉ xét các pixel CHƯA bị YOLO "chiếm" (chưa có nhãn cụ thể).
            valid_pixels = col_region[~col_mask]
        else:
            valid_pixels = col_region.flatten()

        if valid_pixels.size == 0:
            results.append({
                "column": col_idx,
                "proximity": "far",
                "coverage_ratio": 0.0,
                "mean_depth": 0.0,
            })
            continue

        mean_depth = float(valid_pixels.mean())
        near_ratio = float((valid_pixels >= WALL_NEAR_THRESHOLD).mean())
        medium_ratio = float((valid_pixels >= WALL_MEDIUM_THRESHOLD).mean())

        # Chỉ coi là "có vật cản đáng kể" nếu một TỈ LỆ ĐỦ LỚN pixel trong
        # cột đạt ngưỡng gần — tránh báo sai do vài pixel nhiễu lẻ tẻ.
        if near_ratio >= WALL_MIN_COVERAGE_RATIO:
            proximity = "near"
            coverage_ratio = near_ratio
        elif medium_ratio >= WALL_MIN_COVERAGE_RATIO:
            proximity = "medium"
            coverage_ratio = medium_ratio
        else:
            proximity = "far"
            coverage_ratio = medium_ratio

        results.append({
            "column": col_idx,
            "proximity": proximity,
            "coverage_ratio": coverage_ratio,
            "mean_depth": mean_depth,
        })

    return results


def column_to_direction(col_idx: int, total_cols: int) -> str:
    """Map chỉ số cột -> hướng trái/giữa/phải (đơn giản hóa cho mọi số cột)."""
    if total_cols <= 1:
        return "center"
    ratio = col_idx / (total_cols - 1)
    if ratio < 1 / 3:
        return "left"
    elif ratio > 2 / 3:
        return "right"
    else:
        return "center"


class AsyncDepthEstimator:
    """
    Chạy MiDaS trên thread nền riêng (tương tự AsyncDetector cho YOLO), để
    không block luồng hiển thị video. MiDaS thường CHẬM HƠN YOLOv8n khá
    nhiều trên CPU, nên chạy bất đồng bộ là bắt buộc, không phải tùy chọn.
    """

    def __init__(self, device: str):
        self._device = device
        self._model, self._transform = load_midas_model(device)
        self._frame_queue = _queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest_depth_map = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit_frame(self, frame):
        try:
            self._frame_queue.get_nowait()
        except _queue.Empty:
            pass
        self._frame_queue.put(frame.copy())

    def get_latest_depth_map(self):
        with self._lock:
            return self._latest_depth_map

    def _run(self):
        while True:
            frame = self._frame_queue.get()
            depth_map = compute_depth_map(self._model, self._transform, frame, self._device)
            with self._lock:
                self._latest_depth_map = depth_map


def proximity_to_vietnamese_generic(level: str) -> str:
    """Câu cảnh báo cho vật cản KHÔNG xác định được tên (tường/cây/cột...)."""
    mapping = {
        "near": "có vật cản rất gần, nguy hiểm",
        "medium": "có vật cản phía trước",
        "far": "",
    }
    return mapping.get(level, "")
