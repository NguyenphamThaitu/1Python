# -*- coding: utf-8 -*-
"""
flow_obstacle_detector.py
--------------------------
Module phát hiện "VẬT CẢN CHUNG" (tường, cây, cột, hộp, hoặc bất kỳ vật gì
KHÔNG nằm trong 80 nhãn YOLO/COCO) bằng OPTICAL FLOW — nhẹ hơn MiDaS RẤT
NHIỀU, phù hợp máy chỉ có CPU (vd: laptop i5, không GPU rời).

TẠI SAO KHÔNG DÙNG MIDAS (DEPTH ESTIMATION) NỮA?
--------------------------------------------------
MiDaS là model AI (mạng neural sâu) chạy trên TOÀN BỘ ảnh mỗi frame, rất
nặng tính toán trên CPU (có thể mất 100-300ms/frame trên i5 không GPU rời).
Khi chạy song song với YOLO (cũng cần CPU), máy bị quá tải, giật lag nặng.

GIẢI PHÁP NHẸ HƠN: OPTICAL FLOW (DÒNG CHẢY CHUYỂN ĐỘNG QUANG HỌC)
--------------------------------------------------------------------
Optical flow là kỹ thuật tính toán THUẦN ẢNH (không cần model AI), đo
"mỗi điểm ảnh đã di chuyển bao nhiêu, theo hướng nào" giữa 2 frame liên
tiếp. Đây là phép toán cổ điển trong Computer Vision, cực nhẹ so với deep
learning, chạy tốt trên CPU yếu.

NGUYÊN LÝ VẬT LÝ ĐỨNG SAU (Time-to-Collision qua optical flow divergence):
----------------------------------------------------------------------------
Khi camera (người dùng) DI CHUYỂN THẲNG TỚI một vật cản đứng yên (tường,
cây, cột...), theo nguyên lý phối cảnh (perspective projection), các điểm
trên vật đó sẽ "NỞ RA" (giãn ra xa tâm ảnh) trong khung hình, và tốc độ nở
ra này TĂNG NHANH khi khoảng cách tới vật giảm dần (sắp đụng).

Hiện tượng này được gọi là "optical flow divergence" hoặc trong lĩnh vực
côn trùng học/robotics gọi là "looming" (hiệu ứng "phình to khi sắp va
chạm" — chính cơ chế ruồi/ong dùng để né vật cản, không cần đo độ sâu!).

Cách tính:
1. Tính optical flow dense (mỗi pixel có 1 vector chuyển động (dx, dy)).
2. Với mỗi vùng ảnh (ví dụ 1 trong 3 cột trái/giữa/phải), tính DIVERGENCE
   của flow field trong vùng đó: divergence dương lớn = các vector flow
   đang "tản ra" = vật trong vùng đó đang tới gần nhanh.
3. Vùng nào divergence vượt ngưỡng -> cảnh báo "vật cản phía trước/trái/
   phải", KHÔNG cần biết tên vật là gì.

Bổ sung: vùng ảnh có TEXTURE THẤP (đồng màu, ít chi tiết — đặc trưng của
tường trơn) mà flow không tính được tốt (optical flow cần có "đặc điểm"
để theo dõi) sẽ được coi là "không xác định" và bỏ qua, tránh báo sai.

ƯU ĐIỂM SO VỚI MIDAS:
- Nhẹ hơn 10-50 lần (chỉ là phép toán OpenCV cổ điển, không phải neural net).
- Không cần tải model, không cần internet lần đầu.
- Chạy tốt trên CPU yếu, không tranh tài nguyên với YOLO.

HẠN CHẾ (ghi vào báo cáo, mục "Hạn chế"):
- CHỈ phát hiện được vật cản khi NGƯỜI DÙNG (camera) ĐANG DI CHUYỂN TỚI nó.
  Nếu đứng yên hoàn toàn, optical flow ~ 0, sẽ không phát hiện được tường
  ngay trước mặt (khác với MiDaS phát hiện được cả khi đứng yên).
  => Đây là đánh đổi hợp lý cho đồ án: người khiếm thị dùng hệ thống này
     CHỦ YẾU khi đang DI CHUYỂN (đi bộ), nên trường hợp "đứng yên trước
     tường" ít quan trọng hơn trường hợp "đang đi và sắp đụng".
- Mặt phẳng đồng màu tuyệt đối (texture = 0) có thể không tính được flow
  tốt ở giữa vùng (nhưng vẫn tính được ở viền/góc, nơi có cạnh tường-sàn).
- Cần camera tương đối ổn định (rung tay nhiều có thể gây nhiễu flow nhẹ),
  đã giảm thiểu bằng cách lấy trung bình theo vùng lớn (không xét pixel lẻ).
"""

import cv2
import numpy as np

from config import (
    FLOW_REGION_BOTTOM_RATIO,
    FLOW_GRID_COLS,
    FLOW_DIVERGENCE_NEAR_THRESHOLD,
    FLOW_DIVERGENCE_MEDIUM_THRESHOLD,
    FLOW_MIN_TEXTURE_VARIANCE,
    FLOW_RESIZE_WIDTH,
)


def _resize_for_flow(frame_gray):
    """
    Resize ảnh xuống nhỏ hơn trước khi tính optical flow — đây là bước tối
    ưu QUAN TRỌNG NHẤT cho tốc độ: optical flow Farneback có độ phức tạp
    tăng theo số pixel, nên giảm kích thước ảnh giúp tăng tốc đáng kể mà
    vẫn giữ đủ thông tin cho mục đích "phát hiện vùng nguy hiểm" (không cần
    độ chính xác pixel-level, chỉ cần xu hướng theo vùng lớn).
    """
    h, w = frame_gray.shape[:2]
    if w <= FLOW_RESIZE_WIDTH:
        return frame_gray, 1.0
    scale = FLOW_RESIZE_WIDTH / w
    new_size = (FLOW_RESIZE_WIDTH, int(h * scale))
    resized = cv2.resize(frame_gray, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def compute_optical_flow(prev_gray_small, curr_gray_small):
    """
    Tính dense optical flow giữa 2 frame grayscale (đã resize nhỏ) bằng
    thuật toán Farneback (có sẵn trong OpenCV, không cần cài thêm gì).

    Trả về: ma trận (H x W x 2) — mỗi pixel có (dx, dy) là độ dịch chuyển.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray_small, curr_gray_small,
        None,
        pyr_scale=0.5,
        levels=2,          # ít levels hơn mặc định (thường 3-5) -> nhanh hơn
        winsize=15,
        iterations=2,       # ít iterations hơn mặc định (thường 3) -> nhanh hơn
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    return flow


def compute_divergence_map(flow):
    """
    Tính divergence (độ "tản ra") của flow field: div = d(dx)/dx + d(dy)/dy.
    Divergence DƯƠNG LỚN ở 1 vùng = các vector flow quanh đó đang tản ra xa
    tâm = vật trong vùng đó đang "nở to" trong khung hình = đang lại gần.

    Trả về: ma trận 2D (H x W) giá trị divergence tại mỗi điểm.
    """
    dx = flow[..., 0]
    dy = flow[..., 1]
    # Gradient theo Sobel để mượt hơn vi phân thô, vẫn rất nhẹ tính toán.
    ddx_dx = cv2.Sobel(dx, cv2.CV_32F, 1, 0, ksize=3)
    ddy_dy = cv2.Sobel(dy, cv2.CV_32F, 0, 1, ksize=3)
    divergence = ddx_dx + ddy_dy
    return divergence


def analyze_flow_regions(divergence_map, texture_map, occupied_mask=None):
    """
    Chia phần DƯỚI khung hình thành FLOW_GRID_COLS cột, tính divergence
    trung bình mỗi cột để xác định mức độ "đang lại gần nhanh" theo hướng.

    Tham số:
        divergence_map: ma trận 2D divergence (cùng kích thước ảnh đã resize).
        texture_map: ma trận 2D độ "chi tiết" của ảnh gốc tại từng vùng
            (dùng để loại bỏ vùng quá trơn/đồng màu, flow không đáng tin).
        occupied_mask: ma trận bool (cùng kích thước), True = vùng YOLO đã
            nhận diện ra vật cụ thể rồi -> loại trừ, tránh báo trùng.

    Trả về: list dict mỗi cột:
        {"column": int, "proximity": "near"/"medium"/"far", "divergence": float}
    """
    h, w = divergence_map.shape
    region_top = int(h * (1 - FLOW_REGION_BOTTOM_RATIO))
    region_div = divergence_map[region_top:h, :]
    region_texture = texture_map[region_top:h, :]

    if occupied_mask is not None:
        region_mask = occupied_mask[region_top:h, :]
    else:
        region_mask = None

    col_width = w // FLOW_GRID_COLS
    results = []

    for col_idx in range(FLOW_GRID_COLS):
        x_start = col_idx * col_width
        x_end = w if col_idx == FLOW_GRID_COLS - 1 else (col_idx + 1) * col_width

        col_div = region_div[:, x_start:x_end]
        col_texture = region_texture[:, x_start:x_end]

        valid = col_texture >= FLOW_MIN_TEXTURE_VARIANCE
        if region_mask is not None:
            valid = valid & (~region_mask[:, x_start:x_end])

        valid_div = col_div[valid]

        if valid_div.size == 0:
            # Không đủ vùng "đáng tin" (quá trơn hoặc bị YOLO che hết) để
            # đánh giá -> coi là "far" (không báo), AN TOÀN hơn báo bừa.
            results.append({"column": col_idx, "proximity": "far", "divergence": 0.0})
            continue

        mean_div = float(valid_div.mean())

        if mean_div >= FLOW_DIVERGENCE_NEAR_THRESHOLD:
            proximity = "near"
        elif mean_div >= FLOW_DIVERGENCE_MEDIUM_THRESHOLD:
            proximity = "medium"
        else:
            proximity = "far"

        results.append({"column": col_idx, "proximity": proximity, "divergence": mean_div})

    return results


def compute_texture_map(gray_small, ksize: int = 9):
    """
    Ước lượng "độ chi tiết/texture" của ảnh bằng phương sai cục bộ (local
    variance) — vùng trơn/đồng màu (như tường sơn phẳng) có variance thấp,
    vùng có cạnh/chi tiết có variance cao. Dùng blur + bình phương hiệu để
    tính nhanh, không cần loop pixel.

    Trả về: ma trận 2D cùng kích thước ảnh, giá trị variance cục bộ.
    """
    gray_f = gray_small.astype(np.float32)
    mean = cv2.blur(gray_f, (ksize, ksize))
    mean_sq = cv2.blur(gray_f * gray_f, (ksize, ksize))
    variance = mean_sq - mean * mean
    return np.clip(variance, 0, None)


def column_to_direction(col_idx: int, total_cols: int) -> str:
    """Map chỉ số cột -> hướng trái/giữa/phải (giống logic trong distance_estimator)."""
    if total_cols <= 1:
        return "center"
    ratio = col_idx / (total_cols - 1)
    if ratio < 1 / 3:
        return "left"
    elif ratio > 2 / 3:
        return "right"
    else:
        return "center"


class FlowObstacleDetector:
    """
    Phát hiện vật cản chung bằng optical flow — chạy ĐỒNG BỘ ngay trên
    main thread (KHÔNG cần thread riêng như MiDaS), vì optical flow trên
    ảnh đã resize nhỏ rất nhanh (thường <10ms trên CPU), không đáng phải
    tách thread phức tạp.

    Cách dùng:
        flow_det = FlowObstacleDetector()
        regions = flow_det.process(frame_bgr, occupied_mask=mask)  # mỗi frame
    """

    def __init__(self):
        self._prev_gray_small = None

    def process(self, frame_bgr, occupied_mask=None):
        """
        Xử lý 1 frame mới, trả về list region (xem analyze_flow_regions).
        Frame đầu tiên luôn trả về list "far" (chưa có frame trước để so
        sánh optical flow).
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_small, scale = _resize_for_flow(gray)

        if self._prev_gray_small is None:
            self._prev_gray_small = gray_small
            return [{"column": i, "proximity": "far", "divergence": 0.0}
                    for i in range(FLOW_GRID_COLS)]

        flow = compute_optical_flow(self._prev_gray_small, gray_small)
        divergence_map = compute_divergence_map(flow)
        texture_map = compute_texture_map(gray_small)

        occupied_mask_small = None
        if occupied_mask is not None:
            occupied_mask_small = cv2.resize(
                occupied_mask.astype(np.uint8),
                (gray_small.shape[1], gray_small.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        regions = analyze_flow_regions(divergence_map, texture_map, occupied_mask_small)

        self._prev_gray_small = gray_small
        return regions


def proximity_to_vietnamese_generic(level: str) -> str:
    """Câu cảnh báo cho vật cản KHÔNG xác định được tên (tường/cây/cột...)."""
    mapping = {
        "near": "có vật cản rất gần, nguy hiểm",
        "medium": "có vật cản phía trước",
        "far": "",
    }
    return mapping.get(level, "")
