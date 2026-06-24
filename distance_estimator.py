# -*- coding: utf-8 -*-
"""
distance_estimator.py
----------------------
Module chịu trách nhiệm "ước lượng khoảng cách", "xác định hướng", và (mới)
"ước lượng tốc độ lại gần/ra xa" của vật cản, dựa trên kích thước, vị trí,
và LỊCH SỬ theo thời gian của bounding box mà model YOLO (+ tracker) trả về.

Nguyên lý:
- Camera thường (không phải camera depth) không đo được khoảng cách thực (mét).
- Tuy nhiên, theo nguyên lý phối cảnh (perspective), vật cản ở GẦN ống kính
  sẽ chiếm DIỆN TÍCH LỚN hơn trong khung hình so với vật cản ở XA.
- Do đó, ta dùng tỉ lệ (diện tích bounding box / diện tích khung hình) làm
  một "khoảng cách tương đối" (relative proximity), đủ dùng để cảnh báo
  mức độ nguy hiểm (rất gần / gần / xa) cho người dùng.
- Nhờ object tracking (mỗi vật có 1 track ID xuyên suốt nhiều frame), ta còn
  theo dõi được tỉ lệ diện tích này THAY ĐỔI NHƯ THẾ NÀO theo thời gian, từ đó
  suy ra vật đang lại gần hay ra xa, và lại gần nhanh đến mức nào. Đây là
  thông tin rất quan trọng cho người khiếm thị: một vật đang lại gần nhanh
  (ví dụ xe đang chạy tới) nguy hiểm hơn nhiều một vật đứng yên ở cùng khoảng
  cách.

Đây là một phương pháp ước lượng đơn giản, phù hợp với đồ án môn học cơ bản.
Trong phần "Hướng phát triển" của báo cáo, có thể đề xuất nâng cấp bằng
camera stereo hoặc cảm biến độ sâu (depth sensor) để đo khoảng cách chính xác hơn.
"""

from config import (
    NEAR_AREA_RATIO,
    MEDIUM_AREA_RATIO,
    LEFT_REGION_RATIO,
    RIGHT_REGION_RATIO,
    APPROACH_RATIO_PER_SEC,
    MIN_TRACK_HISTORY_FOR_SPEED,
)


def estimate_proximity(box_area: float, frame_area: float) -> str:
    """
    Ước lượng mức độ gần của vật cản dựa trên tỉ lệ diện tích.

    Tham số:
        box_area (float): diện tích bounding box (pixel^2)
        frame_area (float): diện tích toàn khung hình (pixel^2)

    Trả về:
        str: một trong 3 mức "near" (rất gần), "medium" (gần), "far" (xa)
    """
    ratio = box_area / frame_area

    if ratio >= NEAR_AREA_RATIO:
        return "near"
    elif ratio >= MEDIUM_AREA_RATIO:
        return "medium"
    else:
        return "far"


def estimate_direction(box_center_x: float, frame_width: int) -> str:
    """
    Xác định hướng của vật cản so với người dùng (trái / giữa / phải)
    dựa trên vị trí tâm bounding box theo chiều ngang.

    Tham số:
        box_center_x (float): tọa độ x của tâm bounding box (pixel)
        frame_width (int): độ rộng khung hình (pixel)

    Trả về:
        str: một trong 3 giá trị "left", "center", "right"
    """
    relative_x = box_center_x / frame_width

    if relative_x < LEFT_REGION_RATIO:
        return "left"
    elif relative_x > RIGHT_REGION_RATIO:
        return "right"
    else:
        return "center"


def estimate_motion(track_history, frame_area: float):
    """
    Ước lượng vật cản đang "lại gần", "ra xa", hay "đứng yên" (tương đối)
    dựa trên lịch sử tỉ lệ diện tích bounding box theo thời gian của track đó.

    Tham số:
        track_history: list các tuple (timestamp, box_area) đã ghi nhận cho
            track ID này, sắp xếp theo thời gian tăng dần. Cần ít nhất
            MIN_TRACK_HISTORY_FOR_SPEED điểm dữ liệu để ước lượng đáng tin cậy.
        frame_area (float): diện tích khung hình (pixel^2), dùng để chuẩn hóa
            tốc độ thay đổi diện tích về cùng đơn vị "tỉ lệ/giây" bất kể
            độ phân giải camera.

    Trả về:
        tuple (motion: str, speed_ratio_per_sec: float)
            motion: "approaching" (lại gần nhanh), "receding" (ra xa),
                    hoặc "stable" (không đổi đáng kể / chưa đủ dữ liệu)
            speed_ratio_per_sec: tốc độ thay đổi tỉ lệ diện tích mỗi giây
                (dương = đang to ra/lại gần, âm = đang nhỏ đi/ra xa)
    """
    if len(track_history) < MIN_TRACK_HISTORY_FOR_SPEED:
        return "stable", 0.0

    t_start, area_start = track_history[0]
    t_end, area_end = track_history[-1]
    dt = t_end - t_start

    if dt <= 0:
        return "stable", 0.0

    ratio_start = area_start / frame_area
    ratio_end = area_end / frame_area
    speed = (ratio_end - ratio_start) / dt

    if speed >= APPROACH_RATIO_PER_SEC:
        return "approaching", speed
    elif speed <= -APPROACH_RATIO_PER_SEC:
        return "receding", speed
    else:
        return "stable", speed


def proximity_to_vietnamese(level: str) -> str:
    """Chuyển mức độ gần (near/medium/far) sang cụm từ tiếng Việt để đọc cảnh báo."""
    mapping = {
        "near": "rất gần, nguy hiểm",
        "medium": "phía trước",
        "far": "ở xa",
    }
    return mapping.get(level, "")


def direction_to_vietnamese(direction: str) -> str:
    """Chuyển hướng (left/center/right) sang cụm từ tiếng Việt để đọc cảnh báo."""
    mapping = {
        "left": "bên trái",
        "center": "phía trước",
        "right": "bên phải",
    }
    return mapping.get(direction, "")


def motion_to_vietnamese(motion: str) -> str:
    """Chuyển trạng thái chuyển động (approaching/receding/stable) sang tiếng Việt."""
    mapping = {
        "approaching": "đang lại gần nhanh",
        "receding": "đang đi xa",
        "stable": "",
    }
    return mapping.get(motion, "")
