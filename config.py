# -*- coding: utf-8 -*-
"""
config.py
---------
File chứa các thông số cấu hình chung cho toàn bộ đồ án.
Việc tách cấu hình ra file riêng giúp dễ chỉnh sửa, dễ trình bày trong báo cáo
(phần "Thiết kế hệ thống / Tham số hệ thống").
"""

# ===================== CẤU HÌNH CAMERA =====================
CAMERA_INDEX = 0          # 0 = webcam mặc định của laptop. Nếu có nhiều camera, thử 1, 2...
FRAME_WIDTH = 640         # Độ rộng khung hình xử lý (giảm để tăng tốc độ xử lý)
FRAME_HEIGHT = 480        # Độ cao khung hình xử lý

# ===================== CẤU HÌNH MODEL AI =====================
# YOLOv8n (nano) là bản nhẹ nhất, phù hợp chạy real-time trên CPU laptop.
# Khi chạy lần đầu, thư viện ultralytics sẽ tự động tải file model này (~6MB).
MODEL_NAME = "yolov8n.pt"

# Ngưỡng tin cậy: chỉ chấp nhận vật thể được phát hiện với độ tin cậy >= giá trị này
CONFIDENCE_THRESHOLD = 0.45

# Bộ tracker dùng cho model.track() — "bytetrack.yaml" nhẹ, nhanh, không cần
# Re-ID model riêng (phù hợp CPU). "botsort.yaml" chính xác hơn khi vật bị che
# khuất một phần nhưng nặng hơn một chút.
TRACKER_CONFIG = "bytetrack.yaml"

# ===================== CẤU HÌNH TỐI ƯU HIỆU NĂNG (FPS) =====================
# Kích thước ảnh đưa vào model YOLO để suy luận (inference).
# Đây là yếu tố ảnh hưởng MẠNH NHẤT đến tốc độ xử lý: ảnh nhỏ hơn -> chạy nhanh
# hơn rất nhiều (giảm theo bậc 2), nhưng có thể bỏ lỡ vật thể nhỏ/ở xa.
# Trên CPU laptop thường: 320 chạy mượt, 416 vừa phải, 640 khá chậm (>1s/frame
# với máy yếu). Nên bắt đầu với 320 rồi tăng dần nếu máy còn dư hiệu năng.
INFERENCE_IMG_SIZE = 320

# Bỏ qua N-1 frame, chỉ chạy AI trên 1/N frame thực tế đọc được từ webcam.
# Ví dụ DETECT_EVERY_N_FRAMES = 2 nghĩa là: cứ 2 frame thì xử lý AI 1 lần,
# frame còn lại dùng lại kết quả của lần phát hiện gần nhất (chỉ để hiển thị).
# Cách này giúp video hiển thị mượt hơn dù model AI chạy chậm hơn FPS camera.
# Lưu ý: AsyncDetector đã tự chạy AI trên thread riêng (không block hiển thị),
# tham số này chỉ kiểm soát tần suất GỬI frame mới cho thread AI, giúp giảm tải
# CPU hơn nữa khi máy yếu (đỡ phải resize/copy frame mỗi lần).
DETECT_EVERY_N_FRAMES = 2

# Dùng FP16 (half precision) khi chạy trên GPU CUDA để tăng tốc inference.
# Không có tác dụng (và tự động bỏ qua) khi chạy trên CPU.
USE_HALF_PRECISION_ON_GPU = True

# ===================== CẤU HÌNH ƯỚC LƯỢNG KHOẢNG CÁCH =====================
# Hệ thống không dùng camera depth, nên ta ước lượng "độ gần" dựa trên
# tỉ lệ diện tích bounding box so với diện tích khung hình.
# Vật cản chiếm tỉ lệ diện tích khung hình càng lớn => được coi là càng gần.
NEAR_AREA_RATIO = 0.18      # >= ngưỡng này => "rất gần" (nguy hiểm, cần cảnh báo gấp)
MEDIUM_AREA_RATIO = 0.07    # >= ngưỡng này (và < NEAR) => "gần"
# Nhỏ hơn MEDIUM_AREA_RATIO => "xa" (chỉ thông báo nhẹ hoặc bỏ qua)

# ===================== CẤU HÌNH PHÁT HIỆN "ĐANG LẠI GẦN NHANH" =====================
# Nhờ tracking (theo dõi vật thể theo ID xuyên suốt nhiều frame), hệ thống có
# thể tính được tốc độ thay đổi diện tích bounding box theo thời gian, từ đó
# biết vật cản đang TIẾN GẦN hay RA XA, và tiến gần NHANH đến mức nào.
# Đây là tính năng quan trọng cho người khiếm thị: một chiếc xe đang chạy tới
# nguy hiểm hơn nhiều một chiếc xe đang đậu yên, dù ở cùng một khoảng cách.
#
# APPROACH_RATIO_PER_SEC: tốc độ tăng tỉ lệ diện tích (theo giây) để coi là
# "đang lại gần nhanh". Ví dụ 0.05 nghĩa là diện tích vật tăng thêm 5% diện
# tích khung hình mỗi giây.
APPROACH_RATIO_PER_SEC = 0.05
# Số frame tối thiểu đã theo dõi được một vật (cùng track ID) trước khi tin
# tưởng vào ước lượng tốc độ của nó (tránh báo sai do nhiễu ở 1-2 frame đầu).
MIN_TRACK_HISTORY_FOR_SPEED = 3

# ===================== CẤU HÌNH VÙNG HƯỚNG (TRÁI / GIỮA / PHẢI) =====================
# Chia khung hình theo chiều ngang thành 3 vùng để xác định hướng vật cản
# so với người dùng, giúp đưa ra cảnh báo định hướng (trái/giữa/phải).
LEFT_REGION_RATIO = 1 / 3
RIGHT_REGION_RATIO = 2 / 3

# ===================== CẤU HÌNH CẢNH BÁO BẰNG GIỌNG NÓI =====================
# Khoảng thời gian tối thiểu (giây) giữa 2 lần đọc cảnh báo cho CÙNG một track ID.
ALERT_COOLDOWN_SECONDS = 3.0   # vật ở mức "medium" (gần vừa)
NEAR_COOLDOWN_SECONDS  = 1.5   # vật ở mức "near" (rất gần/nguy hiểm) — cần cảnh báo nhanh hơn
APPROACH_COOLDOWN_SECONDS = 1.0  # vật đang lại gần nhanh — cảnh báo gấp nhất

# Tốc độ đọc (words per minute) của giọng nói tổng hợp (TTS)
TTS_RATE = 170
TTS_VOLUME = 1.0

# Tốc độ cho SAPI (Windows OneCore voices): thang -10 đến 10, 0 = bình thường, 1 = hơi nhanh
TTS_SAPI_RATE = 1

# ID của giọng đọc muốn dùng (offline, lấy từ pyttsx3).
# Mặc định để None -> hệ thống sẽ TỰ ĐỘNG dò giọng tiếng Việt có sẵn trên máy.
# Nếu bạn đã chạy "python list_voices.py" và tìm thấy giọng mong muốn, copy
# giá trị "id" của giọng đó vào đây để ép hệ thống luôn dùng đúng giọng ấy.
# Ví dụ trên Windows (nếu đã cài Vietnamese voice pack), giá trị có thể giống:
#   PREFERRED_VOICE_ID = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_VI-VN_AN_11.0"
PREFERRED_VOICE_ID = None

# ===================== CẤU HÌNH PHÁT HIỆN VẬT CẢN CHUNG (OPTICAL FLOW) =====================
# YOLO chỉ nhận diện được vật thể có trong 80 nhãn COCO (person, car, chair...).
# Tường, cây, cột, bờ rào... KHÔNG có trong danh sách này nên YOLO sẽ "im lặng"
# dù người dùng đi thẳng vào đó.
#
# Module flow_obstacle_detector.py dùng OPTICAL FLOW (kỹ thuật xử lý ảnh cổ
# điển, KHÔNG dùng model AI/deep learning) để phát hiện vật cản chung, dựa
# trên nguyên lý: khi người dùng đang DI CHUYỂN TỚI một vật cản, vật đó sẽ
# "nở to" trong khung hình (hiệu ứng looming) -> tính được mà không cần biết
# tên vật, và KHÔNG cần model AI nặng -> NHANH HƠN RẤT NHIỀU so với MiDaS,
# phù hợp máy chỉ có CPU (không GPU rời).
#
# LƯU Ý: cách này CHỈ phát hiện được khi người dùng ĐANG DI CHUYỂN TỚI vật
# cản (đứng yên hoàn toàn sẽ không phát hiện được) — đánh đổi hợp lý vì
# người khiếm thị dùng hệ thống chủ yếu lúc đang đi bộ.

# Bật/tắt tính năng phát hiện vật cản chung bằng optical flow.
ENABLE_FLOW_OBSTACLE_DETECTION = True

# Độ rộng (pixel) resize ảnh xuống trước khi tính optical flow. CÀNG NHỎ
# CÀNG NHANH nhưng càng kém chi tiết. 160-240 là hợp lý cho CPU yếu.
FLOW_RESIZE_WIDTH = 200

# Chỉ xét phần DƯỚI khung hình theo tỉ lệ này (vật cản tầm người đi thường
# nằm ở nửa dưới khung hình nhiều hơn nửa trên là trời/trần).
FLOW_REGION_BOTTOM_RATIO = 0.6

# Số cột chia theo chiều ngang để xác định hướng (trái/giữa/phải).
FLOW_GRID_COLS = 3

# Ngưỡng divergence (độ "nở to" của flow field) để coi là "near"/"medium".
# CẦN CHỈNH THỬ trên máy/camera thực tế: đi bộ thẳng tới tường, in giá trị
# divergence ra console (xem hướng dẫn debug ở README) để tìm số phù hợp,
# vì giá trị phụ thuộc tốc độ đi bộ, FPS camera, độ phân giải xử lý.
FLOW_DIVERGENCE_NEAR_THRESHOLD = 0.8
FLOW_DIVERGENCE_MEDIUM_THRESHOLD = 0.35

# Vùng ảnh có phương sai cục bộ (texture) THẤP HƠN ngưỡng này bị coi là
# "quá trơn/đồng màu, optical flow không đáng tin" -> bỏ qua, tránh báo sai.
FLOW_MIN_TEXTURE_VARIANCE = 15.0

# Khoảng thời gian tối thiểu (giây) giữa 2 lần cảnh báo "vật cản chung" cho
# CÙNG một hướng (trái/giữa/phải).
FLOW_ALERT_COOLDOWN_SECONDS = 2.5
FLOW_NEAR_ALERT_COOLDOWN_SECONDS = 1.2

# ===================== CẤU HÌNH CẢNH BÁO THÔNG MINH =====================
# Chỉ cảnh báo các loại vật cản thực sự liên quan đến an toàn di chuyển.
# Bỏ qua các nhãn COCO không gây nguy hiểm: remote, toothbrush, spoon, v.v.
RELEVANT_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "fire hydrant", "stop sign",
    "bench", "chair", "couch", "dining table", "potted plant",
    "dog", "cat",
    "backpack", "handbag", "suitcase",
    "stairs", "bottle",
}

# Mức độ nguy hiểm của từng loại vật cản (càng cao càng ưu tiên cảnh báo trước).
# Khi có nhiều vật cùng lúc, hệ thống cảnh báo vật nguy hiểm nhất trước.
OBSTACLE_PRIORITY = {
    "car": 10, "truck": 10, "bus": 10,
    "motorcycle": 9,
    "person": 8,
    "bicycle": 7,
    "dog": 6, "stairs": 6,
    "cat": 5, "traffic light": 5,
    "fire hydrant": 4, "stop sign": 4,
    "bench": 3, "chair": 3, "couch": 3, "dining table": 3,
    "potted plant": 2, "backpack": 2, "handbag": 2, "suitcase": 2,
    "bottle": 1,
}
DEFAULT_PRIORITY = 1  # dùng cho nhãn không có trong OBSTACLE_PRIORITY

# Mỗi chu kỳ detection chỉ cảnh báo tối đa N vật nguy hiểm nhất.
# Tránh bị ngập cảnh báo khi có nhiều vật cùng lúc (ví dụ: 5 người trong khung hình).
MAX_ALERTS_PER_CYCLE = 2

# ===================== DANH SÁCH NHÃN ƯU TIÊN (TÙY CHỌN) =====================
# YOLOv8n mặc định được train trên bộ dữ liệu COCO (80 loại vật thể).
# Ta dịch một số nhãn phổ biến sang tiếng Việt để đọc cảnh báo tự nhiên hơn.
LABEL_VI = {
    "person": "người",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "bus": "xe buýt",
    "truck": "xe tải",
    "traffic light": "đèn giao thông",
    "fire hydrant": "trụ cứu hỏa",
    "stop sign": "biển báo dừng",
    "bench": "ghế băng",
    "chair": "ghế",
    "couch": "ghế sofa",
    "potted plant": "chậu cây",
    "dining table": "bàn",
    "tv": "màn hình tivi",
    "laptop": "laptop",
    "door": "cửa",
    "backpack": "cặp balo",
    "handbag": "túi xách",
    "suitcase": "vali",
    "dog": "con chó",
    "cat": "con mèo",
    "bottle": "chai nước",
    "stairs": "cầu thang",
}
