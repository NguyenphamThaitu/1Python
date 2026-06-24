# -*- coding: utf-8 -*-
"""
list_voices.py
--------------
Chạy file này TRƯỚC để xem máy của bạn (Windows/macOS/Linux) đang có
những giọng đọc (voice) nào khả dụng cho pyttsx3, và giọng nào hỗ trợ
tiếng Việt.

Cách dùng:
    python list_voices.py

Sau khi chạy, hãy gửi lại (hoặc đọc) phần kết quả in ra, đặc biệt chú ý
các dòng có chữ "vi", "Vietnam", "VN" trong tên/id -> đó là giọng tiếng Việt.
"""

import pyttsx3

engine = pyttsx3.init()
voices = engine.getProperty("voices")

print(f"Tổng số giọng tìm thấy: {len(voices)}\n")

vietnamese_voices = []

for i, v in enumerate(voices):
    langs = getattr(v, "languages", [])
    print(f"[{i}] id={v.id}")
    print(f"     name={v.name}")
    print(f"     languages={langs}")
    print(f"     gender={getattr(v, 'gender', None)}")
    print("-" * 60)

    name_id_str = f"{v.id} {v.name}".lower()
    if "vi" in name_id_str or "vietnam" in name_id_str:
        vietnamese_voices.append((i, v.id, v.name))

print("\n=== KẾT QUẢ DÒ GIỌNG TIẾNG VIỆT ===")
if vietnamese_voices:
    print("Tìm thấy giọng có khả năng là tiếng Việt:")
    for idx, vid, vname in vietnamese_voices:
        print(f"  -> index={idx}, id={vid}, name={vname}")
    print(
        "\nHãy copy giá trị 'id' phù hợp nhất ở trên, gửi lại cho mình để "
        "mình cập nhật vào voice_alert.py."
    )
else:
    print(
        "KHÔNG tìm thấy giọng tiếng Việt nào trên máy bạn.\n"
        "=> Trên Windows: vào Settings > Time & Language > Language & Region "
        "-> thêm 'Vietnamese (Vietnam)' -> trong phần Speech, bấm vào "
        "Vietnamese -> Download (cần tải voice pack), sau đó chạy lại "
        "script này.\n"
        "=> Trên Linux (espeak): chạy 'espeak --voices' để xem espeak có "
        "hỗ trợ 'vi' không. Thường espeak có giọng 'vi' nhưng phát âm khá "
        "robot, không thật sự 'chuẩn'.\n"
        "=> Trên macOS: vào System Settings > Accessibility > Spoken Content "
        "-> System Voice -> tìm giọng Vietnamese, tải về nếu chưa có."
    )
