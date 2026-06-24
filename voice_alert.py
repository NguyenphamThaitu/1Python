# -*- coding: utf-8 -*-
"""
voice_alert.py
--------------
Phát cảnh báo giọng nói cho người dùng khiếm thị.

Kiến trúc:
- Một dedicated speech thread duy nhất nhận yêu cầu nói từ queue.
- Ưu tiên dùng Windows OneCore voice qua SAPI (win32com) nếu máy có sẵn giọng
  tiếng Việt OneCore (chất lượng tốt hơn giọng SAPI5 cũ).
- TỰ ĐỘNG FALLBACK an toàn về pyttsx3 (không cần pywin32) nếu:
    + máy không có giọng OneCore tiếng Việt, HOẶC
    + thư viện pywin32 (win32com/pythoncom) chưa được cài, HOẶC
    + có lỗi bất kỳ khi khởi tạo SAPI.
  Nhờ vậy chương trình LUÔN chạy được, dù máy chưa cài đầy đủ pywin32.
- Cảnh báo khẩn (urgent): purge câu đang nói, nói ngay câu mới.
- Cảnh báo thường: xếp hàng và nói tuần tự.
- Cooldown riêng theo TRACK ID (không còn theo nhãn+hướng), tránh nhầm lẫn
  khi có nhiều vật cùng loại trong khung hình.
"""

import time
import threading
import queue as _queue
import sys

import pyttsx3

from config import (
    TTS_RATE, TTS_VOLUME, TTS_SAPI_RATE,
    ALERT_COOLDOWN_SECONDS, NEAR_COOLDOWN_SECONDS, APPROACH_COOLDOWN_SECONDS,
    PREFERRED_VOICE_ID,
)

# SAPI SpVoice.Speak() flags
_SAPI_SYNC = 0     # synchronous (blocking)
_SAPI_ASYNC = 1    # asynchronous
_SAPI_PURGE = 2    # purge queue trước khi nói
_SAPI_URGENT = _SAPI_ASYNC | _SAPI_PURGE  # ngắt câu hiện tại + nói ngay

_IS_WINDOWS = sys.platform.startswith("win")


def _find_onecore_vietnamese_voice():
    """
    Tìm giọng tiếng Việt trong Windows OneCore Voices registry.
    Trả về None ngay (không lỗi) nếu không phải Windows hoặc không có winreg.
    """
    if not _IS_WINDOWS:
        return None
    try:
        import winreg
    except ImportError:
        return None

    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens"
        )
        i = 0
        while True:
            try:
                subkey_name = winreg.EnumKey(key, i)
                subkey = winreg.OpenKey(key, subkey_name)
                try:
                    name, _ = winreg.QueryValueEx(subkey, None)
                    if ("vivn" in subkey_name.lower()
                            or "vi_vn" in subkey_name.lower()
                            or "viet" in name.lower()):
                        return (
                            r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft"
                            r"\Speech_OneCore\Voices\Tokens" + "\\" + subkey_name
                        )
                except OSError:
                    pass
                i += 1
            except OSError:
                break
    except OSError:
        pass
    return None


def _find_vietnamese_voice_id(engine):
    """Dò giọng tiếng Việt trong danh sách SAPI5/pyttsx3 (đa nền tảng)."""
    voices = engine.getProperty("voices")
    for v in voices:
        name_id_str = f"{v.id} {v.name}".lower()
        if "vietnam" in name_id_str or "vi-vn" in name_id_str or "_vi_" in name_id_str:
            return v.id
    for v in voices:
        for lang in getattr(v, "languages", []):
            lang_str = lang.decode("utf-8", errors="ignore") if isinstance(lang, bytes) else str(lang)
            if lang_str.lower().startswith("vi"):
                return v.id
    return None


class VoiceAlertManager:
    """
    Quản lý cảnh báo giọng nói với:
    - Dedicated speech thread: không block luồng xử lý video.
    - Tự dò + fallback an toàn giữa OneCore SAPI và pyttsx3.
    - Urgent alerts (near / approaching nhanh): ngắt câu đang nói, cảnh báo ngay.
    - Cooldown theo từng track ID: near=1.5s, approaching=1s, medium=3s.
    """

    def __init__(self):
        self._onecore_voice_id = None
        self._engine = None
        self._speech_queue = _queue.Queue()
        self._last_alert_time = {}

        if PREFERRED_VOICE_ID:
            self._init_pyttsx3_with_voice(PREFERRED_VOICE_ID)
        else:
            self._try_onecore_voice()

        self._speech_thread = threading.Thread(target=self._speech_loop, daemon=True)
        self._speech_thread.start()

    # ------------------------------------------------------------------
    # Khởi tạo / dò giọng đọc
    # ------------------------------------------------------------------

    def _init_pyttsx3_with_voice(self, voice_id):
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", TTS_RATE)
            self._engine.setProperty("volume", TTS_VOLUME)
            self._engine.setProperty("voice", voice_id)
            print(f"[INFO] Dùng giọng chỉ định (pyttsx3): {voice_id}")
        except Exception as e:
            print(f"[CẢNH BÁO] Không thể dùng giọng chỉ định ({e}), dò giọng tự động...")
            self._engine = None
            self._try_onecore_voice()

    def _try_onecore_voice(self):
        """
        Thử dùng giọng OneCore (chất lượng cao) qua SAPI/win32com.
        Nếu BẤT KỲ bước nào lỗi (thiếu pywin32, không có giọng, không phải
        Windows...) -> tự động fallback về pyttsx3, KHÔNG làm crash chương trình.
        """
        onecore_id = _find_onecore_vietnamese_voice()
        if onecore_id:
            try:
                import win32com.client  # đòi hỏi pywin32
                sp = win32com.client.Dispatch("SAPI.SpVoice")
                token = win32com.client.Dispatch("SAPI.SpObjectToken")
                token.SetId(onecore_id, "")
                sp.Voice = token
                self._onecore_voice_id = onecore_id
                print(f"[INFO] Dùng giọng tiếng Việt OneCore (chất lượng cao): {onecore_id}")
                return
            except ImportError:
                print(
                    "[CẢNH BÁO] Tìm thấy giọng OneCore tiếng Việt nhưng chưa cài "
                    "pywin32 nên không dùng được qua SAPI trực tiếp.\n"
                    "          Để dùng giọng chất lượng cao này, cài: pip install pywin32\n"
                    "          Hiện tại hệ thống sẽ dùng giọng dự phòng (pyttsx3)."
                )
            except Exception as e:
                print(f"[CẢNH BÁO] Không thể dùng OneCore voice ({e}). Dùng giọng dự phòng.")

        # --- Fallback an toàn: pyttsx3 (không cần pywin32) ---
        self._init_fallback_pyttsx3()

    def _init_fallback_pyttsx3(self):
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", TTS_RATE)
            self._engine.setProperty("volume", TTS_VOLUME)
            vi_id = _find_vietnamese_voice_id(self._engine)
            if vi_id:
                self._engine.setProperty("voice", vi_id)
                print(f"[INFO] Dùng giọng tiếng Việt (pyttsx3): {vi_id}")
            else:
                print(
                    "[CẢNH BÁO] Không tìm thấy giọng tiếng Việt nào trên máy.\n"
                    "          Hệ thống vẫn chạy nhưng sẽ đọc bằng giọng mặc định "
                    "(có thể là tiếng Anh, phát âm tiếng Việt không chuẩn).\n"
                    "          Chạy 'python list_voices.py' và xem mục 7 trong "
                    "README.md để cài giọng tiếng Việt."
                )
        except Exception as e:
            print(f"[LỖI] Không thể khởi tạo pyttsx3: {e}")
            print("[LỖI] Hệ thống sẽ chạy KHÔNG có cảnh báo giọng nói (chỉ hiển thị video).")
            self._engine = None

    # ------------------------------------------------------------------
    # Vòng lặp nói (chạy trên thread riêng)
    # ------------------------------------------------------------------

    def _speech_loop(self):
        if self._onecore_voice_id:
            self._speech_loop_onecore()
        elif self._engine is not None:
            self._speech_loop_pyttsx3()
        else:
            # Không có engine nào khả dụng -> tiêu thụ queue để không bị đầy,
            # nhưng không nói gì cả (đã cảnh báo lý do ở console lúc khởi tạo).
            while True:
                self._speech_queue.get()

    def _speech_loop_onecore(self):
        try:
            import pythoncom
            import win32com.client
        except ImportError:
            # Không thể xảy ra vì đã check ở _try_onecore_voice, nhưng vẫn
            # phòng hộ để không bao giờ crash thread nền.
            self._speech_loop_pyttsx3_fallback_emergency()
            return

        pythoncom.CoInitialize()
        try:
            sp = win32com.client.Dispatch("SAPI.SpVoice")
            token = win32com.client.Dispatch("SAPI.SpObjectToken")
            token.SetId(self._onecore_voice_id, "")
            sp.Voice = token
            sp.Rate = TTS_SAPI_RATE
            sp.Volume = int(TTS_VOLUME * 100)

            while True:
                text, urgent = self._speech_queue.get()
                try:
                    if urgent:
                        sp.Speak(text, _SAPI_URGENT)
                        sp.WaitUntilDone(30000)
                    else:
                        sp.Speak(text, _SAPI_SYNC)
                except Exception as e:
                    print(f"[CẢNH BÁO] Lỗi khi đọc câu cảnh báo (SAPI): {e}")
        finally:
            pythoncom.CoUninitialize()

    def _speech_loop_pyttsx3_fallback_emergency(self):
        """Trường hợp hiếm: OneCore từng init OK nhưng thread sau đó thiếu pywin32."""
        self._init_fallback_pyttsx3()
        if self._engine is not None:
            self._speech_loop_pyttsx3()
        else:
            while True:
                self._speech_queue.get()

    def _speech_loop_pyttsx3(self):
        while True:
            text, _ = self._speech_queue.get()
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception as e:
                print(f"[CẢNH BÁO] Lỗi khi đọc câu cảnh báo (pyttsx3): {e}")

    # ------------------------------------------------------------------
    # API công khai
    # ------------------------------------------------------------------

    def _enqueue(self, text: str, urgent: bool):
        if urgent:
            # Xóa các cảnh báo cũ đang chờ — chỉ giữ cảnh báo mới nhất
            while not self._speech_queue.empty():
                try:
                    self._speech_queue.get_nowait()
                except _queue.Empty:
                    break
        self._speech_queue.put((text, urgent))

    def maybe_alert(self, alert_key, message: str, urgent: bool = False, cooldown: float = None):
        """
        Phát cảnh báo nếu đã qua thời gian cooldown.

        Tham số:
            alert_key: khóa định danh duy nhất cho vật cản đang cảnh báo.
                Khuyến nghị dùng track ID (ổn định xuyên suốt các frame nhờ
                tracker) thay vì nhãn+hướng, để tránh nhầm lẫn khi có nhiều
                vật cùng loại trong khung hình.
            message: câu cảnh báo sẽ đọc.
            urgent: True = ngắt câu đang nói và nói ngay (dùng cho vật rất
                gần hoặc đang lại gần nhanh).
            cooldown: thời gian chờ tối thiểu (giây) giữa 2 lần cảnh báo cho
                cùng alert_key. Nếu None, tự chọn theo `urgent`
                (NEAR_COOLDOWN_SECONDS nếu urgent, ALERT_COOLDOWN_SECONDS nếu không).
        """
        now = time.time()
        last_time = self._last_alert_time.get(alert_key, 0)
        if cooldown is None:
            cooldown = NEAR_COOLDOWN_SECONDS if urgent else ALERT_COOLDOWN_SECONDS

        if now - last_time >= cooldown:
            self._last_alert_time[alert_key] = now
            self._enqueue(message, urgent)
            return True
        return False

    def cleanup_stale_keys(self, active_keys, max_age_seconds: float = 30.0):
        """
        Dọn dẹp các alert_key (track ID) không còn xuất hiện trong khung hình
        nữa, tránh dict _last_alert_time phình to vô hạn khi chạy lâu dài.

        Tham số:
            active_keys: tập hợp các alert_key đang hoạt động ở chu kỳ hiện tại.
            max_age_seconds: key không hoạt động quá lâu (giây) sẽ bị xóa,
                dù không có trong active_keys (phòng trường hợp track biến mất
                đột ngột mà không qua "stable/receding").
        """
        now = time.time()
        stale = [
            k for k, t in self._last_alert_time.items()
            if k not in active_keys and (now - t) > max_age_seconds
        ]
        for k in stale:
            del self._last_alert_time[k]
