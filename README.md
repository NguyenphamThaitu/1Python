# Đồ án: Hệ thống phát hiện vật cản hỗ trợ người khiếm thị

Hệ thống dùng webcam của laptop + AI (YOLOv8 + Object Tracking) để phát hiện
vật cản theo thời gian thực, **theo dõi từng vật cản xuyên suốt nhiều khung
hình**, ước lượng độ gần / hướng / **tốc độ lại gần**, rồi cảnh báo cho người
dùng bằng giọng nói tiếng Việt — ưu tiên đọc vật cản nguy hiểm nhất trước.

## 1. Cấu trúc đồ án

```
obstacle_detector/
├── main.py                 # Chương trình chính, chạy file này
├── config.py                # Toàn bộ thông số cấu hình (camera, model, ngưỡng...)
├── distance_estimator.py    # Module ước lượng khoảng cách, hướng & tốc độ lại gần
├── voice_alert.py           # Module phát cảnh báo bằng giọng nói (TTS, có fallback)
├── list_voices.py           # Công cụ dò giọng đọc tiếng Việt có sẵn trên máy
├── requirements.txt         # Danh sách thư viện cần cài
└── README.md                # File hướng dẫn này
```

## 2. Nguyên lý hoạt động

1. Webcam liên tục chụp từng khung hình (frame).
2. Mỗi khung hình được đưa qua model **YOLOv8n** kết hợp **bộ theo dõi
   ByteTrack** (`model.track()`), giúp mỗi vật thể có một **track ID ổn
   định** xuyên suốt nhiều frame — không còn bị "tính lại từ đầu" mỗi lần,
   nhờ đó cảnh báo không bị "nhấp nháy" và hệ thống biết được vật cản nào
   đang lại gần/ra xa.
3. Hệ thống **lọc bỏ các vật thể không liên quan đến an toàn di chuyển**
   (vd: remote, toothbrush...) theo danh sách `RELEVANT_CLASSES` trong
   `config.py`, chỉ giữ lại các vật cản thực sự cần quan tâm.
4. Với mỗi vật cản còn lại, hệ thống:
   - Ước lượng **độ gần** dựa trên tỉ lệ diện tích bounding box / diện tích
     khung hình (vật chiếm diện tích lớn => gần ống kính hơn).
   - Ước lượng **hướng** (trái / giữa / phải) dựa trên vị trí tâm bounding box.
   - Ước lượng **tốc độ lại gần/ra xa** dựa trên tốc độ thay đổi diện tích
     bounding box theo thời gian (nhờ track ID ổn định) — phát hiện sớm vật
     cản đang tiến tới nhanh (ví dụ xe đang chạy tới) dù nó chưa thật sự "gần".
5. Khi có **nhiều vật cản nguy hiểm cùng lúc**, hệ thống chỉ đọc cảnh báo cho
   tối đa `MAX_ALERTS_PER_CYCLE` vật **nguy hiểm nhất**, theo thứ tự ưu tiên:
   *đang lại gần nhanh* > *rất gần* > *gần*, và trong cùng mức thì xe/người
   được ưu tiên trước ghế/chậu cây (theo `OBSTACLE_PRIORITY`).
6. Hệ thống đọc cảnh báo bằng giọng nói, ví dụ:
   - *"người phía trước, rất gần, nguy hiểm"*
   - *"Chú ý, ô tô bên phải đang lại gần nhanh"* (cảnh báo sớm, ưu tiên cao nhất)
7. Đồng thời hiển thị khung hình có vẽ khung nhận diện (màu đỏ/vàng/xanh
   tương ứng mức độ nguy hiểm, viền dày hơn cho vật đang được cảnh báo) để
   phục vụ demo/báo cáo.

## 3. Cài đặt

Yêu cầu: Python 3.9 trở lên, máy có webcam.

```bash
# 1. Tạo môi trường ảo (khuyến nghị)
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Cài thư viện
pip install -r requirements.txt
```

Lưu ý:
- Lần đầu chạy, thư viện `ultralytics` sẽ tự động tải file model
  `yolov8n.pt` (~6MB) từ Internet, cần có kết nối mạng.
- `requirements.txt` đã bao gồm `lapx` — thư viện cần thiết cho tracking
  (ByteTrack). Nếu không cài, `model.track()` sẽ báo lỗi thiếu `lap`/`lapx`.
- `pywin32` là **tùy chọn** (chỉ trên Windows) — nếu không cài, hệ thống vẫn
  chạy tốt, chỉ là dùng giọng TTS dự phòng (pyttsx3) thay vì giọng OneCore
  chất lượng cao hơn. Xem mục 7.
- Trên Linux, nếu `pyttsx3` báo lỗi không có driver giọng nói, cài thêm:
  `sudo apt-get install espeak`

## 4. Chạy đồ án

```bash
python main.py
```

- Cửa sổ video sẽ hiện lên, có khung nhận diện vật thể kèm track ID
  (ví dụ `person#3`), mức độ gần/hướng, và trạng thái di chuyển (nếu có).
- Hệ thống tự động đọc cảnh báo khi có vật cản gần hoặc đang lại gần nhanh.
- Nhấn phím **q** để thoát.

## 5. Tùy chỉnh

Tất cả thông số quan trọng đều nằm trong `config.py`, ví dụ:

| Thông số | Ý nghĩa |
|---|---|
| `CAMERA_INDEX` | Chọn camera (0 nếu chỉ có 1 webcam) |
| `CONFIDENCE_THRESHOLD` | Độ tin cậy tối thiểu để chấp nhận 1 phát hiện |
| `TRACKER_CONFIG` | Bộ theo dõi: `bytetrack.yaml` (nhanh, nhẹ) hoặc `botsort.yaml` (chính xác hơn, nặng hơn) |
| `NEAR_AREA_RATIO`, `MEDIUM_AREA_RATIO` | Ngưỡng tỉ lệ diện tích để xác định mức độ gần |
| `APPROACH_RATIO_PER_SEC` | Tốc độ tăng diện tích (mỗi giây) để coi là "đang lại gần nhanh" |
| `MIN_TRACK_HISTORY_FOR_SPEED` | Số frame tối thiểu cần theo dõi trước khi tin vào ước lượng tốc độ |
| `RELEVANT_CLASSES` | Danh sách vật cản được xem là liên quan đến an toàn (vật khác bị bỏ qua) |
| `OBSTACLE_PRIORITY` | Mức độ ưu tiên cảnh báo của từng loại vật cản |
| `MAX_ALERTS_PER_CYCLE` | Số vật cản tối đa được đọc cảnh báo mỗi chu kỳ |
| `ALERT_COOLDOWN_SECONDS`, `NEAR_COOLDOWN_SECONDS`, `APPROACH_COOLDOWN_SECONDS` | Thời gian chờ giữa 2 lần cảnh báo cùng 1 vật, theo từng mức độ nguy hiểm |
| `LABEL_VI` | Từ điển dịch tên vật thể sang tiếng Việt |
| `INFERENCE_IMG_SIZE` | Kích thước ảnh đưa vào model AI (càng nhỏ càng nhanh) |
| `DETECT_EVERY_N_FRAMES` | Số frame bỏ qua giữa 2 lần chạy AI (tăng để chạy mượt hơn) |
| `USE_HALF_PRECISION_ON_GPU` | Dùng FP16 trên GPU CUDA để tăng tốc inference (tự bỏ qua trên CPU) |

## 6. Xử lý khi FPS thấp / chương trình bị giật, chậm

Nếu chạy `main.py` mà thấy hình ảnh giật, FPS hiển thị thấp (dưới 5-10), hãy
thử lần lượt các cách sau trong `config.py`:

1. **Giảm `INFERENCE_IMG_SIZE`**: đổi từ `320` xuống `256` hoặc `224`. Đây là
   cách hiệu quả nhất vì tốc độ model AI giảm theo bậc 2 so với kích thước ảnh.
2. **Tăng `DETECT_EVERY_N_FRAMES`**: đổi từ `2` lên `3` hoặc `4` để gửi frame
   cho thread AI ít thường xuyên hơn, video hiển thị vẫn mượt vì khung hình
   vẫn được đọc liên tục (lưu ý: việc xử lý AI vẫn chạy trên thread riêng nên
   không trực tiếp block hiển thị, tham số này chủ yếu giảm tải CPU cho việc
   copy/gửi frame).
3. **Kiểm tra GPU**: khi chạy, terminal sẽ in ra dòng `[INFO] Phát hiện GPU...`
   hoặc `...dùng CPU`. Nếu máy có GPU NVIDIA nhưng vẫn báo dùng CPU, có thể
   PyTorch bạn cài là bản CPU-only. Cài lại bản hỗ trợ GPU theo hướng dẫn tại
   https://pytorch.org/get-started/locally/ (chọn đúng phiên bản CUDA của máy).
   Nếu có GPU, hệ thống tự dùng thêm FP16 (`USE_HALF_PRECISION_ON_GPU = True`)
   để tăng tốc hơn nữa.
4. **Đổi `TRACKER_CONFIG` sang `bytetrack.yaml`** (mặc định) thay vì
   `botsort.yaml` nếu máy yếu — ByteTrack nhẹ hơn đáng kể.
5. **Đóng các ứng dụng nặng khác** đang chạy song song (Chrome nhiều tab, IDE
   nặng...) để dành tài nguyên CPU cho chương trình.
6. Nếu máy quá yếu, có thể đổi `MODEL_NAME` trong `config.py` thử các model nhỏ
   hơn nữa (YOLOv8n đã là nhỏ nhất trong dòng YOLOv8, khó giảm thêm; lúc này
   ưu tiên giải pháp 1, 2 và 4).

## 7. Cài giọng tiếng Việt offline (để cảnh báo nghe chuẩn hơn)

`pyttsx3` không tự có giọng tiếng Việt — nó dùng giọng do hệ điều hành cung
cấp. Hệ thống sẽ **tự động dò và chọn giọng tốt nhất có sẵn**, theo thứ tự ưu
tiên: giọng OneCore tiếng Việt (qua SAPI/`pywin32`, chất lượng cao) → giọng
SAPI5/pyttsx3 tiếng Việt thường → giọng mặc định của máy (nếu không tìm được
giọng Việt nào). **Hệ thống không bao giờ bị crash vì thiếu giọng hay thiếu
`pywin32`** — nó luôn tự rơi xuống (fallback) mức kế tiếp và in cảnh báo rõ
ràng ra terminal để bạn biết đang dùng giọng nào.

Nếu máy chưa cài giọng tiếng Việt, cần cài thêm:

**Windows 10/11:**
1. Vào `Settings > Time & Language > Language & region`.
2. Bấm `Add a language`, chọn `Tiếng Việt`, cài đặt.
3. Vào `Settings > Time & Language > Speech`, kiểm tra mục giọng đọc đã có
   `Vietnamese` hay chưa; nếu chưa, bấm vào để tải voice pack (cần Internet
   một lần để tải, sau đó dùng offline được).
4. Chạy lại `python list_voices.py` (file đi kèm) để xác nhận giọng tiếng
   Việt đã xuất hiện và lấy đúng `id` của giọng đó.
5. (Tùy chọn) copy `id` đó vào `PREFERRED_VOICE_ID` trong `config.py` để ép
   hệ thống luôn dùng đúng giọng này.
6. (Tùy chọn, để dùng giọng OneCore chất lượng cao) cài thêm: `pip install pywin32`.

**macOS:**
1. Vào `System Settings > Accessibility > Spoken Content`.
2. Chọn `System Voice > Manage Voices`, tìm `Vietnamese`, tải về.
3. Chạy `python list_voices.py` để kiểm tra và lấy `id`.

**Linux (espeak):**
- Chạy `espeak --voices` để xem có dòng `vi` (Vietnamese) hay không.
- Lưu ý: giọng tiếng Việt của espeak vẫn nghe khá "robot", không thật sự tự
  nhiên như Windows/macOS, vì espeak là synthesizer dạng formant đơn giản.

**Lưu ý quan trọng:** dù cài giọng tiếng Việt offline, chất lượng vẫn không
tự nhiên bằng các dịch vụ TTS thần kinh (neural TTS) như Google TTS hay
Microsoft Edge TTS — nhưng các dịch vụ đó cần kết nối Internet khi đọc. Nếu
sau này muốn nâng cấp chất lượng giọng và có Internet ổn định, có thể đề xuất
trong báo cáo hướng phát triển: tích hợp Edge-TTS hoặc gTTS thay cho pyttsx3.

## 8. Các cải tiến chính so với bản đầu tiên (để viết báo cáo)

| Cải tiến | Vấn đề cũ | Giải pháp mới |
|---|---|---|
| **Object Tracking** (ByteTrack) | Mỗi frame phát hiện lại từ đầu, cảnh báo "nhấp nháy", dễ nhầm vật khi có nhiều vật cùng loại | Mỗi vật có track ID ổn định xuyên suốt nhiều frame qua `model.track(persist=True)` |
| **Cảnh báo "đang lại gần nhanh"** | Chỉ biết khoảng cách tĩnh tại 1 thời điểm, không biết vật đang tiến tới hay đứng yên | Tính tốc độ thay đổi diện tích bounding box theo lịch sử track, cảnh báo sớm vật nguy hiểm đang tiến tới |
| **Lọc theo `RELEVANT_CLASSES`** | Định nghĩa trong config nhưng chưa được dùng — mọi vật COCO đều bị xử lý | `main.py` lọc bỏ vật không liên quan đến an toàn trước khi xử lý/cảnh báo |
| **Ưu tiên cảnh báo** (`OBSTACLE_PRIORITY`, `MAX_ALERTS_PER_CYCLE`) | Định nghĩa trong config nhưng chưa được dùng — có thể bị ngập cảnh báo khi nhiều vật cùng lúc | Chọn ra N vật nguy hiểm nhất mỗi chu kỳ, theo mức độ khẩn cấp rồi theo độ ưu tiên loại vật |
| **TTS có fallback an toàn** | `voice_alert.py` cũ giả định luôn có `pywin32`, có thể crash nếu thiếu | Tự dò OneCore → SAPI5/pyttsx3 → giọng mặc định, không bao giờ crash, luôn báo rõ đang dùng giọng nào |
| **Tối ưu FPS (GPU)** | Chưa dùng FP16 trên GPU | `USE_HALF_PRECISION_ON_GPU` tự áp dụng FP16 khi có CUDA, tự bỏ qua trên CPU |

## 9. Hạn chế và hướng phát triển (gợi ý viết báo cáo)

**Hạn chế:**
- Ước lượng khoảng cách dựa trên diện tích bounding box là tương đối, không
  chính xác bằng đơn vị mét, và phụ thuộc vào kích thước thật của vật thể
  (ví dụ một chiếc ô tô ở xa vẫn có thể to hơn một cái ghế ở gần).
- Ước lượng tốc độ lại gần dựa trên thay đổi diện tích 2D, nên với vật di
  chuyển ngang (không phải đi thẳng vào camera) độ chính xác sẽ giảm.
- Chỉ phát hiện được 80 loại vật thể có trong bộ dữ liệu COCO mà YOLOv8n được
  huấn luyện, có thể chưa nhận diện một số vật cản đặc thù (ví dụ: hố ga, bậc
  thang nhỏ, dây điện...).
- Tracking (ByteTrack) có thể bị đổi track ID khi vật bị che khuất hoàn toàn
  trong thời gian dài, hoặc khi nhiều vật giống nhau đi cắt qua nhau.
- Hiệu năng (FPS) phụ thuộc vào cấu hình laptop (CPU/GPU).

**Hướng phát triển:**
- Dùng camera stereo hoặc cảm biến độ sâu (depth sensor, LiDAR) để đo
  khoảng cách thực tế chính xác hơn.
- Kết hợp thêm cảm biến siêu âm/hồng ngoại để bổ trợ cho các vật cản ở thấp
  (vỉa hè, bậc thang) mà camera khó phát hiện.
- Huấn luyện lại (fine-tune) model trên bộ dữ liệu riêng, bổ sung các loại
  vật cản đặc thù tại Việt Nam.
- Nâng cấp tracker lên BoT-SORT có Re-ID để giảm đổi track ID khi vật bị che
  khuất, đặc biệt trong cảnh đông người.
- Đóng gói thành thiết bị đeo được (wearable) chạy trên Raspberry Pi/Jetson
  Nano, tích hợp tai nghe xương (bone conduction) để không che tai người dùng.
