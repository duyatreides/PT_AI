# Gym PT AI (v2.0)

Huấn luyện viên Gym cá nhân bằng camera: **MediaPipe 2D + 3D (`pose_world_landmarks`)** kết hợp **theo dõi đầu thanh tạ (Kalman + Hough Circle)** → đo góc khớp, bar path, tốc độ tạ, kiểm tra chất lượng quay (Camera QC), chấm điểm 0-100 từng rep
→ **lưu toàn bộ vào Oracle/SQLite** → hỗ trợ **phân tích lại từ BLOB (`reanalyze`)**, HLV gán nhãn → **huấn luyện lại mô hình theo từng bài tập**.
Hỗ trợ sẵn **Push Press, Squat, Deadlift, Bench Press** và cho phép **tự tạo bài tập mới** qua JSON/YAML hoặc Web UI Builder. Báo cáo bằng tiếng Việt (terminal, HTML và Web Dashboard + FastAPI).

## Kiến trúc & vòng lặp học

```
camera/video ─▶ MediaPipe (33 khớp + mặt nạ lưng) ─▶ động học (tách rep, góc, tốc độ)
      ▲                                                       │
      │                                          bộ luật chấm điểm ─┬─▶ điểm luật
      │                                          mô hình ML đang chạy ┘   (trộn bằng alpha)
      │                                                       ▼
  HLV gán nhãn ◀──────────── ORACLE: ATHLETE · TRAINING_SESSION · SESSION_POSE (BLOB)
  (gympt label)                       REP · REP_LABEL · MODEL_VERSION (BLOB)
      │                                                       │
      └──────────────▶ gympt train (champion vs challenger) ◀─┘
```

| Bảng | Nội dung |
|---|---|
| `ATHLETE` | người tập (cờ `IS_DEMO` cho dữ liệu mô phỏng) |
| `TRAINING_SESSION` | mỗi buổi tập: fps, tỉ lệ thấy người, biến thể, điểm TB, giảm tốc độ, model đã dùng |
| `SESSION_POSE` | điểm khớp thô nén (BLOB) → phân tích lại khi đổi thuật toán, không cần video (video **không** được lưu) |
| `REP` | số đo từng rep (góc, cm, m/s...), điểm luật / ML / cuối, trạng thái từng hạng mục (JSON) |
| `REP_LABEL` | nhãn HLV: điểm 0-100 + các lỗi cần sửa (nhiều HLV/rep, lấy trung bình & đa số phiếu) |
| `MODEL_VERSION` | mỗi lần train = 1 phiên bản (BLOB, sha256, chỉ số đánh giá, `IS_ACTIVE`) |

### Cách mô hình học (đọc kỹ)
- **Nhãn HLV là nguồn sự thật** (trọng số 1.0). Rep chưa có nhãn dùng điểm của bộ luật làm *nhãn giả* với trọng số thấp (0.25).
  Nếu chỉ có nhãn giả, mô hình chỉ bắt chước bộ luật, **không thông minh hơn luật**.
- Đánh giá **tách theo buổi tập** (rep của cùng một buổi không vừa nằm trong train vừa nằm trong test).
  Ít hơn 5 buổi → mô hình được lưu nhưng **không tự kích hoạt**.
- **Champion/challenger**: mô hình mới chỉ được kích hoạt nếu tốt hơn mô hình đang chạy ≥ 2% trên cùng tập kiểm tra.
  Rollback bằng `gympt activate <id>`.
- **Điểm cuối = α·ML + (1-α)·luật.** α = 0 cho đến khi có ≥ 30 rep có nhãn HLV **và** ML sai lệch so với HLV ít hơn luật ≥ 5%.
  Nhờ vậy mô hình chưa được chứng minh không làm lệch điểm của người tập.
- Hai mô hình: `GradientBoostingRegressor` (điểm) + `RandomForestClassifier` đa nhãn (cờ lỗi, dùng để cảnh báo thêm).

## Cài đặt
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[vision,dev]"
cp .env.example .env                                      # sửa thông tin Oracle
```

### Oracle
- Cần Oracle **12c trở lên** (dùng cột IDENTITY, `IS JSON`). `python-oracledb` chạy *thin mode*, **không cần Oracle Client**.
- Chạy nhanh bản local: `docker compose up -d` (Oracle Free, user `gympt`, DSN `localhost:1521/FREEPDB1`).
- Với Oracle có sẵn: tạo user `gympt` có quyền `CREATE SESSION, CREATE TABLE, CREATE SEQUENCE` và quota trên tablespace, rồi điền `.env`.
- `gympt init-db` tạo bảng (chạy lại nhiều lần an toàn). Thiếu `ORACLE_DSN` thì tự dùng SQLite (chỉ để dev/test).

## Quy trình dùng hằng ngày
```bash
gympt init-db                                                   # một lần (hoặc migrate bảng mới)
gympt serve --host 127.0.0.1 --port 8000                        # mở Web UI + FastAPI (/docs)

gympt analyze --athlete nguyen --exercise squat --height 175 --source set1.mp4 --out bao_cao.html
gympt reanalyze --session 5                                     # phân tích lại từ SESSION_POSE BLOB
gympt reanalyze-all --exercise squat                            # phân tích lại hàng loạt
gympt exercises                                                 # danh sách bài tập
gympt exercise-add my_exercise.json                             # thêm bài tập mới

# vòng huấn luyện theo từng bài tập
gympt label --session 5 --labeler hlv_an
gympt train --exercise squat
gympt models --exercise squat
```
Tự động hoá huấn luyện hằng tuần (Linux): `0 2 * * 0  cd /duong/dan/gympt && .venv/bin/gympt train`
(Windows: Task Scheduler chạy `gympt train`).

**Thử không cần camera / Oracle thật:** `GYMPT_DB_URL=sqlite:///thu.db gympt init-db && gympt demo --with-labels && gympt train --include-demo`.

## Quay video để số đo đáng tin
Camera nhìn **ngang** (90°), cố định, ngang tầm hông, thấy toàn thân đầu → chân, ánh sáng đều, mặc đồ ôm, 3-8 rep/set.
Nhập đúng chiều cao (`--height`) vì khoảng cách cm quy đổi từ chiều cao.

## Giới hạn cần biết
- Vị trí tạ được **xấp xỉ bằng cổ tay**; độ chính xác chưa đối chiếu với thiết bị đo chuyên dụng (vd. cảm biến vận tốc).
- Đo ưỡn lưng dựa vào mặt nạ phân đoạn nên nhạy với quần áo rộng/nền rối. Dùng `--no-mask` để bỏ hạng mục này.
- Ngưỡng trong `src/gympt/rules.py` là **tham khảo**, hãy chỉnh cùng HLV thật. Đây không phải tư vấn y khoa.
- `train` nạp/ghi mô hình bằng `joblib` (pickle): chỉ dùng với CSDL bạn tin cậy (có kiểm sha256 để phát hiện hỏng/đổi file).
- Chỉ hỗ trợ push press. Thêm bài mới = thêm hàm tách rep + bảng luật + `EXERCISE_CODE` (cột `EXERCISE_CODE` đã sẵn).
- Phần Oracle viết theo tài liệu python-oracledb và **đã kiểm thử logic trên SQLite**; hãy chạy `gympt init-db` + `gympt demo` trên Oracle của bạn để xác nhận trước khi dùng thật.

## Riêng tư
Hệ thống chỉ lưu **toạ độ điểm khớp**, không lưu video/ảnh. Dữ liệu vẫn là dữ liệu cá nhân về cơ thể: cần có sự đồng ý của người tập,
đặt mật khẩu Oracle mạnh (qua `.env`, không commit lên git) và giới hạn quyền truy cập CSDL.

## Phát triển
```bash
pytest -q      # 6 test: tách rep, lưu/đọc CSDL, báo cáo, vòng học đầy đủ, loại dữ liệu demo
```
