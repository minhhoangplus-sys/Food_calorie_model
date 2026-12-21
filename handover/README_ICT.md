# Module ước tính calo từ ảnh bữa ăn: hướng dẫn cho nhóm ICT

> **Muốn hiểu toàn bộ dự án** (dữ liệu, cách huấn luyện, vì sao chọn cách làm này, kết quả, giới hạn)?
> Đọc `docs/TONG_QUAN_DU_AN.md`. File này chỉ hướng dẫn cài đặt và sử dụng.

Gói này do nhóm Data Science (DS) bàn giao. Đưa vào **một ảnh chụp bữa ăn**, module trả về **danh sách món
(25 loại), số gam và số kcal của từng món** dưới dạng JSON. Không cần repo git của nhóm DS.

```
Ảnh ──► ① YOLO11n: tìm món, vẽ khung ──► ② MobileSAM: tô đúng hình món trong khung
     ──► ③ diện tích (cm²) × gam/cm² = số gam ──► ④ số gam × kcal/100 g = kcal
```

## 1. Trong gói có gì

| Đường dẫn | Là gì |
|---|---|
| `pipeline/predict.py` | **File chính.** Hàm `predict_meal()` |
| `pipeline/*.py` (6 file còn lại) | Các bước bên trong (SAM, gam, ống kính, dinh dưỡng, …) |
| `pipeline/pipeline_config.yaml` | Mọi thiết lập (khoảng cách 30 cm, ngưỡng tin cậy 0.15, …) |
| `pipeline/test_handover.py` | Script tự kiểm tra: chạy 1 lệnh, đọc PASS / FAIL |
| `models/best_n5k_25_clean.pt` | Mô hình YOLO (5 MB) |
| `models/mobile_sam.pt` | Mô hình MobileSAM (39 MB) |
| `models/model_meta_25.json` | Tên 25 món + ngưỡng tin cậy |
| `models/v1_25class/nutrition_density_table.json` | Bảng dinh dưỡng (kcal/100 g, khẩu phần chuẩn, biến thể) |
| `data/area_calibration_25_clean_lensfix.json` | Số gam trên mỗi cm² của từng món |
| `data/density_calibration_25.json` | Hệ số mật độ (module đọc khi khởi động) |
| `sample/` | Ảnh mẫu + kết quả mong đợi (cho script kiểm tra) |
| `docs/TONG_QUAN_DU_AN.md` | **Tổng quan dự án**: quy trình, dữ liệu, quyết định, kết quả, giới hạn |
| `docs/ict_output_fields_vi.md` | Giải thích chi tiết các trường JSON, cờ "vui lòng kiểm tra", ống kính, 30 cm |
| `docs/evaluation_results.md` | Kết quả đánh giá cuối cùng (tiếng Anh) |
| `requirements.txt`, `VERSION.txt` | Thư viện cần cài; phiên bản + mã SHA-256 của mô hình |

**Giữ nguyên cấu trúc thư mục.** Module tìm mô hình và dữ liệu theo đường dẫn tính từ thư mục chứa `pipeline/`.
Có thể đặt cả thư mục `food_calorie_module/` vào bất kỳ đâu trong backend.

## 2. Cài đặt (Python 3.10 trở lên, đã thử với 3.12)

```bash
cd food_calorie_module
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
# Máy chủ không có GPU: cài bản torch cho CPU trước (nhẹ hơn ~2 GB)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Kiểm tra (làm 1 lần sau khi cài)

```bash
python pipeline/test_handover.py
```

Kết quả đúng:

```
  [PASS] all model / data files present
  [PASS] models loaded and predict_meal() ran (...)
  [PASS] JSON has every field with sane values
  [PASS] same result as the DS team (foods + kcal within 5%)
  [PASS] debug picture written: .../handover_debug.jpg
RESULT: PASS - 3 foods, 238 kcal
```

Mở `handover_debug.jpg` để xem khung và số gam. Ảnh mẫu là một đĩa của bộ dữ liệu Nutrition5k
(gà 88 g, cà rốt 63 g, khoai tây 51 g = **274 kcal** cân thật; module ra **238 kcal**).
Thử ảnh của bạn: `python pipeline/test_handover.py --image anh_cua_ban.jpg`.
Có dòng `FAIL` → gửi toàn bộ chữ in ra màn hình cho nhóm DS.

## 4. Dùng trong backend

```python
import sys
sys.path.insert(0, "/duong/dan/toi/food_calorie_module")   # thư mục chứa pipeline/
from pipeline.predict import predict_meal

result = predict_meal("anh_goc.jpg")     # lần gọi đầu tải mô hình (vài giây), các lần sau nhanh
print(result["total_calories"], [it["food_name"] for it in result["items"]])
```

Tham số (đều không bắt buộc):

| Tham số | Mặc định | Khi nào dùng |
|---|---|---|
| `conf_threshold` | 0.15 | Ngưỡng tin cậy của YOLO. Nên để mặc định |
| `lens_mm_35` | đọc từ file ảnh | App tự biết ống kính điện thoại (tiêu cự quy đổi 35 mm) |
| `camera_distance_cm` | 30 | App biết điện thoại cách đĩa bao xa (ví dụ có giá đỡ) |

Ví dụ FastAPI (tải mô hình một lần khi khởi động, mỗi lần chỉ xử lý một ảnh):

```python
import shutil, sys, tempfile, threading
from pathlib import Path
from fastapi import FastAPI, UploadFile

sys.path.insert(0, "/duong/dan/toi/food_calorie_module")
from pipeline.predict import predict_meal

app = FastAPI()
_lock = threading.Lock()          # mô hình không an toàn khi nhiều luồng gọi cùng lúc

@app.on_event("startup")
def warm_up():
    predict_meal("/duong/dan/toi/food_calorie_module/sample/sample_meal.png")

@app.post("/predict")
def predict(photo: UploadFile):   # "def" (không async): FastAPI chạy trong luồng riêng
    suffix = Path(photo.filename or "x.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        shutil.copyfileobj(photo.file, tmp)   # lưu NGUYÊN file gốc: giữ thông tin ống kính (EXIF)
        tmp.flush()
        with _lock:
            return predict_meal(tmp.name)
```

(Đoạn FastAPI là gợi ý; nhóm DS chưa chạy thử nó. Phần `predict_meal()` thì đã kiểm tra.)

## 5. Kết quả JSON

```json
{
  "items": [
    {"class_id": 6, "food_name": "carrot", "bbox": [190.2, 178.7, 418.7, 369.5], "confidence": 0.964,
     "estimated_mass_g": 68.4, "portion_preset": "Small", "kcal": 28.0,
     "volume_source": "area", "fallback_reason": null, "needs_review": false,
     "area_cm2": 78.0, "g_per_cm2": 0.877, "g_per_cm2_source": "fitted", "mask_area_px": 23074}
  ],
  "total_calories": 238.5,
  "needs_review": false,
  "review_reasons": [],
  "image_size": [640, 480], "camera_distance_cm": 35.8, "focal_px": 615.7, "focal_source": "given",
  "lens_mm_35": 33.3, "cm_per_px": 0.0581, "mass_method": "area",
  "timings_ms": {"yolo_ms": 6.2, "sam_ms": 45.2, "volume_ms": 7.0, "total_ms": 66.2}
}
```

(Kết quả thật của ảnh mẫu, rút gọn còn 1 món. Ảnh mẫu dùng khoảng cách 35,8 cm và ống kính 33,3 mm của camera
phòng thí nghiệm; ảnh điện thoại bình thường sẽ có `camera_distance_cm: 30.0`, `focal_source: "exif"`.)

| Trường | Ý nghĩa | Giao diện nên làm gì |
|---|---|---|
| `items[].food_name`, `class_id` | Tên món (1 trong 25), số thứ tự | Hiện tên, cho phép **đổi tên** |
| `items[].bbox` | Khung `[x_min, y_min, x_max, y_max]` theo điểm ảnh của ảnh gốc | Vẽ khung lên ảnh |
| `items[].confidence` | Độ tin cậy YOLO (0–1) | |
| `items[].estimated_mass_g`, `kcal` | Số gam, số kcal của món | Cho sửa bằng nút **Nhỏ / Chuẩn / Lớn** hoặc nhập gam |
| `items[].portion_preset` | `Small` / `Standard` / `Large`: số gam gần mức nào nhất | Chọn sẵn nút tương ứng |
| `items[].volume_source` | `area` = đo từ ảnh; `fallback` = dùng khẩu phần chuẩn; `duplicate` = khung thừa, 0 g | **Ẩn** các món `duplicate` |
| `items[].needs_review` | `true` = nên nhờ người dùng kiểm tra món này | Huy hiệu "Vui lòng kiểm tra" |
| `items[].variants` | Chỉ có ở `chicken`, `red_meat`: kcal nếu là ức gà / đùi gà / bò / heo / … | Cho người dùng chọn loại thịt |
| `total_calories` | Tổng kcal | Tính lại khi người dùng sửa |
| `needs_review`, `review_reasons` | Cả bữa cần kiểm tra không, lý do (tiếng Anh) | |
| `camera_distance_cm`, `focal_*`, `lens_mm_35`, `cm_per_px` | Thông tin tính kích thước | Không cần hiện; lưu lại để gỡ lỗi |

Không tìm thấy món nào → `items: []`, `total_calories: 0`, `needs_review: true`, lý do `"no food found"`.
**Khác với kế hoạch ban đầu:** không còn trường `volume_cm3` (module đo **diện tích**, không đo thể tích).
Chi tiết hơn: `docs/ict_output_fields_vi.md`.

## 6. Ba điều màn hình chụp ảnh cần làm

1. Chữ hướng dẫn: **"Giữ điện thoại cách đĩa khoảng 30 cm, chụp thẳng từ trên xuống"**. Lệch thành 25 hoặc 35 cm
   thì số gam lệch khoảng ±30%.
2. Gửi **file ảnh gốc** (không cắt ảnh, không lưu lại bằng Pillow trước khi gọi module): file gốc có thông tin ống kính.
   Ảnh không có thông tin này (ảnh qua Zalo/Messenger, camera trực tiếp trên trình duyệt) → module giả định góc
   nhìn 70°, kém chính xác hơn.
3. Luôn cho người dùng **sửa**: đổi tên món, xóa khung thừa, thêm món bị sót, chọn Nhỏ / Chuẩn / Lớn.
   Đây là cách các app calo thương mại vẫn làm.

## 7. Độ chính xác và tốc độ (tóm tắt, chi tiết trong `docs/evaluation_results.md`)

| Đo cái gì | Trên dữ liệu nào | Kết quả |
|---|---|---|
| Tìm và gọi đúng tên món | 1.016 ảnh VFN chưa từng dùng | mAP50-95 0,455; ảnh 1 món tốt hơn nhiều so với ảnh nhiều món |
| Số lần người dùng phải sửa | cùng 1.016 ảnh | trung bình 0,86 lần/ảnh; 54% ảnh không cần sửa |
| Số gam so với cân thật | 49 đĩa Nutrition5k (camera phòng thí nghiệm, biết khoảng cách) | sai số trung vị 19%, sai lệch kcal trung bình 62 kcal/đĩa |
| Số gam trên ảnh điện thoại thật | 33 ảnh, 7 phần ăn, 1 điện thoại, 30 cm | sai số trung vị 36% (mẫu rất nhỏ) |
| Thời gian / ảnh điện thoại 12 MP (sau lần gọi đầu) | 8 ảnh, laptop RTX 4060 / Ryzen 7 | GPU: 0,14 giây; CPU: khoảng 1 giây (MobileSAM chiếm phần lớn) |

Món hay nhầm: gà ↔ thịt đỏ. Món nhỏ (dưới 5% diện tích ảnh) thường bị sót.

## 8. Giấy phép: chỉ dùng cho đồ án / nghiên cứu

| Thành phần | Giấy phép |
|---|---|
| Ultralytics YOLO11 (thư viện và mô hình) | AGPL-3.0: dùng cho đồ án được; app **thương mại** thì phải mở mã nguồn hoặc mua giấy phép |
| MobileSAM | Apache-2.0 |
| Dữ liệu huấn luyện VIPER-FoodNet (VFN) | chỉ dùng cho nghiên cứu học thuật |
| Ảnh mẫu `sample/sample_meal.png` | Nutrition5k (Google), CC BY 4.0 |

Phiên bản và mã kiểm tra của mô hình: `VERSION.txt`. Có thắc mắc: liên hệ nhóm DS.
