# Ghi chú cho nhóm ICT: các trường mới trong kết quả (Giai đoạn 2, 2026-12-14)

Hàm `predict_meal(image_path)` vẫn trả về JSON như trước. **Không có trường cũ nào bị xóa hay đổi tên.**
Chỉ có thêm các trường mới, và trường `volume_source` có thêm một giá trị mới.

## 1. Trường mới cho từng món (`items[i]`)

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `needs_review` | true / false | `true` = nên nhờ người dùng kiểm tra lại món này (tên món hoặc số gam; xem lý do trong `review_reasons`) |

## 2. Trường mới cho cả bữa ăn (cấp ngoài cùng)

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `needs_review` | true / false | `true` nếu **ít nhất một món** cần kiểm tra, hoặc không tìm thấy món nào |
| `review_reasons` | danh sách chữ (tiếng Anh) | lý do, ví dụ `"white_rice: standard serving used (...)"` hoặc `"no food found"` |

## 3. Giá trị mới của `volume_source`

| Giá trị | Ý nghĩa | Gợi ý hiển thị |
|---|---|---|
| `area` | đo được gam từ ảnh | hiển thị bình thường |
| `fallback` | không đo được, dùng khẩu phần chuẩn | hiển thị + huy hiệu "Vui lòng kiểm tra" |
| `duplicate` (**mới**) | hộp thừa trống của một món đã được tính rồi, **0 g, 0 kcal** | **ẩn đi** (hoặc gộp vào món cùng tên) |

## 4. Khi nào một món bị gắn `needs_review = true`

| Trường hợp | Ví dụ |
|---|---|
| Dùng khẩu phần chuẩn thay vì đo | viền món quá nhỏ để đo |
| Phần ăn rất nhỏ (dưới 0.1 lần khẩu phần chuẩn), vẫn giữ số đo | 10 g khoai tây |
| Phần ăn quá lớn (trên 5 lần khẩu phần chuẩn) → hạ xuống mức **Lớn** (1.5 lần khẩu phần chuẩn) | `volume_source = "fallback"` |
| Món **chưa có dữ liệu cân** (gam/cm² là ước đoán, `g_per_cm2_source = "thickness"`) | `cheese_burger`, `french_fries`, `pasta`, ... (16 món) |
| Khoảng cách camera lạ (gần hơn 18 cm hoặc xa hơn 75 cm) — **chỉ khi dùng Depth Anything**; app mặc định (30 cm cố định) không bao giờ bật cờ này | **mọi món** đều bị gắn cờ |
| **Mô hình không chắc tên món** (độ tin cậy `confidence` dưới 0.6, thêm 2026-12-19) → nhờ người dùng **xác nhận tên món** | `"carrot: low confidence 0.30 (< 0.6), please confirm the food"` |

Món `duplicate` **không bao giờ** bị gắn cờ (nó là 0 g), kể cả khi khoảng cách camera lạ.
Nếu không đo được khoảng cách camera: mỗi món chỉ nhận **một** khẩu phần chuẩn, các hộp thừa cùng món là `duplicate`.

16 món chưa có dữ liệu cân (luôn được gắn cờ khi đo bằng diện tích): avocado, baked_beans, cabbage, cheese_burger,
chicken_tender, chips, french_fries, fried_egg, fried_rice, hash_brown, mashed_potatoes, pancake, pasta, shrimp, waffle, yeast_bread.

## 5. Gợi ý cho giao diện

- Món có `needs_review = true`: hiện huy hiệu vàng "Vui lòng kiểm tra" và các nút **Nhỏ / Chuẩn / Lớn** hoặc ô nhập gam.
- Bữa ăn có `needs_review = true`: hiện một dòng nhắc ở trên cùng.
- Lý do có chữ `low confidence`: hỏi **tên món** trước, ví dụ "Đây có phải là cà rốt không? ✔ / Đổi món".
  Ngưỡng 0.6 bắt được khoảng 6/10 hộp sai tên món (đo trên 536 ảnh VFN val), nhưng cũng hỏi lại khoảng 14% món đã đúng;
  khoảng 4/10 hộp sai có độ tin cậy cao nên không bị bắt — người dùng vẫn nên có nút đổi món cho mọi món.
- `total_calories` đã **không** tính các món `duplicate` (chúng là 0 kcal), nên không cần trừ gì thêm.

## 6. Độ tin cậy của cờ (đo trên 40 đĩa train Nutrition5k mà mô hình chưa học)

- Đĩa bị gắn cờ sai trung bình **150 kcal**, đĩa không bị gắn cờ sai **50 kcal** → khi cờ bật, thường là đúng cần kiểm tra.
- Nhưng cờ chỉ bắt được **3 trên 10** đĩa sai nặng. Lỗi lớn nhất còn lại (khoảng cách camera) không nhìn thấy được
  từ một ảnh → từ 2026-12-21 app **giả định 30 cm** và nhờ ICT hướng dẫn người dùng (xem mục 8).

## 7. Ống kính điện thoại (thêm 2026-12-19, Giai đoạn 3)

Ống kính quyết định 1 điểm ảnh bằng bao nhiêu cm, nên ảnh hưởng trực tiếp tới số gam.
Module lấy ống kính theo thứ tự:

| Thứ tự | Nguồn | `focal_source` |
|---|---|---|
| 1 | ICT truyền vào: `predict_meal(path, lens_mm_35=27)` (ví dụ màn hình chụp ảnh của app tự đọc được ống kính) | `"given"` |
| 2 | Thông tin camera có sẵn trong **file ảnh gốc** (tiêu cự quy đổi 35 mm) | `"exif"` |
| 3 | Không biết: giả định góc nhìn 70° theo **cạnh dài** của ảnh | `"assumed"` |

Trường mới ở cấp ngoài cùng: `focal_source` và `lens_mm_35` (số mm, hoặc `null` nếu không biết). `focal_px` vẫn như cũ.

**Việc ICT cần làm:**
- Truyền **file ảnh gốc** cho module. Nếu backend thu nhỏ hoặc lưu lại ảnh trước (ví dụ bằng PIL/Pillow), thông tin
  camera thường bị mất → hãy đọc ống kính trước rồi truyền `lens_mm_35`, hoặc giữ lại file gốc.
- Thu nhỏ ảnh thì **được**, nhưng **không được cắt (crop)** ảnh.
- Ảnh gửi qua Messenger/Zalo hoặc ảnh chụp màn hình không còn thông tin camera → module dùng 70° (kém chính xác hơn).
- Camera trên trình duyệt (web) không cho biết ống kính → cũng dùng 70°.

Trước bản sửa này, ảnh chụp **dọc** bị tính sai góc nhìn (đặt 70° lên cạnh ngắn) nên diện tích lớn gấp ~1.8 lần.

## 8. Khoảng cách camera cố định 30 cm (thêm 2026-12-21) — **ICT cần làm**

App **không còn đoán khoảng cách bằng Depth Anything** (trên điện thoại nó sai 2.3–5.5 lần). Thay vào đó module
giả định điện thoại cách đĩa **30 cm** (`camera.distance_source: fixed`, `camera_distance_cm: 30`).
Trường `camera_distance_cm` trong kết quả sẽ là `30.0` (trừ khi ICT truyền `predict_meal(path, camera_distance_cm=...)`). Module cũng nhẹ và nhanh hơn (không tải Depth Anything).

**Màn hình chụp ảnh cần hướng dẫn người dùng:**
- Chữ gợi ý: **"Giữ điện thoại cách đĩa khoảng 30 cm (khoảng một gang tay rưỡi), chụp thẳng từ trên xuống"**.
- Nên có hình minh họa; nếu làm được thì thêm đèn báo máy đã nằm phẳng (dùng `DeviceOrientationEvent` của trình duyệt).
- Nếu người dùng cầm ở 25 cm hoặc 35 cm, số gam lệch khoảng ±30% → luôn cho người dùng sửa bằng nút **Nhỏ / Chuẩn / Lớn**.

Kiểm tra trên 33 ảnh thật (7 phần ăn đã cân, 1 điện thoại): sai số gam trung vị **36%**.

## 9. Ví dụ

```json
{
  "total_calories": 412.5,
  "needs_review": true,
  "review_reasons": ["white_rice: standard serving used (mask too small (3 px))"],
  "items": [
    {"food_name": "white_rice", "estimated_mass_g": 158.0, "volume_source": "fallback", "needs_review": true},
    {"food_name": "chicken", "estimated_mass_g": 120.3, "volume_source": "area", "needs_review": false},
    {"food_name": "chicken", "estimated_mass_g": 0.0, "volume_source": "duplicate", "needs_review": false}
  ]
}
```

(Ví dụ đã rút gọn: mỗi món còn có `bbox`, `confidence`, `kcal`, `fallback_reason`, ...)
