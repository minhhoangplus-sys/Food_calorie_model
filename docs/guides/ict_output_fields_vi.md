# Ghi chú cho nhóm ICT: các trường mới trong kết quả (Giai đoạn 2, 2026-12-14)

Hàm `predict_meal(image_path)` vẫn trả về JSON như trước. **Không có trường cũ nào bị xóa hay đổi tên.**
Chỉ có thêm các trường mới, và trường `volume_source` có thêm một giá trị mới.

## 1. Trường mới cho từng món (`items[i]`)

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `needs_review` | true / false | `true` = nên nhờ người dùng kiểm tra lại số gam của món này |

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
| Khoảng cách camera lạ (gần hơn 18 cm hoặc xa hơn 75 cm) | **mọi món** đều bị gắn cờ |

Món `duplicate` **không bao giờ** bị gắn cờ (nó là 0 g), kể cả khi khoảng cách camera lạ.
Nếu không đo được khoảng cách camera: mỗi món chỉ nhận **một** khẩu phần chuẩn, các hộp thừa cùng món là `duplicate`.

16 món chưa có dữ liệu cân (luôn được gắn cờ khi đo bằng diện tích): avocado, baked_beans, cabbage, cheese_burger,
chicken_tender, chips, french_fries, fried_egg, fried_rice, hash_brown, mashed_potatoes, pancake, pasta, shrimp, waffle, yeast_bread.

## 5. Gợi ý cho giao diện

- Món có `needs_review = true`: hiện huy hiệu vàng "Vui lòng kiểm tra" và các nút **Nhỏ / Chuẩn / Lớn** hoặc ô nhập gam.
- Bữa ăn có `needs_review = true`: hiện một dòng nhắc ở trên cùng.
- `total_calories` đã **không** tính các món `duplicate` (chúng là 0 kcal), nên không cần trừ gì thêm.

## 6. Độ tin cậy của cờ (đo trên 40 đĩa train Nutrition5k mà mô hình chưa học)

- Đĩa bị gắn cờ sai trung bình **150 kcal**, đĩa không bị gắn cờ sai **50 kcal** → khi cờ bật, thường là đúng cần kiểm tra.
- Nhưng cờ chỉ bắt được **3 trên 10** đĩa sai nặng. Lỗi lớn nhất còn lại (đoán sai khoảng cách camera) không nhìn thấy được
  từ một ảnh → Giai đoạn 3 thử đặt **thẻ ngân hàng** cạnh đĩa làm thước đo.

## 7. Ví dụ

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
