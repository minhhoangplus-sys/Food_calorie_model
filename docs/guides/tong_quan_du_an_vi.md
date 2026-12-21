# Tổng quan dự án: ước tính calo từ ảnh bữa ăn (phần Data Science)

Tài liệu này kể lại **toàn bộ dự án** của nhóm Data Science (DS), từ đầu đến bản bàn giao (21/12/2026), cho các bạn
nhóm ICT và cho ai cần trình bày dự án trước hội đồng. Hướng dẫn cài đặt và dùng module nằm ở `README.md`;
tài liệu này giải thích **module làm gì, vì sao làm như vậy, và kết quả ra sao**.

---

## 1. Bài toán và quy trình 4 bước

**Đầu vào:** một ảnh chụp bữa ăn từ trên xuống. **Đầu ra:** có những món gì, mỗi món bao nhiêu gam, bao nhiêu kcal.

```
 Ảnh ──► ① TÌM MÓN ──► ② TÔ HÌNH MÓN ──► ③ ĐO SỐ GAM ──► ④ ĐỔI RA KCAL ──► JSON cho app
        (YOLO11n)       (MobileSAM)       (diện tích)      (bảng USDA)
```

| Bước | Công cụ | Làm gì | Ra cái gì |
|---|---|---|---|
| ① Tìm món | **YOLO11n** (mô hình nhận diện vật thể, nhóm tự huấn luyện) | Tìm từng món trong ảnh, gọi tên (1 trong 25 món), vẽ khung chữ nhật | Tên món, khung, độ tin cậy (0–1) |
| ② Tô hình | **MobileSAM** (mô hình "cắt" vật thể, dùng sẵn) | Nhìn **toàn bộ ảnh**, dùng khung của YOLO làm gợi ý, tô đúng từng điểm ảnh thuộc món đó (gọi là *mặt nạ*, mask) | Mặt nạ của từng món |
| ③ Đo số gam | Công thức của nhóm | Đếm điểm ảnh trong mặt nạ → đổi ra cm² → nhân với "số gam trên mỗi cm²" của món đó | Số gam |
| ④ Đổi ra kcal | Bảng dinh dưỡng của nhóm (USDA) | Số gam × kcal trên 100 g | kcal của món, tổng kcal |

Sau bước ④, module còn **gắn cờ "vui lòng kiểm tra"** (`needs_review`) cho món nào nó không chắc, để app nhờ
người dùng xác nhận. Lý do: không mô hình nào đúng 100%, nên app được thiết kế theo kiểu
**"đoán lần đầu tốt + người dùng sửa nhanh"** (đổi tên món, chọn Nhỏ / Chuẩn / Lớn). Các app calo thương mại cũng
làm như vậy.

### 25 món ăn

avocado, bacon, baked_beans, baked_potato, broccoli, cabbage, carrot, cheese_burger, **chicken**, chicken_tender,
chips, french_fries, fried_egg, fried_rice, green_beans, hash_brown, mashed_potatoes, pancake, pasta, pizza,
**red_meat**, shrimp, waffle, white_rice, yeast_bread.

Ban đầu có 28 món. Nhóm gộp 5 loại thịt chín trông rất giống nhau thành 2 nhóm: ức gà + đùi gà → `chicken`;
bò + heo + thịt xay nướng → `red_meat`. Mô hình hay nhầm chúng với nhau, và người dùng có thể chọn đúng loại thịt
trong app (trường `variants` cho biết kcal của từng loại).

---

## 2. Dữ liệu đã dùng

| Bộ dữ liệu | Có gì | Dùng để làm gì |
|---|---|---|
| **VIPER-FoodNet (VFN)**, Đại học Purdue | 14.991 ảnh món ăn kiểu Mỹ, 82 loại, có khung vẽ sẵn, **không có số gam** | Dạy YOLO nhận ra món. Nhóm chọn 25 loại → 5.139 ảnh, chia train 3.576 / val 547 / test 1.016 |
| **Nutrition5k**, Google | Ảnh chụp từ trên xuống bằng camera đặt cố định ~36 cm trong căng-tin, **có số gam cân thật** từng món | Dạy YOLO nhận món trong ảnh chụp từ trên xuống; học "số gam trên mỗi cm²"; chấm điểm số gam. Nhóm tải 319 đĩa có món thuộc 25 loại: train 270 / test 49 |
| Ảnh điện thoại của bạn bè | 33 ảnh của 7 phần ăn đã cân, 1 điện thoại, có thẻ ngân hàng để biết chiều cao chụp | Kiểm tra trên ảnh thật (không chia sẻ ra ngoài) |
| Bảng USDA FoodData Central + FAO/INFOODS | kcal/100 g và khối lượng riêng của từng món | Bảng dinh dưỡng (bước ④) |

### Quy tắc để điểm số trung thực

Một mô hình tự "ôn bài" trên chính đề thi thì điểm sẽ đẹp nhưng vô nghĩa. Vì vậy nhóm chia dữ liệu thành 3 phần:

| Phần | Dùng để |
|---|---|
| **train** | Dạy mô hình, học các con số |
| **val** | So sánh và chọn cách làm tốt nhất |
| **test** | Chấm điểm **đúng một lần** vào cuối, sau khi đã "khóa" mọi thứ |

- Ảnh trùng nhau giữa các phần đã được tìm (so mã MD5 và độ giống nhau của ảnh) và xóa bản ở train.
- Tập test của VFN và 49 đĩa test của Nutrition5k mỗi bộ chỉ được chấm **1 lần**. Script chấm điểm tự từ chối
  chạy lần thứ hai. Hai bộ test này giờ đã "dùng hết".

---

## 3. Bên trong từng bước

### ① YOLO11n: tìm và gọi tên món

- Bước 4 của kế hoạch: so sánh YOLOv8n và YOLO11n trên tập val VFN với cùng cách huấn luyện (ảnh 640 px, 80 vòng).
  **YOLO11n thắng** (mAP50-95 0,475 so với 0,447), lại nhỏ (5 MB) và nhanh, hợp với máy chủ không có GPU.
- Vấn đề: YOLO học trên ảnh VFN (chụp chéo, cận cảnh) nên **bỏ sót gần 2/3 món** trong ảnh chụp từ trên xuống của
  Nutrition5k. Cách sửa: dạy thêm (fine-tune) bằng ảnh train của Nutrition5k. Các khung cho ảnh train được vẽ tự động
  bằng một mô hình khác (OWLv2), rồi nhóm sửa tay 39 đĩa bị vẽ sai. Khung của 49 đĩa test do nhóm tự vẽ và
  **chỉ dùng để chấm điểm**.
- Kết quả: mô hình `best_n5k_25_clean.pt`. Ngưỡng tin cậy 0,15 (khung nào dưới mức này bị bỏ); nếu hai khung khác tên
  chồng lên nhau thì chỉ giữ khung chắc chắn hơn.

### ② MobileSAM: tô hình món

- Khung của YOLO là hình chữ nhật, gồm cả phần đĩa trống. MobileSAM tô **đúng hình dạng món ăn**.
- Mỗi khung được nới rộng 5% trước khi đưa cho MobileSAM (để không cắt mất mép món).
- Nếu hai mặt nạ chồng lên nhau, phần chung thuộc về món mà YOLO chắc chắn hơn, để không tính một chỗ hai lần.
- Kiểm tra bằng mắt trên 40 đĩa: khoảng 35/40 tô sạch; thỉnh thoảng tô lan ra đĩa.

### ③ Từ mặt nạ ra số gam (phương pháp diện tích)

Công thức:

```
cm mỗi điểm ảnh = khoảng cách camera (cm) ÷ tiêu cự (điểm ảnh)
diện tích (cm²) = số điểm ảnh trong mặt nạ × (cm mỗi điểm ảnh)²
số gam          = diện tích × số gam trên mỗi cm² của món đó
```

- **Tiêu cự** (độ "zoom" của ống kính) đọc từ thông tin trong file ảnh gốc (EXIF). Nếu không có thì giả định góc nhìn 70°.
- **Khoảng cách camera**: app giả định **30 cm** và màn hình chụp ảnh nhắc người dùng giữ điện thoại cách đĩa ~30 cm.
- **Số gam trên mỗi cm²** (g/cm²): học từ đĩa train Nutrition5k (số gam cân thật ÷ diện tích đo được) cho 9 món:

| Món | g/cm² | Món | g/cm² |
|---|---|---|---|
| bacon | 0,34 | green_beans | 0,60 |
| broccoli | 0,85 | white_rice | 0,77 |
| carrot | 0,88 | pizza | 0,83 |
| red_meat | 1,15 | chicken | 1,32 |
| baked_potato | 1,33 | | |

  16 món còn lại không có dữ liệu cân, nên dùng ước đoán: khối lượng riêng × độ dày 1,27 cm. App gắn cờ
  "vui lòng kiểm tra" cho các món này.

**Cách dự phòng** (`decide_masses`): mặt nạ quá nhỏ, hoặc số gam lớn hơn 5 lần khẩu phần chuẩn → dùng khẩu phần
chuẩn (hoặc mức Lớn) và gắn cờ. Khung thừa của một món đã được tính → 0 g (`duplicate`, app nên ẩn đi).

### ④ Từ số gam ra kcal

`kcal = số gam × kcal/100 g ÷ 100`, theo bảng `nutrition_density_table.json` (USDA). Bảng còn có khẩu phần chuẩn và
3 mức: **Nhỏ = 0,75×, Chuẩn, Lớn = 1,5×** khẩu phần chuẩn.

### Ví dụ đầy đủ: củ cà rốt trong ảnh mẫu (`sample/sample_meal.png`)

| Bước | Tính toán | Kết quả |
|---|---|---|
| ① YOLO | tìm thấy `carrot`, độ tin cậy 0,96 | khung [190, 179, 419, 370] |
| ② MobileSAM | đếm điểm ảnh trong mặt nạ | 23.074 điểm ảnh |
| ③ cm mỗi điểm ảnh | 35,8 cm ÷ 615,7 điểm ảnh (camera phòng thí nghiệm) | 0,0581 cm |
| ③ diện tích | 23.074 × 0,0581² | 78,0 cm² |
| ③ số gam | 78,0 × 0,877 g/cm² | **68,4 g** (cân thật: 63,1 g) |
| ④ kcal | 68,4 × 41 ÷ 100 | **28 kcal** |

Ảnh điện thoại thật (ví dụ Redmi 14C, ống kính 27 mm, ảnh 3072×4080) có tiêu cự ≈ 3.187 điểm ảnh, nên
1 điểm ảnh ≈ 30 ÷ 3.187 ≈ 0,0094 cm. Cùng công thức, chỉ khác con số.

---

## 4. Những quyết định quan trọng và lý do

| Quyết định | Lý do (đã đo, không đoán) |
|---|---|
| **Đo diện tích, không đo thể tích** | Kế hoạch ban đầu: đo chiều cao món bằng mô hình đoán độ sâu (Depth Anything V2) → thể tích → số gam. Thử trên Nutrition5k: sai số trung vị **100%**. Ngay cả với độ sâu thật từ cảm biến vẫn sai ~33%, vì món mỏng (bacon, pizza) chỉ cao vài mm. Đo diện tích: sai số còn ~19–31% |
| **Khoảng cách cố định 30 cm, không dùng Depth Anything** | Trên ảnh điện thoại, Depth Anything đoán khoảng cách sai 2,3–5,5 lần, tùy điện thoại và cảnh, và không đi theo khoảng cách thật. Một mô hình khác (Apple Depth Pro) còn tệ hơn. Với 30 cm cố định, sai số số gam trên ảnh bạn bè là 36% |
| **Sửa ống kính** | Phát hiện 2 lỗi: (1) ảnh chụp dọc bị tính sai góc nhìn → diện tích to gấp ~1,8 lần; (2) góc nhìn của camera Nutrition5k bị ghi sai (69,4° thay vì 54,9°) → mọi g/cm² bị thấp đi 1,78 lần. Lỗi (2) do một bạn trong nhóm phát hiện |
| **Gộp thịt: 28 → 25 món** | Các loại thịt chín là chỗ mô hình nhầm nhiều nhất |
| **Cờ "vui lòng kiểm tra"** | Đĩa bị gắn cờ có sai số kcal trung bình 179 kcal, đĩa không bị gắn cờ chỉ 40 kcal: cờ chỉ đúng chỗ cần sửa |
| **Không dùng thẻ / đĩa làm thước đo** | Đĩa có nhiều cỡ (sai ±17%). Bắt người dùng đặt thẻ ngân hàng thì phiền, nhóm quyết định không làm |

---

## 5. Dòng thời gian

| Giai đoạn | Làm gì | Kết quả chính |
|---|---|---|
| Bước 1–2 | Kiểm tra dữ liệu VFN, chọn món, đổi sang định dạng YOLO | 28 món, chia train / val / test |
| Bước 3 | Bảng dinh dưỡng và khối lượng riêng (USDA, FAO) | `nutrition_density_table.json` |
| Bước 4 | So sánh YOLOv8n và YOLO11n trên val | Chọn YOLO11n |
| Bước 5 | Xây dựng phần tính calo, kiểm tra bằng Nutrition5k | Bỏ thể tích, chuyển sang diện tích; fine-tune YOLO cho ảnh từ trên xuống |
| Giai đoạn 1 | Chuyển sang 25 món, sửa khung train sai | Mô hình `best_n5k_25_clean.pt` |
| Giai đoạn 2 | Sửa các đĩa sai nặng | Cách dự phòng nhẹ nhàng hơn, cờ "vui lòng kiểm tra" |
| Giai đoạn 3 | Thử trên ảnh điện thoại thật | Sửa ống kính, cờ độ tin cậy thấp (< 0,6), chọn khoảng cách 30 cm |
| Giai đoạn 4 | Chấm 1 lần trên 49 đĩa test Nutrition5k | Sai số số gam trung vị 19% |
| Bước 6 | Chấm 1 lần trên tập test VFN | mAP50-95 0,455 |
| Bước 7 | Đóng gói bàn giao cho ICT | Gói này |

---

## 6. Kết quả cuối cùng

| Đo cái gì | Dữ liệu | Kết quả |
|---|---|---|
| Tìm và gọi đúng tên món (mAP50-95) | 1.016 ảnh test VFN | **0,455**; ảnh 1 món 0,564; ảnh nhiều món khác nhau 0,295 |
| Số lần người dùng phải sửa mỗi ảnh | như trên | **0,86**; 54% ảnh không cần sửa |
| Sai số số gam (trung vị) | 49 đĩa test Nutrition5k (camera cố định) | **19%**; 61% số đĩa sai không quá ±25% |
| Sai lệch kcal trung bình | như trên | **62 kcal/đĩa** (đĩa trung bình 187 kcal) |
| Sai số số gam trên ảnh điện thoại | 33 ảnh, 7 phần ăn, 1 điện thoại | **36%**, phần lớn là đoán thấp |
| Thời gian xử lý 1 ảnh điện thoại | laptop | GPU 0,14 giây; CPU ~1 giây |

Để so sánh: mô hình chỉ dùng ảnh của chính các tác giả Nutrition5k sai ~26% về calo. Các app thương mại trong
một thử nghiệm của NIH (Viện Y tế Quốc gia Mỹ) đoán thấp 250–345 kcal mỗi bữa.

**Giải thích nhanh các chỉ số:**
- **mAP50-95**: điểm tìm món từ 0 đến 1. Khung phải đúng tên và trùng khớp với khung thật; càng cao càng tốt.
- **Sai số trung vị**: xếp sai số của các đĩa từ nhỏ đến lớn, lấy đĩa ở giữa. Một nửa số đĩa sai ít hơn con số này.
- **Trong ±25%**: tỉ lệ đĩa có số gam sai không quá 25%.

Bảng đầy đủ: `docs/evaluation_results.md` (tiếng Anh).

---

## 7. Giới hạn: nói thẳng

1. **Khoảng cách camera là nguồn sai lớn nhất.** Cầm ở 25 hoặc 35 cm thay vì 30 cm → số gam lệch khoảng ±30%.
   Chưa đo được người dùng thật cầm máy ổn định đến đâu.
2. **16/25 món không có dữ liệu cân**, nên g/cm² chỉ là ước đoán (đã gắn cờ). Trứng ốp la bị đoán quá cao.
3. **Món nhỏ hay bị sót** (chỉ tìm được 17% món chiếm dưới 5% ảnh); gà và thịt đỏ vẫn hay bị nhầm.
4. **Chỉ có món kiểu Mỹ**, không có món Việt. Kiểm tra trên điện thoại mới có 1 người, 1 máy.
5. Giấy phép: Ultralytics YOLO (AGPL-3.0) và dữ liệu VFN chỉ cho phép dùng trong **nghiên cứu / đồ án**.

**Hướng phát triển nếu có thêm thời gian:** chụp và cân thêm món (nhất là món Việt) để học g/cm² cho mọi món; đo
khoảng cách bằng AR của điện thoại (ARCore / ARKit); thêm đèn báo điện thoại đã nằm phẳng trên màn hình chụp.
