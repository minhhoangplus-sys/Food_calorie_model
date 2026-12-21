# Giai đoạn 3 — Các vấn đề còn mở (cho cả nhóm) — cập nhật 2026-12-19

Mục đích: giải thích ngắn gọn **hiện tại app sai ở đâu khi dùng ảnh điện thoại thật**, để mọi người cùng tìm cách
giải. Số liệu đầy đủ (tiếng Anh): `reports/phase3_real_photos.md`. Script: `experiments/phase3/`. Bảng kết quả:
`reports/phase3/`.

> Nhắc lại cách app tính gam: **gam = diện tích món (cm²) × gam trên mỗi cm² của món đó**.
> Diện tích cm² cần biết **camera cách đĩa bao xa** (khoảng cách) và **ống kính** (tiêu cự).

## 1. Đã làm xong (đã commit `3cbcb5f` trên nhánh `tuan-branch`)

| Việc | Kết quả |
|---|---|
| **Đọc ống kính từ file ảnh** (EXIF) + sửa lỗi ảnh dọc | Ảnh điện thoại thật (Redmi 14C, 33 ảnh): sai số gam **100% → 31%** |
| **Cờ "độ tin cậy thấp"** (YOLO < 0.6 → "vui lòng xác nhận tên món") | Bắt được 58% hộp sai tên món (VFN val 536 ảnh), hỏi lại 14% hộp đúng |
| Thẻ ngân hàng làm thước trong app | Đã thử, **quyết định không làm** (người dùng không cần để thẻ) |

## 2. Vấn đề lớn nhất: app không biết camera cách đĩa bao xa

| Nguồn ảnh | Khoảng cách thật | Depth Anything đoán | Tỉ lệ (app đang chia cho **2.3**) |
|---|---|---|---|
| Nutrition5k (camera phòng lab) | 36 cm | ~83 cm | 2.3 |
| Redmi 14C (ảnh bạn gửi) | 30 cm | ~97 cm | 3.2 |
| Samsung S22, pizza trên đĩa | 35 cm | ~122 cm | 3.4 |
| Samsung S22, bông cải / bơ trên tấm đen | 28–29 cm | ~150 cm | 5.0–5.5 |

- Depth Anything gần như **luôn đoán ~1 m**, dù camera ở 28 hay 36 cm. Nó phản ứng theo **cảnh** (nền đen, đĩa trắng),
  không theo khoảng cách thật → **không thể sửa bằng một con số chia**, kể cả làm bảng riêng cho từng điện thoại.
- Đã thử **Apple Depth Pro** (mô hình mới hơn, 1.9 GB): **còn tệ hơn** (sai 1.7–4×) và rất chậm trên CPU → bỏ.
- Thử **giả định cố định 30 cm**: sai chỉ 1–9% trên cả hai điện thoại → tốt nhất hiện có, nhưng người dùng thật sẽ cầm
  máy ở độ cao khác nhau.

## 3. Vấn đề thứ hai: "gam trên mỗi cm²" quá thấp (~2 lần)

Khi dùng **đúng** khoảng cách (đo bằng thẻ), gam ra **thấp hơn thật khoảng 2 lần** (sai 58%):

| Món | Gam/cm² app đang dùng (học từ Nutrition5k) | Gam/cm² cần (ảnh thật) |
|---|---|---|
| cơm trắng | 0.432 | ~1.2 |
| bông cải | 0.477 | ~1.18 |
| khoai tây chiên | 0.32 | ~0.68 |

App hiện ra **31%** chỉ vì **hai lỗi triệt tiêu nhau một cách may mắn**: Depth Anything đoán xa quá (diện tích ×1.9)
và gam/cm² thấp quá (÷2). Đổi điện thoại / đổi cảnh là hết may.

→ **Phải sửa cả hai cùng lúc**: chỉ sửa khoảng cách → gam thấp 2×; chỉ sửa gam/cm² → gam cao 2×.

Lý do có thể (chưa kiểm chứng): đồ ăn ở Nutrition5k trải mỏng, ở nhà thì vun cao; ảnh Nutrition5k nhỏ (640×480) nên
viền MobileSAM hơi to → gam/cm² học được bị thấp.

### Cập nhật 2026-12-20 — đã tìm ra nguyên nhân chính và đã sửa

Một bạn trong nhóm phát hiện: **số ống kính của camera Nutrition5k bị sai**. Code dùng góc nhìn 69.4° — đó là
thông số cho khung **16:9**. Ảnh Nutrition5k là 640×480 (4:3), bị cắt hai bên, nên góc nhìn thật chỉ **~55°**
(tiêu cự ~616 px chứ không phải 462 px). Kiểm tra lại: cái bát tròn trong ảnh Nutrition5k đo được 263 × 262 px → tròn
thật, đúng là ảnh bị cắt chứ không bị bóp méo.

Hậu quả: diện tích mọi món trên Nutrition5k bị tính **to gấp 1.78 lần** → gam/cm² học được **nhỏ đi 1.78 lần**.
Trên Nutrition5k không lộ ra vì lúc học và lúc chấm dùng cùng một số sai.

Đã sửa (học lại trên đúng 249 đĩa train, file mới `data/area_calibration_25_clean_lensfix.json`, file cũ giữ nguyên):

| Kiểm tra | Kết quả |
|---|---|
| 270 đĩa train Nutrition5k | gam không đổi (lệch tối đa 0.16%) |
| 33 ảnh của bạn, khoảng cách thật (thẻ) | sai 58% → **34%** |
| 33 ảnh, cố định 30 cm | sai 58% → **36%** |
| 33 ảnh, Depth Anything (app hiện tại) | sai 31% → **86%** (hết may mắn triệt tiêu) |

Còn lại: cơm và bông cải vẫn thấp ~30%, **trứng ốp la cao gấp đôi** (+128%, món mỏng). → Gam/cm² mới **không được
dùng chung với Depth Anything**; nó hợp với khoảng cách cố định hoặc khoảng cách thật. **Quyết định 2026-12-21:** app mặc định
chuyển sang **khoảng cách cố định 30 cm** + gam/cm² mới (sai 36% trên 33 ảnh). Depth Anything vẫn giữ làm tùy chọn
trong config nhưng không chạy nữa. ICT cần thêm hướng dẫn "giữ máy cách đĩa ~30 cm, chụp thẳng từ trên xuống"
(xem `docs/guides/ict_output_fields_vi.md` mục 8).

## 4. Các vấn đề khác

1. Cờ "khoảng cách lạ (18–75 cm)" sẽ **vô dụng** nếu dùng khoảng cách cố định → cần cờ khác (ví dụ: điện thoại bị nghiêng).
2. YOLO trên ảnh thật: bỏ sót cà rốt / pizza ở 3 ảnh, gọi cà rốt là `red_meat`, gọi thẻ ngân hàng là đồ ăn (giờ đã bị cờ
   0.6 bắt). Khoảng 4/10 hộp sai có độ tin cậy cao nên không bắt được.
3. Trứng chiên ra nặng hơn thật (+29% kể cả đúng khoảng cách).
4. Dữ liệu thật còn ít: 7 phần ăn (1 điện thoại); SimpleFood45 chụp nghiêng, từng miếng lẻ; FPB chỉ 3–8 phần mỗi món và
   **cơm, gà gần như không có bảng caro** (cơm 2/24 ảnh, gà 0/8).
5. Nhánh `huuminh-branch` (notebook Colab) đang dùng pipeline **Giai đoạn 1** (chưa có Giai đoạn 2, 3) → nên merge
   `tuan-branch` trước khi demo.

## 5. Mọi người có thể giúp gì

| Việc | Ai phù hợp | Cần gì |
|---|---|---|
| **A. Chụp vài bữa ăn thật có cân** (5–10 bữa, có thẻ ngân hàng cạnh đĩa, chụp thẳng từ trên xuống, 1×, gửi file gốc qua Google Drive) | bất kỳ ai có cân bếp | Đây là dữ liệu quý nhất, nhất là **cơm** và **thịt / gà** |
| **B. Đo xem người dùng cầm máy cao bao nhiêu** khi được dặn "tì khuỷu tay lên bàn, cầm máy thẳng xuống" (3–5 người, 1 ảnh mỗi người, có thẻ) | ai cũng làm được | Để biết khoảng cách cố định 30 cm có hợp lý không |
| **C. Giao diện ICT**: dòng hướng dẫn trên màn hình chụp + đèn "máy đang thẳng" (cảm biến nghiêng của trình duyệt) | nhóm ICT | Giúp khoảng cách cố định đúng hơn |
| **D. Tìm ý tưởng khác để biết khoảng cách** từ một ảnh (AR, mô hình độ sâu khác, ...) | ai thích nghiên cứu | Xem mục "options considered" trong `reports/phase3_real_photos.md` |
| **E. Kiểm tra lại gam/cm²** bằng FPB (ảnh từ trên xuống, có bảng caro) | nhóm DS (đang làm) | `data/fpb/` |

Quy tắc nhóm vẫn giữ: không chỉnh / chấm thử trên **49 đĩa test Nutrition5k** và **VFN test** cho tới bước cuối
(Giai đoạn 4 / Bước 6). Mọi thay đổi phương pháp phải làm **trước** bước đó.
