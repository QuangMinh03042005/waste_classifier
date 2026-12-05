# Lời thoại slide — 20 phút

Bám theo báo cáo, chia 3 người theo 3 RQ:

- **Minh:** mở đầu + RQ1 (kiến trúc).
- **Cường:** RQ2 (augmentation & class weighting).
- **Duy:** RQ3 (tổng quát hóa) + tổng hợp/kết luận.

Mỗi RQ có slide phân đoạn, rồi thiết kế → kết quả → kết luận.

| Slide | Thời lượng | Người nói |
|---|---|---|
| 1. Bìa | 0:20 | Minh |
| 2. Bài toán | 0:50 | Minh |
| 3. Ba RQ & phân công | 0:40 | Minh |
| 4. Dữ liệu | 0:40 | Minh |
| 5. Phương pháp | 0:40 | Minh |
| 6. Phân đoạn RQ1 | 0:10 | Minh |
| 7. RQ1 thiết kế | 0:35 | Minh |
| 8. Custom CNN | 0:50 | Minh |
| 9. MobileNet | 0:40 | Minh |
| 10. RQ1 kết quả | 1:00 | Minh |
| 11. External GD | 0:40 | Minh |
| 12. RQ1 Grad-CAM | 0:45 | Minh |
| 13. RQ1 kết luận | 0:35 | Minh |
| 14. Phân đoạn RQ2 | 0:10 | Cường |
| 15. RQ2 thiết kế | 0:35 | Cường |
| 16. RQ2 kết quả | 1:00 | Cường |
| 17. RQ2 per-class | 1:00 | Cường |
| 18. RQ2 kết luận | 0:45 | Cường |
| 19. Phân đoạn RQ3 | 0:10 | Duy |
| 20. RQ3 thiết kế | 0:35 | Duy |
| 21. RQ3 cross-dataset | 1:00 | Duy |
| 22. RQ3 mix-ratio | 0:50 | Duy |
| 23. RQ3 Grad-CAM | 0:45 | Duy |
| 24. RQ3 kết luận | 0:40 | Duy |
| 25. Tổng hợp 3 RQ | 0:50 | Duy |
| 26. Hạn chế | 0:40 | Duy |
| 27. Kết luận chung | 0:40 | Duy |
| 28. Cảm ơn | 0:10 | Cả nhóm |

---

## 1. Bìa (0:20)

Kính chào thầy cô và các bạn. Nhóm 4 trình bày báo cáo phân loại rác thải bằng CNN.
Bài gồm ba RQ: kiến trúc, augmentation/class weighting, và khả năng tổng quát hóa.

## 2. Bài toán (0:50)

Input là ảnh RGB 224×224×3; output là một trong 5 nhãn kèm độ tin cậy.
Ba khó khăn: cùng lớp nhưng ngoại hình khác; các lớp dễ nhầm như glass–plastic,
metal–plastic, cardboard–paper; và hai nguồn khác domain.
Lớp 864–1.403 ảnh, tỷ lệ 1,62; nhóm dùng Macro-F1 thay vì chỉ accuracy.

## 3. Ba RQ & phân công (0:40)

RQ1 do Minh phụ trách; RQ2 do Cường; RQ3 do Duy.
Câu hỏi giữ nguyên như trong báo cáo:
RQ1: Transfer learning với MobileNetV3_small có cải thiện Macro-F1 so với Custom CNN không?
RQ2: Data Augmentation và Class Weighting ảnh hưởng thế nào?
RQ3: Kết hợp nhiều nguồn có cải thiện tổng quát hóa không, và cần bao nhiêu dữ liệu nguồn thứ hai?
Ba RQ dùng chung split, metric và quy tắc test chỉ đánh giá một lần cuối.

## 4. Dữ liệu (0:40)

Sau khi lọc 5 lớp còn 5.482 ảnh: RealWaste 3.092, TrashNet 2.390.
Split v1 cố định 70/15/15, seed 42, gộp ảnh trùng pHash.
GD chỉ dùng external test, không tham gia train.

## 5. Phương pháp (0:40)

Pipeline: ảnh → split → transform → model → validation chọn epoch → test một lần.
Test không dùng chọn hyperparameter. RQ1 và RQ3 dùng 5 seed; RQ2 dùng 3 seed.
RQ1 đã tái sử dụng test sau khi chỉnh protocol; nhóm công bố ở phần hạn chế.

## 6. Phân đoạn RQ1 (0:10)

Chuyển sang RQ1: Transfer learning với MobileNetV3_small có cải thiện Macro-F1
so với Custom CNN không? Minh trình bày.

## 7. RQ1 thiết kế (0:35)

Ba nhánh: Custom CNN từ đầu, MobileNet pretrained ImageNet, MobileNet scratch.
Cùng input, cùng 50 epoch, patience 20, 5 seed.
Custom nhẹ tham số hơn nhưng nặng FLOPs hơn 46 lần.

## 8. Custom CNN (0:50)

Kiến trúc gồm stem và 4 stage, tổng 8 lớp conv, không residual.
Stem conv 3×3; các stage tăng kênh 32→64→128→256, MaxPool đưa 224→112→56→28→14.
Sau đó GAP, dropout 0,3, FC 5. Tổng 1,17M tham số, 5,17 GFLOPs.

## 9. MobileNet (0:40)

MobileNet dùng stem conv, 11 block bneck với depthwise separable, SE ở phần lớn block,
h-swish; head conv 1×1 và FC 576→1024→5.
Pretrained và scratch dùng cùng kiến trúc, chỉ khác khởi tạo.

## 10. RQ1 kết quả (1:00)

Pretrained 0,8945; Custom 0,8863; scratch 0,6734.
Pretrained hơn Custom +0,0082 và thắng 5/5 seed, nhưng vẫn dưới ngưỡng 0,02.
Scratch thấp hơn pretrained 0,2211.

## 11. External GD (0:40)

Trên GD, cả ba đều rơi mạnh. Pretrained vẫn cao nhất 0,5285 và rơi ít nhất 0,3660.
Custom còn 0,3718; scratch 0,2834.
Scratch rơi ít hơn Custom nhưng giá trị tuyệt đối thấp nhất, không thể coi là bền hơn.

## 12. RQ1 Grad-CAM (0:45)

Tỷ lệ lỗi test seed 42: Custom 11,30%; pretrained 9,72%; scratch 31,71%.
Custom và pretrained thường chú ý vào vật thể; scratch chú ý nền/viền.
Cặp nhầm phổ biến: metal–plastic, glass–plastic, cardboard–paper.
Lỗi không chỉ do thiếu đặc trưng vật liệu mà còn do bám bối cảnh.

## 13. RQ1 kết luận (0:35)

Kiến trúc không phải yếu tố quyết định. Cùng kiến trúc MobileNet, pretrained hơn
scratch 0,2211; Custom từ đầu chỉ kém pretrained 0,0082.
Pretrained dùng ít hơn 46 lần FLOPs và nhanh hơn khoảng 3 lần trên CPU.
Chuyển sang Cường với RQ2.

## 14. Phân đoạn RQ2 (0:10)

Chuyển sang RQ2: Data Augmentation và Class Weighting ảnh hưởng thế nào?
Cường trình bày.

## 15. RQ2 thiết kế (0:35)

Ba arm: Full có augmentation + class weighting; No-Aug bỏ augmentation;
No-CW bỏ class weighting. Mỗi arm chỉ khác một biến.
Cố định MobileNet pretrained, split v1, AdamW, 50 epoch, 3 seed.

## 16. RQ2 kết quả (1:00)

Full 0,9331; No-Aug 0,9037; No-CW 0,9263.
Bỏ augmentation giảm 0,0294, cả 3 seed đều giảm hơn 0,01 — đủ bằng chứng.
Bỏ class weighting giảm 0,0068, dương ở cả 3 seed nhưng chưa đạt ngưỡng 0,01.

## 17. RQ2 per-class (1:00)

Full hơn No-Aug rõ nhất ở cardboard và glass — các lớp ít mẫu hoặc dễ nhầm.
Full hơn No-CW ở glass +0,0241 và cardboard +0,0128, nhưng metal thấp hơn nhẹ.
Std theo seed lớn, n=3, nên đây chỉ là tín hiệu định hướng.

## 18. RQ2 kết luận (0:45)

Augmentation là thành phần nên giữ trong ngân sách 50 epoch.
Class weighting chỉ nên xem là tùy chọn, chưa đủ bằng chứng khuyến nghị bắt buộc.
Giả thuyết minority recall chưa xác nhận.
Chuyển sang Duy với RQ3.

## 19. Phân đoạn RQ3 (0:10)

Chuyển sang RQ3: Kết hợp nhiều nguồn có cải thiện tổng quát hóa không,
và cần bao nhiêu dữ liệu nguồn thứ hai? Duy trình bày.

## 20. RQ3 thiết kế (0:35)

Ba protocol: P1 RealWaste → TrashNet; P2 ngược lại; P3 pooled → held-out từng nguồn.
Thêm mix-ratio 0–75% TrashNet để đo cần bao nhiêu dữ liệu nguồn thứ hai.
5 seed, 35 run, 117,6 phút GPU.

## 21. RQ3 cross-dataset (1:00)

Đơn nguồn sụp ngoài miền: P1 chỉ 0,2971, P2 0,4694.
P1 có 60,4% ảnh TrashNet bị đoán cardboard; F1 glass 0,219, plastic 0,231.
P2 có 32,9% ảnh RealWaste bị đoán paper.
Pooled đạt 0,8992 và 0,8869. Mô hình học bối cảnh của nguồn huấn luyện,
không chỉ học vật liệu.

## 22. RQ3 mix-ratio (0:50)

0% TrashNet chỉ 0,4032. Thêm 25% lên 0,8009, tức +0,3977.
50% đạt 0,8485; 100% đạt 0,8869. RealWaste dao động 0,85–0,90.
Khoảng 25% nguồn thứ hai đã đạt phần lớn lợi ích; từ 50% trở đi bão hòa.

## 23. RQ3 Grad-CAM (0:45)

P1: băng dính bóng trên cardboard bị đoán glass.
P2: khay cardboard trên nền trắng bị đoán paper vì bám viền nền.
Mô hình đơn nguồn học bối cảnh của nguồn huấn luyện, không chỉ vật liệu.

## 24. RQ3 kết luận (0:40)

Pooled hơn đơn nguồn +0,4320 trên RealWaste và +0,5679 trên TrashNet;
cả 5 seed dương.
Cải thiện đến từ việc không còn phải chuyển miền, không phải adaptation tốt hơn.
25% nguồn thứ hai đã đạt 0,8009, phần lớn mức 0,8869 của pooled.

## 25. Tổng hợp 3 RQ (0:50)

RQ1: pretrained weights quan trọng hơn kiến trúc.
RQ2: giữ augmentation; class weighting chưa đủ bằng chứng.
RQ3: domain shift là rào cản chính; dữ liệu đa nguồn là giải pháp.
Thông điệp chung: dữ liệu/pretrained > kiến trúc; domain shift > mọi tinh chỉnh.

## 26. Hạn chế (0:40)

Test reuse ở RQ1; RQ2 n=3 chưa có CI95; domain shift mới thử một cặp nguồn;
CI cross-dataset còn rộng; optimizer protocol giữ cố định, không grid công bằng tuyệt đối.
Nhóm giữ nguyên mọi kết quả bất lợi, không chọn lọc.

## 27. Kết luận chung (0:40)

Ba điều mang về: kiến trúc không quyết định; augmentation có lợi còn class weighting
chưa đủ bằng chứng; domain shift là rào cản chính và trộn dữ liệu là cách hiệu quả nhất.
Hướng tiếp theo: domain adaptation, thêm nguồn, calibration/Grad-CAM cho demo.

## 28. Cảm ơn (0:10)

Cảm ơn thầy cô và các bạn. Nhóm sẵn sàng nhận câu hỏi.

---

## Q&A dự phòng

1. **Vì sao pretrained chỉ hơn Custom 0,0082?**
   Custom CNN từ đầu đã đủ mạnh trên 5.482 ảnh; pretrained giúp nhưng không tạo
   khoảng cách lớn. Ngưỡng đăng ký trước là 0,02 nên nhóm không kết luận vượt trội.

2. **Vì sao class weighting không cải thiện rõ?**
   Trọng số thực tế khá gần 1 (0,78–1,27), clip không kích hoạt; mất cân bằng lớp
   ở mức vừa phải. Với n=3, chênh 0,0068 nằm trong dao động seed.

3. **Vì sao P1 khó hơn P2?**
   TrashNet nền trắng, ít đa dạng; mô hình học nền và độ tương phản của RealWaste
   nên chuyển sang TrashNet lệch mạnh hơn. RealWaste đa dạng hơn nên P2 dễ hơn.

4. **Sao không dùng test để chọn epoch?**
   Để tránh leakage. Test chỉ đánh giá một lần cuối; mọi chọn lựa dùng validation.

5. **Sao không so sánh công bằng tuyệt đối giữa các optimizer?**
   Phạm vi báo cáo giữ cố định một protocol optimizer; grid công bằng tuyệt đối
   cần thêm thời gian và được ghi là hướng tiếp theo.

6. **Vì sao 5 seed mà CI vẫn rộng?**
   Phương sai cross-dataset lớn; tăng seed không làm CI hẹp tuyến tính.
   P1 std tăng từ 0,0270 lên 0,0432 khi lên 5 seed.

7. **Grad-CAM có phải bằng chứng định lượng không?**
   Không. Grad-CAM chỉ là bằng chứng định tính, dùng để minh họa cơ chế;
   kết luận chính dựa trên Macro-F1 và confusion matrix.