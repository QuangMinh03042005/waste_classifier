# Kết quả RQ3

Sinh tự động bởi `scripts/analyze_rq3.py` từ artifact của các run `completed`; test chỉ được đánh giá một lần mỗi run.

Tiêu chí: pooled cao hơn single-source ≥ 0.02 Macro-F1 trên **cả hai** nguồn test ngoài miền.

## Tổng hợp

| Protocol | Train | Test | n_seeds | n_test | Macro-F1 (mean ± std) | CI95 (±) | Accuracy | Balanced acc | Val Macro-F1 (in-domain) | Gap val−test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mix: TrashNet 25% | realwaste+trashnet | realwaste | 5 | 463 | 0.9013 ± 0.0089 | 0.0111 | 0.9041 | 0.9012 | 0.8547 | -0.0466 |
| Pooled (TrashNet 100%) | pooled | realwaste | 5 | 463 | 0.8992 ± 0.0037 | 0.0045 | 0.9015 | 0.8999 | 0.8948 | -0.0044 |
| Mix: TrashNet 50% | realwaste+trashnet | realwaste | 5 | 463 | 0.8948 ± 0.0072 | 0.0090 | 0.8972 | 0.8938 | 0.8748 | -0.0201 |
| Mix: TrashNet 75% | realwaste+trashnet | realwaste | 5 | 463 | 0.8928 ± 0.0060 | 0.0074 | 0.8968 | 0.8908 | 0.8841 | -0.0087 |
| Mix: TrashNet 0% | realwaste | realwaste | 5 | 463 | 0.8506 ± 0.0492 | 0.0611 | 0.8514 | 0.8451 | 0.6649 | -0.1858 |
| TrashNet → RealWaste | trashnet | realwaste | 5 | 3092 | 0.4694 ± 0.0154 | 0.0191 | 0.5173 | 0.4924 | 0.9120 | 0.4426 |
| Pooled (TrashNet 100%) | pooled | trashnet | 5 | 360 | 0.8869 ± 0.0081 | 0.0100 | 0.8889 | 0.8850 | 0.8948 | 0.0078 |
| Mix: TrashNet 75% | realwaste+trashnet | trashnet | 5 | 360 | 0.8692 ± 0.0172 | 0.0214 | 0.8706 | 0.8650 | 0.8841 | 0.0149 |
| Mix: TrashNet 50% | realwaste+trashnet | trashnet | 5 | 360 | 0.8485 ± 0.0108 | 0.0134 | 0.8500 | 0.8453 | 0.8748 | 0.0263 |
| Mix: TrashNet 25% | realwaste+trashnet | trashnet | 5 | 360 | 0.8009 ± 0.0252 | 0.0312 | 0.8067 | 0.7985 | 0.8547 | 0.0538 |
| Mix: TrashNet 0% | realwaste | trashnet | 5 | 360 | 0.4032 ± 0.0474 | 0.0588 | 0.4100 | 0.4265 | 0.6649 | 0.2616 |
| RealWaste → TrashNet | realwaste | trashnet | 5 | 2390 | 0.2971 ± 0.0432 | 0.0537 | 0.3078 | 0.3297 | 0.8996 | 0.6025 |
| Pooled (TrashNet 100%) | pooled | all | 5 | 823 | 0.8945 ± 0.0059 | 0.0073 | 0.8960 | 0.8944 | 0.8948 | 0.0003 |
| Mix: TrashNet 75% | realwaste+trashnet | all | 5 | 823 | 0.8838 ± 0.0080 | 0.0099 | 0.8853 | 0.8824 | 0.8841 | 0.0003 |
| Mix: TrashNet 50% | realwaste+trashnet | all | 5 | 823 | 0.8752 ± 0.0069 | 0.0086 | 0.8765 | 0.8749 | 0.8748 | -0.0005 |
| Mix: TrashNet 25% | realwaste+trashnet | all | 5 | 823 | 0.8590 ± 0.0124 | 0.0154 | 0.8615 | 0.8595 | 0.8547 | -0.0043 |
| Mix: TrashNet 0% | realwaste | all | 5 | 823 | 0.6579 ± 0.0115 | 0.0142 | 0.6583 | 0.6603 | 0.6649 | 0.0069 |

## Môi trường và thời gian

| Protocol | n run | GPU | Torch | CUDA | Phút/run | Params |
| --- | --- | --- | --- | --- | --- | --- |
| RealWaste → TrashNet | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 2.7 | 1,522,981 |
| TrashNet → RealWaste | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 2.3 | 1,522,981 |
| Pooled (TrashNet 100%) | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 5.0 | 1,522,981 |
| Mix: TrashNet 0% | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 2.0 | 1,522,981 |
| Mix: TrashNet 25% | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 3.7 | 1,522,981 |
| Mix: TrashNet 50% | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 3.8 | 1,522,981 |
| Mix: TrashNet 75% | 5 | NVIDIA GeForce RTX 5070 | 2.15.0+cu132 | 13.2 | 3.9 | 1,522,981 |

## Lưu ý phương pháp

- **Single-source:** test là **toàn bộ** nguồn còn lại (TrashNet 2.390 hoặc RealWaste 3.092) — mô hình chưa từng thấy nguồn đó, nên đây là test ngoài miền thuần.
- **Pooled (100%) và các mức mix:** test là phần held-out của split v1 theo từng nguồn (TrashNet 360, RealWaste 463) — nguồn đó đã xuất hiện trong train ở mức tương ứng.
- So sánh công bằng dùng cách chấm single-source **trên cùng held-out test** (mục dưới): chỉ lọc predictions đã có, không đánh giá lại test.
- CI95 tính theo phân phối t với số seed thực tế của từng arm (3 cho mix-ratio, 5 cho 3 protocol chính) nên vẫn khá rộng. Hiệu số nhỏ hơn CI (ví dụ giữa các mức mix gần nhau) **không** nên đọc là khác biệt thực.
- Có nhiều biến thể × nhiều chỉ số nhưng không hiệu chỉnh multiple comparisons; các so sánh ngoài tiêu chí đăng ký chỉ mang tính exploratory.

## Pooled so với single-source

| Test source | Single-source | Single (mean ± std) | Pooled (mean ± std) | Delta | Đạt ≥ 0.02 |
| --- | --- | --- | --- | --- | --- |
| realwaste | TrashNet → RealWaste | 0.4694 ± 0.0154 | 0.8992 ± 0.0037 | 0.4298 | có |
| trashnet | RealWaste → TrashNet | 0.2971 ± 0.0432 | 0.8869 ± 0.0081 | 0.5898 | có |

### Trên cùng held-out test

| Test source | Single (held-out, mean ± std) | Pooled (mean ± std) | Delta held-out |
| --- | --- | --- | --- |
| realwaste | 0.4672 ± 0.0252 | 0.8992 ± 0.0037 | 0.4320 |
| trashnet | 0.3190 ± 0.0392 | 0.8869 ± 0.0081 | 0.5679 |

### Delta ghép cặp theo seed

Cùng seed nên khử được phần lớn phương sai giữa seed; dùng để kiểm tra delta có lớn hơn nhiễu hay không (n nhỏ, không báo p-value).

| Test source | n cặp | Delta trung bình | SD | CI95 (±) | Delta từng seed |
| --- | --- | --- | --- | --- | --- |
| realwaste | 5 | 0.4320 | 0.0283 | 0.0352 | 123: +0.421, 2024: +0.434, 3407: +0.431, 42: +0.398, 7: +0.476 |
| trashnet | 5 | 0.5679 | 0.0383 | 0.0476 | 123: +0.589, 2024: +0.593, 3407: +0.511, 42: +0.546, 7: +0.601 |

**Kết luận:** đạt tiêu chí đã đăng ký (delta ≥ 0.02) trên cả hai nguồn. Delta trên cùng held-out test xác nhận kết luận không phải do khác kích thước test set.

## Tỉ lệ dữ liệu nguồn thứ hai (mix-ratio)

RealWaste giữ 100% train; cột là tỉ lệ group TrashNet train được thêm vào.

| TrashNet % | Macro-F1 realwaste | Macro-F1 trashnet |
| --- | --- | --- |
| 0 | 0.8506 ± 0.0492 | 0.4032 ± 0.0474 |
| 25 | 0.9013 ± 0.0089 | 0.8009 ± 0.0252 |
| 50 | 0.8948 ± 0.0072 | 0.8485 ± 0.0108 |
| 75 | 0.8928 ± 0.0060 | 0.8692 ± 0.0172 |
| 100 | 0.8992 ± 0.0037 | 0.8869 ± 0.0081 |

- Tăng 0% → 25%: **+0.3977** Macro-F1 trên TrashNet (tiêu chí ≥ +0.05).
- Mức 50%: **0.8485** trên TrashNet (tiêu chí ≥ 0.80).
- RealWaste thay đổi khi lên 50%: **+0.0442** (tiêu chí: không giảm quá 0.03).
- Tiêu chí plan: **đạt**.
- So 50% với 75%: chênh **+0.0207**, CI95 của hiệu số ±0.0253 ⇒ **không kết luận được**.

**Lưu ý:** val dùng cả hai nguồn ở mọi mức tỉ lệ. Với mức 0%, val TrashNet là ngoài miền nên epoch được chọn có thể chưa tối ưu cho RealWaste; đọc kèm cột Val Macro-F1 và Gap val−test trong bảng tổng hợp.

## Per-class F1 trên test

| label | test_source | cardboard | glass | metal | paper | plastic |
| --- | --- | --- | --- | --- | --- | --- |
| Mix: TrashNet 0% | all | 0.5335 | 0.6357 | 0.7313 | 0.6923 | 0.6969 |
| Mix: TrashNet 0% | realwaste | 0.8284 | 0.8404 | 0.8530 | 0.8898 | 0.8417 |
| Mix: TrashNet 0% | trashnet | 0.3720 | 0.4228 | 0.4921 | 0.4489 | 0.2804 |
| Mix: TrashNet 25% | all | 0.8616 | 0.8251 | 0.8476 | 0.8803 | 0.8806 |
| Mix: TrashNet 25% | realwaste | 0.8643 | 0.9253 | 0.9060 | 0.8914 | 0.9197 |
| Mix: TrashNet 25% | trashnet | 0.8583 | 0.7454 | 0.7232 | 0.8711 | 0.8066 |
| Mix: TrashNet 50% | all | 0.8799 | 0.8511 | 0.8659 | 0.8917 | 0.8876 |
| Mix: TrashNet 50% | realwaste | 0.8556 | 0.9151 | 0.8957 | 0.8971 | 0.9106 |
| Mix: TrashNet 50% | trashnet | 0.9069 | 0.7992 | 0.8050 | 0.8874 | 0.8440 |
| Mix: TrashNet 75% | all | 0.8730 | 0.8809 | 0.8760 | 0.8887 | 0.9003 |
| Mix: TrashNet 75% | realwaste | 0.8433 | 0.9244 | 0.8946 | 0.8806 | 0.9212 |
| Mix: TrashNet 75% | trashnet | 0.9057 | 0.8463 | 0.8377 | 0.8957 | 0.8605 |
| Pooled (TrashNet 100%) | all | 0.8875 | 0.8819 | 0.8827 | 0.9101 | 0.9101 |
| Pooled (TrashNet 100%) | realwaste | 0.8667 | 0.9172 | 0.8957 | 0.8976 | 0.9186 |
| Pooled (TrashNet 100%) | trashnet | 0.9103 | 0.8529 | 0.8565 | 0.9210 | 0.8941 |
| RealWaste → TrashNet | trashnet | 0.3140 | 0.2188 | 0.3962 | 0.3256 | 0.2310 |
| TrashNet → RealWaste | realwaste | 0.2977 | 0.3493 | 0.6134 | 0.5588 | 0.5279 |

## Cặp nhầm phổ biến

Cộng dồn toàn bộ seed của từng arm; tỉ lệ tính trên số ảnh thật của lớp đó.

| Protocol | Test | Nhãn thật → đoán | Số ảnh | Tỉ lệ trên lớp thật |
| --- | --- | --- | --- | --- |
| RealWaste → TrashNet | trashnet | paper → cardboard | 2144 | 0.7220 |
| RealWaste → TrashNet | trashnet | plastic → cardboard | 1421 | 0.5900 |
| RealWaste → TrashNet | trashnet | glass → cardboard | 1275 | 0.5090 |
| TrashNet → RealWaste | realwaste | cardboard → paper | 1269 | 0.5510 |
| TrashNet → RealWaste | realwaste | plastic → paper | 995 | 0.2160 |
| TrashNet → RealWaste | realwaste | plastic → metal | 921 | 0.2000 |
| Pooled (TrashNet 100%) | realwaste | cardboard → paper | 37 | 0.1070 |
| Pooled (TrashNet 100%) | realwaste | metal → plastic | 34 | 0.0580 |
| Pooled (TrashNet 100%) | realwaste | plastic → metal | 33 | 0.0480 |
| Pooled (TrashNet 100%) | trashnet | metal → glass | 34 | 0.1100 |
| Pooled (TrashNet 100%) | trashnet | glass → plastic | 26 | 0.0690 |
| Pooled (TrashNet 100%) | trashnet | cardboard → paper | 23 | 0.0750 |
| Mix: TrashNet 0% | realwaste | plastic → metal | 81 | 0.1170 |
| Mix: TrashNet 0% | realwaste | glass → plastic | 50 | 0.1590 |
| Mix: TrashNet 0% | realwaste | metal → plastic | 41 | 0.0690 |
| Mix: TrashNet 0% | trashnet | paper → cardboard | 270 | 0.6070 |
| Mix: TrashNet 0% | trashnet | plastic → cardboard | 160 | 0.4380 |
| Mix: TrashNet 0% | trashnet | glass → cardboard | 122 | 0.3250 |
| Mix: TrashNet 25% | realwaste | metal → plastic | 43 | 0.0730 |
| Mix: TrashNet 25% | realwaste | cardboard → paper | 35 | 0.1010 |
| Mix: TrashNet 25% | realwaste | paper → cardboard | 22 | 0.0590 |
| Mix: TrashNet 25% | trashnet | metal → glass | 58 | 0.1870 |
| Mix: TrashNet 25% | trashnet | glass → plastic | 47 | 0.1250 |
| Mix: TrashNet 25% | trashnet | plastic → glass | 43 | 0.1180 |
| Mix: TrashNet 50% | realwaste | cardboard → paper | 40 | 0.1160 |
| Mix: TrashNet 50% | realwaste | plastic → metal | 39 | 0.0570 |
| Mix: TrashNet 50% | realwaste | metal → plastic | 38 | 0.0640 |
| Mix: TrashNet 50% | trashnet | metal → glass | 38 | 0.1230 |
| Mix: TrashNet 50% | trashnet | glass → plastic | 35 | 0.0930 |
| Mix: TrashNet 50% | trashnet | plastic → glass | 35 | 0.0960 |
| Mix: TrashNet 75% | realwaste | cardboard → paper | 48 | 0.1390 |
| Mix: TrashNet 75% | realwaste | metal → plastic | 38 | 0.0640 |
| Mix: TrashNet 75% | realwaste | plastic → metal | 29 | 0.0420 |
| Mix: TrashNet 75% | trashnet | cardboard → paper | 33 | 0.1080 |
| Mix: TrashNet 75% | trashnet | metal → glass | 33 | 0.1060 |
| Mix: TrashNet 75% | trashnet | glass → plastic | 30 | 0.0800 |

## Sụp đổ dự đoán (domain shift)

Tỉ lệ nhãn dự đoán nhiều nhất trên test; tỉ lệ cao cho thấy mô hình dồn về một lớp khi đổi miền.

| Protocol | Test | Lớp dự đoán nhiều nhất | Tỉ lệ |
| --- | --- | --- | --- |
| RealWaste → TrashNet | trashnet | cardboard | 0.6040 |
| TrashNet → RealWaste | realwaste | paper | 0.3290 |
| Pooled (TrashNet 100%) | realwaste | plastic | 0.2960 |
| Pooled (TrashNet 100%) | trashnet | paper | 0.2590 |
| Mix: TrashNet 0% | realwaste | plastic | 0.3000 |
| Mix: TrashNet 0% | trashnet | cardboard | 0.4890 |
| Mix: TrashNet 25% | realwaste | plastic | 0.3050 |
| Mix: TrashNet 25% | trashnet | paper | 0.2730 |
| Mix: TrashNet 50% | realwaste | plastic | 0.2980 |
| Mix: TrashNet 50% | trashnet | paper | 0.2700 |
| Mix: TrashNet 75% | realwaste | plastic | 0.3040 |
| Mix: TrashNet 75% | trashnet | paper | 0.2740 |

## Hình

- `test_macro_f1.png`
- `dose_response.png`
- `learning_curves_mix.png`
- `learning_curves_cross.png`
- `confusion_matrices.png`

