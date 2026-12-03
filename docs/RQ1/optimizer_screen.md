# RQ1 — Screening optimizer (validation-only)

Sinh bởi `scripts/summarize_optimizer_screen.py`.
Không đánh giá test; chỉ dùng để kiểm tra độ nhạy của kết luận RQ1.

| Model | Optimizer | LR | Val Macro-F1 | Δ vs AdamW | Best epoch | Duration (phút) |
|---|---|---:|---:|---:|---:|---:|
| Custom CNN | adamw | 0.001 | 0.8579 | +0.0000 | 30 | 15.6 |
| Custom CNN | rmsprop | 0.0003 | 0.8517 | -0.0061 | 29 | 15.6 |
| Custom CNN | sgd | 0.03 | 0.8513 | -0.0065 | 29 | 15.7 |
| Custom CNN | sgd | 0.01 | 0.8489 | -0.0090 | 28 | 15.4 |
| Custom CNN | rmsprop | 0.001 | 0.8459 | -0.0119 | 29 | 15.6 |
| MobileNetV3_small | rmsprop | 0.001 | 0.9034 | +0.0123 | 22 | 14.6 |
| MobileNetV3_small | sgd | 0.03 | 0.8966 | +0.0054 | 22 | 14.8 |
| MobileNetV3_small | adamw | 0.001 | 0.8912 | +0.0000 | 17 | 13.6 |
| MobileNetV3_small | sgd | 0.01 | 0.8892 | -0.0020 | 21 | 14.7 |
| MobileNetV3_small | rmsprop | 0.0003 | 0.8784 | -0.0128 | 29 | 14.9 |

## Nhận xét

- **Custom CNN**: spread 0.0119; tốt nhất là adamw lr=0.001 (0.8579), Δ so với AdamW +0.0000.
- **MobileNetV3_small**: spread 0.0250; tốt nhất là rmsprop lr=0.001 (0.9034), Δ so với AdamW +0.0123.

## Giới hạn

- 1 seed (42), 30 epoch; chỉ validation, không test.
- Không dùng kết quả này để chọn model cuối hay thay bảng RQ1.
- Nếu optimizer khác biệt >0.01, chỉ ghi nhận độ nhạy; muốn đổi protocol phải chạy lại final và công bố test reuse.

