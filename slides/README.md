# Slide báo cáo (local)

Thư mục này bị ignore cục bộ bởi `.git/info/exclude`; không đưa lên Git.

## Cấu trúc

Bám theo báo cáo, chia 3 người theo 3 RQ:

- **Minh:** mở đầu + RQ1 (kiến trúc).
- **Cường:** RQ2 (augmentation & class weighting).
- **Duy:** RQ3 (tổng quát hóa) + tổng hợp/kết luận.

Mỗi RQ có slide phân đoạn, rồi thiết kế → kết quả → kết luận.
Câu hỏi RQ giữ nguyên như trong báo cáo.

## Build

```bash
cd slides
latexmk main.tex
```

PDF: `slides/build/main.pdf`.

Nếu không có latexmk:

```bash
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
cd build
biber main
cd ..
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

Lưu ý: bản hiện tại **không dùng biblatex**, nên bỏ bước `biber` nếu build tay.

## Nội dung

- `main.tex`: 28 frame, theme Beamer mặc định, 16:9, XeLaTeX.
- `script.md`: lời thoại 20 phút, phân đoạn 3 người, Q&A dự phòng.
- `figures/`: hình từ báo cáo + `problem_examples.png`, `CUSTOM_CNN.png`.
- `scripts/make_problem_examples.py`: tạo figure minh họa cặp dễ nhầm.

## Ghi chú

- Ba slide phân đoạn trước RQ1, RQ2, RQ3.
- RQ1 có slide Grad-CAM để chỉ ra mô hình thường sai ở đâu.
- RQ3 có slide Grad-CAM minh họa cơ chế domain shift.
- Slide demo Streamlit chưa đưa vào; có thể chèn trước phần tổng hợp khi có
  screenshot/video.