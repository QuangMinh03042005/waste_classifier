# Báo cáo cuối kỳ

Báo cáo môn Học sâu (858048) — Nhóm 4.

## Nội dung

- `main.tex`: entrypoint.
- `chapters/`: các chương.
- `appendices/`: phụ lục.
- `figures/`: hình.
- `tables/`: bảng RQ2.
- `references.bib`: tài liệu tham khảo.
- `main.pdf`: bản PDF đã build.

## Build

```bash
cd report
latexmk main.tex
```

PDF: `report/build/main.pdf`.

Nếu không có latexmk:

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
cd build
biber main
cd ..
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```