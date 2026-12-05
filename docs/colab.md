# Chạy trên Google Colab

Local dùng cho EDA, phân tích, test — và có thể train nếu có GPU NVIDIA
(xem [gpu_local.md](gpu_local.md)). Training trên Colab (GPU free) để tiết kiệm
thời gian. Code giống nhau; chỉ khác đường dẫn, cấu hình qua biến môi trường.

## Sơ đồ

```text
LOCAL                                    COLAB
D:\workspace\waste_classifier            /content/waste_classifier     (clone repo)
├── data/raw/                            /content/data/raw/            (giải nén bundle)
├── data/splits/  (commit git)           data/splits/                  (từ git)
└── experiments/  (copy về)              /content/drive/.../experiments (ghi trực tiếp)

GOOGLE DRIVE: MyDrive/waste_classifier/
├── data/waste_raw_v1.zip
└── experiments/rqX/<run_id>/
```

## 1. Tạo bundle dữ liệu (local, một lần)

```bash
uv run python scripts/make_data_bundle.py
```

Kết quả:

```text
dist/waste_raw_v1.zip
dist/waste_raw_v1.zip.sha256
```

Upload cả hai file lên `MyDrive/waste_classifier/data/`.

Bundle giữ tiền tố `raw/`, nên giải nén vào `/content/data` sẽ tạo
`/content/data/raw/realwaste/...` và `/content/data/raw/trashnet/...`.

## 2. Chuẩn bị Colab

Mở `notebooks/colab_setup.ipynb`, chọn Runtime → GPU (T4), chạy lần lượt:

1. Mount Drive.
2. Chọn branch RQ ở form `BRANCH` (mặc định `main`) rồi clone/pull repo.
3. Cài `uv` + `requirements-colab.txt`.
4. Giải nén bundle vào `/content/data`.
5. Kiểm tra GPU và số lượng ảnh.

Notebook đặt các biến môi trường:

```python
WASTE_DATA_ROOT=/content/data
WASTE_EXPERIMENTS_ROOT=/content/drive/MyDrive/waste_classifier/experiments
```

Mọi entrypoint đọc các biến này qua `src/utils/paths.py`, không cần sửa code.

## 3. Chạy training

```bash
python -m research.rqX.train --config configs/rqX/<config>.yaml --plan plans/rqX/<plan>.yaml
```

Kết quả ghi trực tiếp vào Drive (cách cũ; với RQ2 nên dùng local + backup bên dưới):

```text
/content/drive/MyDrive/waste_classifier/experiments/rqX/<exp_id>_s<seed>/
├── config.yaml
├── environment.json
├── metrics.json
├── checkpoints/
└── logs/
```

Khuyến nghị cho RQ2 (tránh DriveFS tạo thư mục trùng khi ghi checkpoint):

```bash
# 1) Train trên local disk của Colab
python scripts/run_batch.py \
  --configs configs/rq2/<config>.yaml \
  --plan plans/rq2/augmentation_ablation.yaml \
  --seeds 42 123 2024 \
  --experiments-root /content/experiments_rq2

# 2) Bật block backup trong config (xem docs/training.md):
#    destination: /content/experiments_backup/rq2_safe
```

- Chỉ copy kết quả sang Drive sau khi run xong (hoặc để backup định kỳ tự copy từng
  snapshot có checksum); không ghi `last.pt` trực tiếp vào DriveFS.
- Không dùng cell `mv`/`rm`/đổi tên `experiments/rq2` khi training đang chạy.
- Khôi phục sau khi Colab ngắt: `verify_snapshot()` rồi `restore_snapshot()` vào
  `/content/experiments_rq2/rq2/<run_id>`, sau đó chạy lại với `--resume`.

## 4. Lấy kết quả về local

Copy thư mục `experiments/rqX/<run_id>` từ Drive về `experiments/rqX/` trong repo
rồi chạy notebook phân tích. Không commit `experiments/`.

## 5. Lưu ý

- **Torch:** Colab dùng torch/torchvision có sẵn (CUDA phù hợp GPU). Không chạy
  `uv sync` trên Colab vì torch 2.15.0 Linux kéo CUDA 13.2, có thể không tương thích T4.
  Trên GPU local Windows thì ngược lại: `uv sync` lấy đúng bản CUDA
  ([docs/gpu_local.md](gpu_local.md)).
- **Version:** `environment.json` ghi torch/CUDA/GPU thực tế của mỗi run. Báo cáo phải
  nêu rõ training chạy trên Colab, không phải môi trường local.
- **Session:** Colab free giới hạn ~12 giờ và tự ngắt khi idle. Checkpoint mỗi epoch và
  dùng `--resume` khi cần chạy tiếp.
- **Drive I/O:** chỉ đọc một file bundle lớn từ Drive; không đọc trực tiếp hàng nghìn
  ảnh nhỏ từ Drive.
- **Split:** `data/splits/**.csv` được commit vào git để local và Colab dùng đúng một
  split, tránh lệch kết quả.
- **Branch:** chọn branch RQ trong form `BRANCH` của notebook. Branch chưa merge thì
  chọn `feature/...`; sau khi merge dùng `main`. Kết quả luôn gắn với commit hash trong
  `environment.json`, không chỉ tên branch.
- **Dữ liệu:** không commit dataset; Drive để chế độ private.

## 6. Tải kết quả về local

Bước này **chỉ dùng trên Colab**. Local chỉ cần thư mục `experiments/`, không tạo zip.

Sau khi chạy xong một batch, gom tất cả run vào một zip:

```bash
python scripts/export_experiments.py \
  --rq rq1 \
  --output "$WASTE_EXPERIMENTS_ROOT/exports/waste_experiments_rq1.zip"
```

Hoặc để script tự tải qua trình duyệt Colab:

```python
!python scripts/export_experiments.py --rq rq1 --download
```

Mặc định chỉ gồm `checkpoints/best.pt`; dùng `--checkpoints all` nếu cần cả `last.pt` để resume.

Giải nén tại repo root:

```bash
unzip waste_experiments_rq1.zip -d /path/to/waste_classifier
```

Dữ liệu vào đúng `experiments/rq1/...`. Manifest chi tiết nằm ở
`experiments/_export/manifest.json`.

Khi chạy batch dài, dùng `scripts/run_batch.py --export` để tự skip/resume và tạo zip cuối batch.
