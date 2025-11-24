# FastLabel OCR CLI (EasyOCR)

Converts a table image to CSV using **EasyOCR**. No VLMs are used. Requirements are pinned in `requirements.txt`.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python main.py /path/to/image.png output.csv --langs ja en --rotate 90
```

- The sample image lives at `/Users/huw/Documents/FastLabel/fastlabel-ocr-cli/OneDrive_1_13-11-2025/FastLabel_ワークサンプルテスト資料.png`.
- The provided preprocess step includes denoising, CLAHE, upscaling, light sharpening, and auto row thresholding when `--row-thresh 0`.
- Use `--gpu` if a GPU is available; otherwise the script will run on CPU.

### Recommended command (best run in this repo)
```
python main.py "/Users/huw/Documents/FastLabel/fastlabel-ocr-cli/OneDrive_1_13-11-2025/FastLabel_ワークサンプルテスト資料.png" output.csv \
  --langs ja en \
  --rotate 87 \
  --min-conf 0.35 \
  --row-thresh 0 \
  --col-thresh 70 \
  --max-cols 7 \
  --scale 2.0
```

- Outputs a debug image at `debug_preprocessed.png` for quick inspection.
- If columns merge/split, adjust `--col-thresh` (higher merges, lower splits). If cells are too noisy, raise `--min-conf`; if too empty, lower it slightly.
