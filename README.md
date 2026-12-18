# RetinaCheck

**RetinaCheck** is a simple, single-page educational demo inspired by **"A foundation model for generalizable disease detection from retinal images"** (*RETFound*, Nature 2023).

It demonstrates the core idea of **pretraining without labels, then adapting with very few labels** on a binary retinal screening task (**Normal** vs **Diabetic Retinopathy**).

> **Disclaimer:** This is a student demo, not a medical diagnosis.

---

## What's included

- **Web app (`src/`, `server.ts`)**: Clean single-page interface for uploading a colour fundus image (JPG or PNG), running analysis through the backend API, viewing the predicted class and confidence percentage, and inspecting an attention heatmap overlay side by side with the original image.
- **Few-label training script (`training/train_retfound_demo.py`)**: A lightweight PyTorch script that starts from a pretrained vision backbone, freezes the encoder, adapts a linear head on **at most 50 labelled images** (25 per class), reports held-out **Accuracy** and **AUROC**, and saves a sample heatmap figure.

---

## 1. Run the web app locally

### Prerequisites
- Node.js 20+
- A `GEMINI_API_KEY` environment variable (configured automatically in hosted environments, or placed in a local `.env` file)

### Steps
```bash
npm install
cp .env.example .env   # then set GEMINI_API_KEY in .env
npm run dev
```

Open `http://localhost:3000` in your browser.

For a production build:
```bash
npm run build
NODE_ENV=production npm start
```

---

## 2. Run the 50-image training script

This script runs on a normal laptop CPU or a free Google Colab GPU in a few minutes.

### Dataset setup
Download a public colour fundus dataset such as **APTOS-2019** (from Kaggle) and arrange it as:

```text
data/
  train.csv            # columns: id_code, diagnosis (0 = Normal, 1..4 = DR)
  train_images/
    <id_code>.png
```

### Install & run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt

python training/train_retfound_demo.py \
  --csv data/train.csv \
  --images-dir data/train_images \
  --train-per-class 25 \
  --test-per-class 20
```

Outputs are saved in `outputs/`:
- `outputs/metrics.json` — held-out **Accuracy** and **AUROC**
- `outputs/retinacheck_head.pth` — adapted classifier weights
- `outputs/sample_heatmap.png` — side-by-side original image and attention heatmap

### Using official RETFound weights (optional)
If you download the official RETFound ViT-Large checkpoint (`RETFound_cfp_weights.pth`), pass it directly:
```bash
python training/train_retfound_demo.py \
  --model vit_large_patch16_224 \
  --retfound-ckpt path/to/RETFound_cfp_weights.pth \
  --csv data/train.csv \
  --images-dir data/train_images
```

---

## Limitations

- Uses a tiny dataset (at most 50 labelled training images in the script).
- Simplified to 2 classes (`Normal` vs `Diabetic Retinopathy`) instead of the 5-stage clinical DR scale.
- Not clinically validated and must never be used for medical diagnosis or screening decisions.

## Reference

Zhou, Y. et al. *A foundation model for generalizable disease detection from retinal images.* **Nature** 622, 156–163 (2023).
