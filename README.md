# avai-sr

COMSM0160 Advanced Visual AI coursework (University of Bristol).

DIP, SRGAN-style GAN and SwinIR for DIV2K bicubic ×8 / ×16 super-resolution.
Metrics: PSNR, SSIM, LPIPS. Full details are in the report PDF.

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

Run experiments with `colab/run.ipynb` (Colab T4).

```bash
python prepare_data.py --raw /path/to/raw --out /path/to/prepared
python eval.py --method bicubic --protocol S20 --scale 8 --sigma 0
```

## Third-party code

```bash
git clone https://github.com/UoB-CS-AVAI/Week2-train-Deep-Neural-Network-to-denoise-image.git external/dip-lab
git -C external/dip-lab checkout 7473152521fd1ed01a802e3e7dcd7ab8e950265c

git clone https://github.com/JingyunLiang/SwinIR.git external/SwinIR
git -C external/SwinIR checkout 6545850fbf8df298df73d81f3e8cba638787c8bd
```

SwinIR ×8 weights: `001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth` (SwinIR release v0.0).
