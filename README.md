# Diffusion Models: Stable Diffusion + Toy 2D DDPM

From Module 4 (LLMs & Generative AI) — two diffusion-model labs at very
different scales: a full pretrained Stable Diffusion pipeline, and a
from-scratch tiny DDPM trained on 2D toy data to make the denoising process
directly visualizable.

## Contents

| File | Description |
|---|---|
| `lab4_2_stable_diffusion.py` | Text-to-image generation with Stable Diffusion v1.5 + guidance-scale experiment |
| `lab4_2.log` | Full run log |
| `output_1.png` / `output_2.png` / `output_3.png` | Generated images from the 3 prompts |
| `dragon_gs_2.0.png` / `dragon_gs_7.5.png` / `dragon_gs_15.0.png` | Same prompt at guidance scales 2.0 / 7.5 / 15.0 |
| `lab4_4_toy_diffusion.py` | From-scratch DDPM (forward + reverse diffusion) trained on 2D "two moons" data |
| `diffusion_2d_toy.png` | Visualization: original data, noised data, and denoised samples |

## Adaptation from the module

Both scripts use `device="mps"` instead of `device="cuda"` (Apple Silicon,
no NVIDIA GPU). `float16` is avoided for the Stable Diffusion pipeline since
it isn't well supported on MPS; `float32` is used instead. Image size is
kept small (256x256) per the module's own guidance for faster generation.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch diffusers transformers accelerate pillow matplotlib scikit-learn
```

## Running

```bash
python lab4_2_stable_diffusion.py   # downloads runwayml/stable-diffusion-v1-5 (~4GB) on first run
python lab4_4_toy_diffusion.py      # no external downloads, trains from scratch (~5000 steps)
```

## Results

- **Lab 4.2**: 3 prompts generated successfully in a few seconds each on
  Apple Silicon MPS (25 inference steps). The guidance-scale sweep
  (2.0 / 7.5 / 15.0) on "a dragon breathing fire" shows the expected
  trade-off: low guidance is more varied/less prompt-adherent, high guidance
  is more literal but can oversaturate.
- **Lab 4.4**: the tiny MLP-based DDPM learns to reverse the noising process
  on the two-moons dataset from pure Gaussian noise, visually recovering
  the two-moon shape after 1000 denoising steps.
