# ====
# Lab 4.2: Image Generation with Stable Diffusion
# Adapted from Module 4 PDF: device="mps" instead of "cuda" (Apple Silicon, no NVIDIA GPU here)
# ====
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# ====
# 1. CONFIG
# ====
MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMG_SIZE = 256  # kept small per PDF guidance for faster generation

print(f"Using device: {DEVICE}")

# ====
# 2. LOAD PIPELINE
# ====
print("Loading Stable Diffusion pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,  # float16 not well supported on MPS
    safety_checker=None
)
pipe = pipe.to(DEVICE)

# ====
# 3. GENERATE IMAGES
# ====
prompts = [
    "A serene mountain landscape at sunset, photorealistic, 4k",
    "A futuristic city with flying cars, neon lights, cyberpunk style",
    "A cat wearing a spacesuit floating in space, digital art",
]

for i, prompt in enumerate(prompts):
    print(f"\nGenerating image {i+1}/{len(prompts)}: {prompt}")
    image = pipe(
        prompt=prompt,
        negative_prompt="blurry, low quality, distorted",
        height=IMG_SIZE,
        width=IMG_SIZE,
        num_inference_steps=25,
        guidance_scale=7.5,
        num_images_per_prompt=1,
        generator=torch.manual_seed(42),
    ).images[0]
    image.save(f"output_{i+1}.png")
    print(f"Saved output_{i+1}.png")

# ====
# 4. EXPERIMENT WITH GUIDANCE SCALE
# ====
print("\n--- Experimenting with guidance scale ---")
guidance_scales = [2.0, 7.5, 15.0]
prompt = "A dragon breathing fire, fantasy art"

for gs in guidance_scales:
    image = pipe(
        prompt=prompt,
        height=IMG_SIZE,
        width=IMG_SIZE,
        num_inference_steps=20,
        guidance_scale=gs,
        generator=torch.manual_seed(42),
    ).images[0]
    image.save(f"dragon_gs_{gs}.png")
    print(f"Saved dragon_gs_{gs}.png (guidance scale = {gs})")

print("\nLab 4.2 complete. Check the output images.")
