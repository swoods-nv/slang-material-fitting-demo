import subprocess
from pathlib import Path
import slangpy as spy
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──

IMAGE_SIZE = 256
NUM_ITERS  = 1000
LR         = 0.02
SAVE_EVERY = 5

outdir = Path("frames")
outdir.mkdir(exist_ok=True)

# ── Load Slang module ──

device = spy.create_device()
module = spy.Module.load_from_file(device, "material.slang")

image_size = np.array([IMAGE_SIZE, IMAGE_SIZE], dtype=np.int32)
grid       = spy.grid((IMAGE_SIZE, IMAGE_SIZE))
num_pixels = IMAGE_SIZE * IMAGE_SIZE

# ── Render target sphere (ground truth: reddish, shiny) ──
# Params are 5 unconstrained floats mapped through sigmoid to [0,1]:
#   [albedo_r, albedo_g, albedo_b, roughness, specular_intensity]

gt_params = np.array([1.5, -1.5, -1.0, -1.7, 0.5], dtype=np.float32)
#                      r≈.82 g≈.18 b≈.27  rough≈.15  spec≈.62
gt_tensor = spy.Tensor.from_numpy(device, gt_params).with_grads(zero=True)

target_image = np.clip(module.shadePixel(grid, image_size, gt_tensor, _result='numpy'), 0, 1)
target_buf   = spy.NDBuffer(device, dtype=module.float3, shape=(IMAGE_SIZE, IMAGE_SIZE))
target_buf.copy_from_numpy(target_image.astype(np.float32))

# ── Initialize with wrong material (bluish, matte) ──

init_params = np.array([-1.0, -0.5, 1.5, 1.5, -1.5], dtype=np.float32)
#                        r≈.27 g≈.38 b≈.82  rough≈.82  spec≈.18
init_tensor = spy.Tensor.from_numpy(device, init_params).with_grads(zero=True)
init_image  = np.clip(module.shadePixel(grid, image_size, init_tensor, _result='numpy'), 0, 1)

params = spy.Tensor.from_numpy(device, init_params.copy()).with_grads(zero=True)

# ── Optimization loop ──

adam_m = np.zeros(5, dtype=np.float32)
adam_v = np.zeros(5, dtype=np.float32)
losses = []

for i in range(NUM_ITERS + 1):

    # Forward pass: compute per-pixel loss on the GPU
    result = module.loss(grid, image_size, params, target_buf, _result='tensor')
    mean_loss = float(np.sum(result.to_numpy())) / num_pixels
    losses.append(mean_loss)

    # Save frame
    if i % SAVE_EVERY == 0 or i == NUM_ITERS:
        frame_tensor = spy.Tensor.from_numpy(device, params.to_numpy()).with_grads(zero=True)
        frame = np.clip(module.shadePixel(grid, image_size, frame_tensor, _result='numpy'), 0, 1)
        plt.imsave(outdir / f"frame_{i:04d}.png", frame)
        print(f"Iter {i:4d} | loss={mean_loss:.6f}")

    if i == NUM_ITERS:
        break

    # Backward pass: Slang auto-generates gradients of loss w.r.t. params
    result = result.with_grads()
    result.grad.storage.copy_from_numpy(np.ones(num_pixels, dtype=np.float32))
    module.loss.bwds(grid, image_size, params, target_buf, _result=result)

    # Gradient descent (Adam)
    grads = params.grad.to_numpy() / num_pixels
    t = i + 1
    adam_m = 0.9 * adam_m + 0.1 * grads
    adam_v = 0.999 * adam_v + 0.001 * grads * grads
    step = (adam_m / (1 - 0.9**t)) / (np.sqrt(adam_v / (1 - 0.999**t)) + 1e-8)
    updated = params.to_numpy() - LR * step
    params = spy.Tensor.from_numpy(device, updated.astype(np.float32)).with_grads(zero=True)

# ── Save outputs ──

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, img, title in zip(axes,
    [init_image, np.clip(module.shadePixel(grid, image_size, params, _result='numpy'), 0, 1), target_image],
    ["Initial (wrong material)", "Optimized", "Target"]):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(outdir / "comparison.png", dpi=150)
print(f"\nSaved {outdir / 'comparison.png'}")

plt.figure(figsize=(8, 4))
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("Mean Loss per Pixel")
plt.title("Material Fitting Convergence")
plt.yscale("log")
plt.tight_layout()
plt.savefig(outdir / "loss_curve.png", dpi=150)
print(f"Saved {outdir / 'loss_curve.png'}")

try:
    subprocess.run([
        "ffmpeg", "-y", "-framerate", "12",
        "-pattern_type", "glob", "-i", str(outdir / "frame_*.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(outdir / "convergence.mp4")
    ], capture_output=True, check=True)
    print(f"Saved {outdir / 'convergence.mp4'}")
except (FileNotFoundError, subprocess.CalledProcessError) as e:
    print(f"ffmpeg not available or failed, skipping MP4: {e}")
