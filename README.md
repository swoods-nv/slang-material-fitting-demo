# Differentiable Material Fitting Demo

Optimizes material parameters (albedo, roughness, specular intensity) on a Blinn-Phong shaded sphere using Slang's automatic differentiation via SlangPy.

## Requirements

- Python 3, slangpy, numpy, matplotlib, Pillow
- A GPU with Vulkan, CUDA, or Metal support

## Usage

```bash
pip install slangpy numpy matplotlib Pillow
python3 optimize.py
```

Output is saved to `frames/`:
- `comparison.png` — side-by-side: initial, optimized, target
- `loss_curve.png` — convergence plot
- `convergence.gif` — animation of the optimization
- `frame_NNNN.png` — individual frames at key iterations
