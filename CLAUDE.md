# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

Inference code for **π³ / Pi3X** — feed-forward, permutation-equivariant networks that predict camera poses, local point maps, and confidence from an unordered set of RGB images (no fixed reference view). Pi3X additionally accepts optional conditioning (poses, intrinsics, depth) and produces an approximate metric scale.

This branch is **inference-only**. Training lives on the `training` branch and evaluation on the `evaluation` branch (see README updates section).

## Install & run

```bash
pip install -r requirements.txt              # core (torch 2.5.1, torchvision 0.20.1, numpy 1.26.4 are pinned)
pip install -r requirements_demo.txt         # adds gradio/trimesh/matplotlib/scipy for demo_gradio.py
```

Inference entry points (each runnable as `python <file> --data_path <dir-or-mp4> --save_path out.ply`):
- `example.py` — original Pi3 (`Pi3.from_pretrained("yyfz233/Pi3")`).
- `example_mm.py` — **Pi3X, recommended**. Optional `--conditions_path` pointing at a `.npz` with keys `poses` (N,4,4 OpenCV cam→world), `depths` (N,H,W; invalid=0), `intrinsics` (N,3,3 in pixels). When no conditions are passed, the script calls `model.disable_multimodal()` to drop the depth encoder / ray embed / pose-inject blocks and free memory.
- `example_vo.py` — chunked sliding-window VO via `pi3.pipe.pi3x_vo.Pi3XVO` for long videos (chunk_size, overlap, conf_thre).
- `demo_gradio.py` — interactive Gradio demo.
- `benchmark_capacity.py` — exponential probing (N=1,2,4,…) of max images per forward at given H,W; writes `benchmark_pi3.json` / `benchmark_pi3x.json`.

`--ckpt path/to/model.safetensors` loads weights manually (otherwise downloads from HF: `yyfz233/Pi3` or `yyfz233/Pi3X`). For Pi3X, `load_state_dict(..., strict=False)` is used so the multimodal branch can be absent.

There are **no tests, linter, or build step** in this repo. `pyproject.toml` only declares `pi3` as a setuptools package with a `safetensors` dep — `pip install -e .` works but is not the typical workflow; scripts import `pi3.*` directly from the repo root.

## Architecture

### Model package (`pi3/`)
- `pi3/__init__.py` re-exports `Pi3X` only.
- `pi3/models/pi3.py` — original Pi3: DINOv2-L/14 encoder → 36-block RoPE decoder (`BlockRope`) → two `TransformerDecoder`s feeding a linear point head (`LinearPts3d`) and a `CameraHead`. ~216 LOC, simpler reference implementation.
- `pi3/models/pi3x.py` — Pi3X (~565 LOC). The big picture, in order of `forward()`:
  1. **Encode** RGB through DINOv2-L/14-reg. If `use_multimodal`: a deep-copied DINOv2 (with a 2-channel `PatchEmbed` for `[depth, valid_mask]`) produces depth tokens; a zero-initialized `PatchEmbed` produces ray tokens from intrinsics-derived ray xy. Tokens are added into the image tokens, gated by per-frame `mask_add_depth` / `mask_add_ray`. `with_prior=True` uses all provided modalities; otherwise the model drops to image-only.
  2. **Normalize scale.** Depths are mean-normalized per-batch (`normalize_depth`), and poses are made relative to frame 0 with translations divided by `dep_median`. For batches without depth, an additional pose-scale normalization is applied (skipped for static scenes detected by `pose_scale.max < 2e-2`). The factor is returned and multiplied back into outputs at the end so results land in (approximate) metric scale.
  3. **Decode.** 36 alternating blocks toggle reshape between `(B*N, hw, D)` (per-frame self-attn) and `(B, N*hw, D)` (cross-frame), giving the permutation-equivariant behavior. `PoseInjectBlock`s fire at decoder layers `{1,9,17,25,33}` to inject relative poses into patch tokens, masked by `mask_add_pose` (a row needs ≥2 True frames to count). 5 register tokens are prepended; their positions are zeroed in the RoPE position grid (`patch_start_idx=5`).
  4. **Heads** (each is a `TransformerDecoder` over the concat of layer-N-1 + layer-N features, dim `2*1024`):
     - `point_decoder` → `ConvHead` outputs `(xy, log z)`; `local_points = (xy*z, z)`, world `points = pose · homogenize(local_points) · metric`.
     - `camera_decoder` → `CameraHead` → 4×4 pose; translation later scaled by `metric`.
     - `metric_decoder` is a `ContextOnlyTransformerDecoder` reading a learned `metric_token` against all patch tokens; `metric_head` → scalar (exp).
     - `conf_decoder` → `ConvHead` → 1-channel logits (apply `torch.sigmoid` for [0,1]).
  5. `_chunked_conv_head` runs the conv heads in 64-frame chunks to cap memory.
- `pi3/models/layers/` — `attention.py` (FlashAttentionRope), `block.py` (BlockRope, PoseInjectBlock), `pos_embed.py` (RoPE2D, PositionGetter), `prope.py` (Plücker / pose RoPE), `conv_head.py`, `transformer_head.py`, `camera_head.py`.
- `pi3/models/dinov2/` — vendored DINOv2 (hub + layers + models + utils) so the encoder loads without the `dinov2` package.
- `pi3/models/pi3x_dirty_training/` — contains only a stale `__pycache__/pi3x_training.pyc`, no source; ignore it (training code lives on the `training` branch).
- `pi3/pipe/pi3x_vo.py` — `Pi3XVO`: sliding chunks with overlap, aligning each chunk's poses + scale to the previous chunk's overlap region; supports condition injection via `inject_condition=['pose','depth']`.
- `pi3/utils/basic.py` — `load_images_as_tensor` (dir or `.mp4`), `load_multimodal_data` (also resizes/crops conditions to match image resolution; default `PIXEL_LIMIT=255000`), `write_ply`.
- `pi3/utils/geometry.py` — `se3_inverse`, `homogenize_points`, `depth_edge` (used to mask depth discontinuities before saving), `recover_intrinsic_from_rays_d`, `opencv_camera_to_plucker`, etc.

### Conventions worth knowing
- **Image tensor shape** is `(B, N, 3, H, W)`, values in `[0,1]`. The model normalizes with ImageNet mean/std internally — do not pre-normalize.
- H and W must be multiples of 14 (DINOv2 patch size); `load_images_as_tensor` enforces this and respects `PIXEL_LIMIT` (default 255 000 px).
- Camera poses are **OpenCV camera-to-world** (Right-Down-Forward) 4×4. Pi3X's first-frame pose defines the world frame internally (`se3_inverse(poses[:,0]) @ poses`).
- Confidence in outputs is **raw logits**; mask with `torch.sigmoid(conf) > 0.1` (typical threshold in the example scripts), often combined with `~depth_edge(local_points[...,2], rtol=0.03)`.
- Inference uses autocast bf16 on SM≥80 GPUs, fp16 otherwise.
- When no multimodal conditions are passed to Pi3X, call `model.disable_multimodal()` after loading to delete the depth/ray/pose-inject modules and free VRAM (`example_mm.py` does this automatically).

## Licensing

Dual-licensed: code is BSD 3-Clause (commercial use permitted); model weights (Pi3 and Pi3X) are CC BY-NC 4.0 — strictly non-commercial, and redistribution must keep that restriction.
