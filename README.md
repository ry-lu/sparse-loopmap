# Sparse LoopMap

> **Update: this acceleration is now on by default in [LoopMap](https://github.com/facebookresearch/loopmap)! This repository will no longer be updated.**

**In pursuit of making [LoopMap](https://github.com/facebookresearch/loopmap) really, really fast on long sequences.**

We replace LoopMap's global attention with a sparse attention layer that is an improvement on and extension of our recent work [ASAP-3R](https://asap3r.github.io/), which analyzes top keys in geometric foundation models and shows how top keys can make these models sparse.

Two optimizations were made. The main speedup comes from each query in the global attention layers attending to the camera token of every frame plus 1% of the tokens, sampled from the image and register tokens. Also, there are fused kernels for norm, RoPE, etc. to speed up the rest (all credit to Claude).

Really impressed with LoopMap on long sequences and hope this repo makes it even more practical for the community!

![Dense and sparse LoopMap refining a LaMAR session against one clock](assets/refinement_lamar.gif)
*LaMAR LIN, 783 frames at 384×512: after 8 refinement passes, sparse is 16.7× faster.*

![Dense and sparse LoopMap refining KITTI 00 against one clock](assets/refinement_kitti00.gif)
*KITTI 00, 909 frames at 512×160: after 8 refinement passes, sparse is 9.2× faster.*

The speedup depends on resolution. Higher resolution = more tokens = more speedup!

## Install

```bash
pip install .  # LoopMap at commit 535f237, then this package
```

Tested with torch 2.6 and triton 3.4.0 on H200 GPUs.

## Usage

```python
from pathlib import Path

from loopmap import LoopMapper, load_images
from sparse_loopmap import install

mapper = LoopMapper.from_checkpoint("loopmap.safetensors")
install(mapper.model, budget=0.01)                      # camera tokens + 1 % of the tokens per query
images = load_images(sorted(Path("frames").glob("*.png")))
result = mapper.loop(images).primary                    # LoopMap's adaptive stopping
poses = result.camera_to_world.cpu().numpy()            # (V, 4, 4) camera-to-world, OpenCV axes
```

Use `install(mapper.model, budget=0.02)` instead for more accuracy at a smaller speedup.

For a video, extract frames first (`ffmpeg -i video.mp4 -vf fps=5 frames/%05d.png`).
`install` switches on LoopMap's memory-efficient schedule and patches it at runtime. `uninstall(mapper.model)` restores
dense attention. The budget is the only setting.

## Note

LoopMap's adaptive stopping latent change tolerance may need to be increased with the sparse method. All runs in this README use a fixed number of iterations.

Sparse LoopMap is meant for long sequences. Short inputs (fewer than 50 frames) are harder to sparsify. Each query attends to at least 1,000 keys or 1% of the tokens, whichever is larger, so the speedup is smaller on short sequences.

## Benchmark

```bash
python scripts/benchmark.py --frames 128 256 512 1024 --tf32 --output benchmark.jsonl  # synthetic 624x416 images
```

One H200, torch 2.6, TF32, 624×416 images, K = 4 refinement passes, LoopMap's memory-efficient schedule for both. Dense uses PyTorch 2.6's default attention backend, so the speedup may vary with faster dense kernels such as FlashAttention-3.

| Frames | Dense (s) | Sparse 1 % (s) | Speedup | Sparse 2 % (s) | Speedup | Dense peak (GiB) | Sparse 1 % peak (GiB) | Sparse 2 % peak (GiB) |
|---|---|---|---|---|---|---|---|---|
| 128 | 26 | 4.6 | 5.8× | 4.9 | 5.4× | 13.1 | 11.9 | 12.0 |
| 256 | 94 | 9.2 | 10.2× | 10.6 | 8.9× | 19.5 | 18.7 | 19.0 |
| 512 | 351 | 20.4 | 17.2× | 25.4 | 13.8× | 32.4 | 32.3 | 33.6 |
| 1024 | 1357 | 50.3 | 27.0× | 70.0 | 19.4× | 58.1 | 60.3 | 62.8 |

<p align="center"><img src="assets/speed.png" alt="Wall time against frames, dense and sparse" width="70%"></p>

## Results

LoopMap's protocol: whole sequences at stride ceil(length / 1024), K = 12 passes, one H200.

| Dataset | Sequences | Frames | Resolution | Dense AUC@5 | Sparse 1 % AUC@5 | Speedup | Sparse 2 % AUC@5 | Speedup |
|---|---|---|---|---|---|---|---|---|
| KITTI odometry 00–10 | 11 | 271–1018 | 512×160 | 64.8 | 64.7 | 10.3× | 64.7 | 8.9× |
| LaMAR (CAB, HGE, LIN) | 31 | 307–816 | 384×512 | 63.0 | 62.8 | 15.8× | 63.1 | 12.8× |

AUC@5 is the mean over sequences. Speedup is total dense time over total sparse time.

## How it works

Similar to [ASAP-3R](https://asap3r.github.io/), this diagram summarizes the method:

<p align="center"><img src="assets/method.png" alt="Sparse LoopMap method: every global attention layer of LoopMap clusters queries with k-means per head, keeps top keys exactly and coverage keys weighted by 1/pi, and combines them in one softmax plus a tail correction." width="100%"></p>

Each query attends to the camera token of every frame plus a budget of $K$ sampled keys ($K$ = 1% of all tokens, at least 1,000), and all queries of a cluster share one key set. Register tokens are sampled like image tokens, and only the camera token stays exact. Instead of an arbitrary 50:50 split between top and coverage keys like in ASAP-3R, each cluster in each head sets its own split. It keeps key $j$ with probability $\pi_j = \min(1, c \cdot x_j)$, where $x_j$ is the attention weight of the cluster's centroid (its mean query) on key $j$ and the cluster picks its own $c$ so that it keeps $K$ keys in expectation ($\sum_j \pi_j = K$). Keys with $\pi_j = 1$ are top keys, kept exactly. The rest are coverage keys, weighted $1/\pi_j$.

<p align="center"><img src="assets/top_keys.gif" alt="Water-filling for a peaked and a flat query cluster: the keep probability of each key is min(1, c times its weight), and c grows until the probabilities sum to the budget. Keys that reach 1 become top keys, kept exactly, and the rest are coverage keys weighted by 1/pi. The peaked cluster ends with 7 top keys and the flat cluster with 2." width="100%"></p>

There are quite a few differences from [ASAP-3R](https://asap3r.github.io/). The improvements are sampling the tail better. Moreover, from the observation that correspondence heads like top keys and diffuse heads like coverage keys, we adapt the ratio of top keys to coverage keys per head/cluster. These allow us to bring the key budget from 5% to 1%.  Write-up TK.

`sparse_loopmap/attention_pytorch.py` is a slow PyTorch version that should have the same outputs as the Triton kernel. It is left for readability.

## Tests

```bash
pip install ".[test]" && python -m pytest tests  # needs a CUDA GPU
```

## Acknowledgments

Sparse LoopMap accelerates [LoopMap](https://github.com/facebookresearch/loopmap). We thank its authors for releasing
their code and models.

We also credit [InstaGen](https://arxiv.org/html/2611.08610v1) for the insight of importance sampling in video generation models.

## License

Code in this repository: MIT (see `LICENSE`). LoopMap itself, which this code patches at runtime and does not include,
is under the FAIR Noncommercial Research License, and using the two together is bound by that license.
