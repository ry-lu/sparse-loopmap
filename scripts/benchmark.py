"""Time LoopMap dense and sparse on synthetic images like
loopmap-benchmark-memory; one JSON record per frame count."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from loopmap import LoopMapper
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from torch import nn

from sparse_loopmap import install, uninstall

GIB = 1024**3  # bytes per GiB, the unit of peak memory
# a short run of each variant before timing compiles its kernels
WARMUP_FRAMES, WARMUP_ITERATIONS = 2, 2
MILLISECONDS_PER_SECOND = 1000.0  # CUDA events measure milliseconds


class IterationTimer:
    """CUDA events around every refinement pass of a LoopMap model, by wrapping
    its refine_latent_once."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.events = []

    def __enter__(self) -> IterationTimer:
        refine = self.model.refine_latent_once

        def timed_refine(*arguments: Any, **keywords: Any) -> Any:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            output = refine(*arguments, **keywords)
            end.record()
            self.events.append((start, end))
            return output

        self.model.refine_latent_once = timed_refine
        return self

    def __exit__(self, *exception_info: object) -> None:
        # removes the instance attribute, so the class method is back
        del self.model.refine_latent_once

    def mean_seconds(self) -> float:
        """Mean seconds per refinement pass."""
        return (
            sum(start.elapsed_time(end) for start, end in self.events)
            / len(self.events)
            / MILLISECONDS_PER_SECOND
        )


def time_loop(
    mapper: LoopMapper, images: torch.Tensor, iterations: int
) -> dict[str, Any]:
    """Wall seconds, mean seconds per pass and peak GiB of one fixed-length
    loop, or an OOM status."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    try:
        with IterationTimer(mapper.model) as timer:
            start.record()
            mapper.loop(images, max_steps=iterations, adaptive_stopping=False)
            end.record()
            torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        return dict(
            status="OOM",
            peak_gib=round(torch.cuda.max_memory_allocated() / GIB, 2),
        )
    return dict(
        status="ok",
        seconds=round(start.elapsed_time(end) / MILLISECONDS_PER_SECOND, 2),
        per_iteration_seconds=round(timer.mean_seconds(), 3),
        peak_gib=round(torch.cuda.max_memory_allocated() / GIB, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="LoopMap checkpoint file (default: Hugging Face Hub)",
    )
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--width", type=int, default=624)
    parser.add_argument(
        "--budget",
        type=float,
        default=0.01,
        help="key budget of the sparse runs",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="enable TF32 matmuls, as LoopMap's README timings",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON lines file for the records",
    )
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    mapper = (
        LoopMapper.from_checkpoint(args.checkpoint)
        if args.checkpoint
        else LoopMapper.from_pretrained()
    )
    mapper.model.memory_efficient_inference = MemoryEfficientInference()
    variants = {
        "dense": lambda: uninstall(mapper.model),
        "sparse": lambda: install(mapper.model, args.budget),
    }
    for select_variant in variants.values():
        select_variant()
        warmup_images = torch.rand(WARMUP_FRAMES, 3, args.height, args.width)
        mapper.loop(
            warmup_images, max_steps=WARMUP_ITERATIONS, adaptive_stopping=False
        )
    for frames in args.frames:
        images = torch.rand(frames, 3, args.height, args.width)
        record = dict(
            frames=frames,
            size_hw=[args.height, args.width],
            iterations=args.iterations,
            budget=args.budget,
            tf32=args.tf32,
            gpu=torch.cuda.get_device_name(),
        )
        for name, select_variant in variants.items():
            select_variant()
            record[name] = time_loop(mapper, images, args.iterations)
        if record["dense"]["status"] == record["sparse"]["status"] == "ok":
            record["speedup"] = round(
                record["dense"]["seconds"] / record["sparse"]["seconds"], 2
            )
        print(json.dumps(record), flush=True)
        if args.output:
            with open(args.output, "a") as output:
                output.write(json.dumps(record) + "\n")
        if "OOM" in (record["dense"]["status"], record["sparse"]["status"]):
            break


if __name__ == "__main__":
    main()
