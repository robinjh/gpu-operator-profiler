![GPU Operator Profiler](docs/cover.svg)

# GPU Operator Profiler
Independent CUDA timing microstudy, not an end-to-end model benchmark.

## Findings
60 configurations across CNN, MLP, eager attention and SDPA, 40 CUDA events and 40 synchronized host timings per condition. FP16 B1/S2048 eager attention transient PyTorch allocation 33.5 MiB vs SDPA 3 MiB (about 91% less); event median 0.1831 ms vs 0.1627 ms. Actual efficient attention backend, not FlashAttention; copy throughput is a proxy, not DRAM counters.

## Reproduce
Python 3.12 with PyTorch 2.11+cu128. Run `python validate.py` for the stored event arithmetic. Inspect `python profile_gpu.py --help` before any live run; run on an idle CUDA device in a separate copy. Raw CUPTI traces are deliberately excluded because they may contain host metadata; local runs can regenerate them. Peak allocation above baseline is not total board VRAM. 


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
