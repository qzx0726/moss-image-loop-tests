# MOSS-Image Loop Tests

A code-only research snapshot for testing weight-shared Transformer recurrence in MOSS-Image. It contains the actual replay hooks and accounting checks, plus deterministic CPU tests with synthetic inputs. It does not distribute model weights, generated images, prompts, or evaluations of individual images.

## Run the tests

Create a Python 3.12 environment and install PyTorch. For the CPU wheel on Windows or Linux:

```sh
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v
```

No ComfyUI installation, checkpoint, or GPU is needed for these tests. The fixtures mimic the native block-replacement interface; passing them is not a claim of a visual-quality improvement or a test of a particular CUDA kernel.

## What is tested

| Area | Implementation and checks |
| --- | --- |
| Same-sigma replay | `moss_native_group.py` reuses a contiguous group of original blocks on a patcher clone. Tests check phase selection, spatial writeback, and unchanged main-stream text. |
| Equal-token replay | `moss_native_foveated.py` compares uniform 2×2 tokens with fixed and adaptive allocations of 1×1, 2×2, and 4×4 tokens. Tests check the quota, positions, boundary handling, and expansion. |
| Strength controls | `moss_native_strength.py` and `moss_benchmark_checks.py` test actual cast-back RMS per CFG branch, including gain-cap failures, representable BF16 steps, and pairwise write-strength checks. |
| Exact reuse | `moss_native_prefix.py` checks byte equality, including signed zero, and validates the supported prefix-reuse inputs. Do not reuse cached prefix states across custom reads or writers. |
| T versus D | `moss_real_ab_eval.py` compares native block recurrence (T) with changes in denoiser evaluations or schedule (D) under Euler accounting. The tests exercise both joined and split CFG calls. |

## Connecting the group hook to native MOSS

Use a local ComfyUI runtime with MOSS-Image support and your own compatible DiT, text encoder, and VAE. This repository supplies the patcher hook and protocol checks, not ComfyUI, a model loader, or a full render runner. The native forward must expose its current sigma and dispatch `("dit", "single_block", index)` replacements. The hook is for text-to-image with the native joint image/text sequence and no appended reference tokens.

```python
from moss_native_group import attach_group_loop

# Obtain the patcher, exact encoded text lengths, and observed sigmas in your runtime.
# eval_sigmas includes the closing zero and accounts for any solver first-sigma offset.
phase = {1: "layout", 7: "layout", 12: "layout"}  # zero-based evaluation indices
patched, trace = attach_group_loop(
    patcher, eval_sigmas, hw=(54, 96), text_lengths=(positive_length, negative_length),
    phases=phase, start=18, width=6, strength=0.2, layout_topology="adaptive_mixed",
    layout_writer=lambda *_: None,  # run and measure the replay, but do not write it back
)
```

Keep the sampler's original schedule as its input; the hook's schedule tracks the values actually passed to the DiT. In particular, an ER-SDE first-sigma adjustment is not an instruction to replace the raw schedule. Do not combine the separate Euler T/D probe's `check_trace` with an ER-SDE trajectory.

At 1536×864, the 54×96 latent grid contains 5,184 image tokens. Each layout replay uses exactly 1,296 image tokens; the mixed topology allocates 312 native, 906 2×2, and 78 4×4 tokens, then appends the actual text tokens. For 26 denoiser evaluations, 42 layers, and two CFG branches, native work is `26 × 42 × 2 = 2,184` physical block–branch calls. The three six-layer replays add 36, for `2,220` calls at the same number of denoiser evaluations. Report calls, processed tokens, squared sequence lengths per branch, and elapsed time separately; the first three are not FLOPs or wall time.

For a native comparison, check that a **separate no-replay** trajectory and the matched-work **no-write** trajectory agree bitwise. Hold inputs, sampler, branches, and replay schedule fixed across candidates. Match the **actually applied** RMS after casting back to model dtype, not just a scalar gain. Use a positive common target within the gain ceiling and check both each deviation from the target and the largest pairwise disparity. If the target is not attainable, record the gain cap or BF16 gap rather than relaxing the tolerance after seeing images. Hidden-state and latent diagnostics explain mechanisms; they do not measure composition or visual detail.

## License

MIT for the code in this repository. Use of separately installed software and model weights remains subject to their own licenses.
