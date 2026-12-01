# WARMIND 1.2 CSF D7 on four RTX PRO 6000 GPUs

**Use [jcartu's pinned download and launch recipe](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202/blob/1d95d8c11b099cdc7b09635ac50fb338d74aba0c/README.md).** This is the fixed WARMIND CSF package, not the native-scale or DUO variant. It supersedes the [v1.1 BRRR-fused D4 recipe](../warmind-v1.1-flare-fused-d4-tp4/). It does not require the older export, its builder, or a separate D4 checkpoint.

## What we measured

Aggregate sustained decode tokens/s at fresh (0K) context. Each value is the mean (sample standard deviation) of the indicated number of clean 30-second windows from the same four RTX PRO 6000 Blackwell Workstation 96 GB cards.

| Streams | Windows per model | v1.1 fused D4 | 1.2 CSF D7 | Change |
|---:|---:|---:|---:|---:|
| 1 | 10 | 396.75 (31.22) | 429.88 (8.45) | +8.35% |
| 2 | 10 | 632.89 (8.37) | 675.59 (13.09) | +6.75% |
| 8 | 3 | 1,281.42 (52.25) | 1,434.72 (21.03) | +11.96% |
| 32 | 3 | 2,580.36 (64.74) | 2,885.23 (15.02) | +11.82% |

The shared GPU KV pool grew from **16,160,384 to 21,095,296 tokens** (+30.54%). Both served a per-stream ceiling of 1,048,576 tokens. Both passed Estonia 10/10 at C10, four concurrent solid-color images, a separate four concurrent color-and-OCR images, structured arithmetic and 32/32 concurrent arithmetic requests. These checks do not establish identical logits or accuracy on other tasks. [All accepted decode windows](results.json).

## Reproduce the comparison

- Use the [published CSF core](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202/tree/1d95d8c11b099cdc7b09635ac50fb338d74aba0c) at revision `1d95d8c11b099cdc7b09635ac50fb338d74aba0c`. The tested snapshot comprised 213 files and 518,371,857,133 bytes. Preserve its directories, compare the download with the publisher's `SHA256SUMS`, and verify its signature using the publisher's public profile.
- Use the publisher-tested runtime `ghcr.io/local-inference-lab/flare@sha256:620e4e7dda006bfdf0e2df65d8ec5793d5048f200d9fee248db9888a3a46362e`, not a moving tag. The package already contains the D7 graphs and four image slots. No local export is needed.
- For the measured configuration, use the publisher's **RAM Engram** launch example, with these exact runtime options. Relative to its throughput-oriented example, use **balanced scheduling**, **alpha 0.6**, and **zero host prefix-cache memory**. This is not an SSD-offload measurement. The tested host had approximately 251 GiB of usable host RAM.

```text
--gpus 0,1,2,3 --max-concurrency 32 --mtp-draft-tokens 7
--mtp-adaptive-verification --mtp-max-verification-token-budget 128
--mtp-adaptive-verification-alpha 0.6 --scheduler-policy balanced
--embedding-table-storage ram --prefix-cache-memory 0 --kv-cache-limit memory
--served-model-name deepseek-v4.1-flash --verify-weights
```

The indices above are **container-local ranks**; expose your own four GPUs in the intended order. Check that the API model card reports root `WARMIND-1.2`, not just the compatibility alias. The test used working PCIe peer access, relaxed ordering enabled, 450 W per GPU and stable offsets of +60 MHz core / +6000 MHz memory. These describe the test system, not a guarantee that another set of cards is stable at those offsets.

The [pinned LLM Inference Bench client](https://github.com/local-inference-lab/llm-inference-bench/blob/52216d70865a015b34689626d04a80b89c9dc45f/llm_decode_bench.py) used a 3-second warmup, 30-second decode windows, an 8,192-token output limit and default sampling/reasoning. One window per model was excluded for outside traffic or wrong occupancy. The comparison changes the **complete package**: in addition to lossless expert-scale storage, the new export uses a newer runtime, D7 verification and 8,192-token row-sharded prefill instead of D4's 4,096-token chunks. The gains cannot be attributed to scale compression alone.

## Attribution

[jcartu](https://huggingface.co/jcartu/WARMIND-1017) publishes the WARMIND weights and prepared CSF core. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) supplies the base model; [NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference) and [Local Inference Lab / FlashInfer](https://github.com/local-inference-lab/flashinfer) supply the runtime and kernels. This folder reports an independent comparison and does not redistribute any model, signing key, image or third-party code. The documentation uses the [repository license](../LICENSE); upstream artifacts retain their own terms.
