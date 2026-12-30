# DeepSeek-V4-Flash-0731 on 4× RTX PRO 6000 Blackwell (SM120) — SGLang recipe

> [!NOTE]
> **Superseded:** This repository documented our July 2026 patched SGLang setup for **DeepSeek-V4-Flash-0731**.
> For the December **DeepSeek-V4.1-Flash-1214** checkpoint, we replaced SGLang with a native Rust + Blackwell SM120 (`sm_120a`) inference engine supporting 2–16 PCIe GPUs, full 1M context, `C=8192` serving, `CacheSlide`, and `O_DIRECT` `KvPark`:
> **[`ombori/deepseek-v4.1-flash-1214-rust-blackwell`](https://github.com/ombori/deepseek-v4.1-flash-1214-rust-blackwell)**

This is the config we run in production: [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (284B MoE / 13B active, native FP4+FP8, 1M context) on four RTX PRO 6000 Blackwell cards. TP4, DP4 attention, EP4, DSPARK speculative decoding at draft depth 7 with the shipped SPS cost table and compact ragged verify, fp8 KV cache.

Stock sglang v0.5.16 can't serve this. DSPARK crash-loops at warmup on SM120, several verify and tool-call-streaming bugs bite under real traffic, and the checkpoint's default speculative draft depth silently corrupted output until we root-caused it to an SM120 allocation bug (it also affects upstream `main`; fixed in this patch set, details below). This repo has the patch set, the image build, the serving config, the measured numbers, and the failure boundaries we mapped so you don't have to.

Everything was measured on exactly this rig, but parts of it travel further than the name suggests: the patches apply to any SM120 card count, the draft-depth corruption affects any DSpark deployment on any engine, and the dependency pins hold for Blackwell workstation cards generally. See [What here generalizes](#what-here-generalizes).

The existing public recipes for this model target 2× GPU / TP=2 (see [Related work](#related-work)). This one is the 4× / TP=4 / DP-attention shape.

## What this recipe optimizes for

High-concurrency agentic serving: many parallel sessions, tool calling, long contexts. That objective drove the biggest layout choice here — DP attention gives ~4x the KV capacity (MLA's KV cannot be sharded under plain TP, so every added replica of it multiplies concurrent context) and the aggregate numbers below, at a deliberate cost to single-stream latency. On this config we measure ~2,460 out tok/s at 64 concurrent (random dataset) and 102-112 tok/s at batch size 1 on real prose (the gamma-7 + SPS-table config in the 2026-08-07 update closed most of the old bs=1 gap).

If your workload is a single interactive stream, other shapes still have something to offer. TP=2 does better per stream (fewer PCIe hops; bs=1 decode on these boxes is interconnect-latency bound, not bandwidth bound), and layer-split runtimes avoid the per-layer TP synchronization entirely — llama.cpp with the official GGUF and an MTP draft reaches 100-130 tok/s on two of these cards at 512K context. Each of those trades away something this recipe keeps: concurrency, the full 1M context, or the native-precision checkpoint. Pick the shape that matches your traffic; the numbers in this README only claim to be optimal for ours.

## 2026-08-08 update: scheduler livelock fix, tool-call parser hardening, opt-in logprobs

Three fixes across five diffs (rows at the bottom of the [patch table](#patches)), none touching the decode or prefill hot path — no change expected to any number in [Measured performance](#measured-performance) or [Concurrency and operating points](#concurrency-and-operating-points).

- **A second, distinct SWA-adjacent scheduler livelock, fixed.** Not the KV-eviction bug from the 2026-08-07 update (#33805, already shipped) — this one is in admission. `_swa_budget_for_req` charged a full sliding window's worth of decode headroom to a resume whose window was already funded by its locked radix-cache prefix. Under `--schedule-policy lpm`, a pool sized to ~2 windows rejects that candidate forever — same request re-checked, same rejection, spinning the scheduler at 100% CPU while the GPU sits idle. It needs hybrid SWA + LPM + a radix-cached prefix resume to trigger, which is exactly this recipe's shape, and the prefix-affinity dispatch from the 2026-08-06 update makes it *more* likely to trigger, not less — pinning conversations to their prefix-owning rank turns cached-prefix resumes from occasional into routine. Fixed by backporting merged upstream PRs [#32379](https://github.com/sgl-project/sglang/pull/32379) and [#32700](https://github.com/sgl-project/sglang/pull/32700) (the latter restricts a related SWA chunk-cap escape hatch to genuine head-of-line livelock, so it stops firing on merely transient pressure and forcing running requests to retract). Scheduler-only; the decode and prefill kernels are untouched.
- **A second escape closed in the streaming tool-call parser.** The 2026-07-31 incident (buffer poisoning via a `MalformedJSON` escape, `pr32332-notest.diff` above) had a sibling: `partial_json_parser.fix_fast()` can raise a bare `AssertionError` on some partial inputs instead of the exception type the handler catches, which sails past it into the same catch-all and reopens the identical failure — raw DSML text returned as normal content, buffer never cleared, re-emitted and growing on every subsequent token. Different code path, same failure shape. Fixed via merged upstream [#31975](https://github.com/sgl-project/sglang/pull/31975).
- **`return_logprob` now works under DSPARK.** Stock v0.5.16 rejects it outright ("DSpark speculative decoding does not support return_logprob yet"). Upstream [#33459](https://github.com/sgl-project/sglang/pull/33459) added this for DFlash three days before we needed it, and deliberately left DSpark rejected — there's no server-level DSpark test upstream to validate it against, not an architectural obstacle. We backported #33459 and wrote the ~15-line DSpark extension it was missing (chain-draft accept indices are a plain `arange`, so no kernel changes were needed). Reports the target model's temperature-scaled distribution at each position, pre-top_k/top_p truncation — useful if you're diagnosing sampling behavior and want to see what the model actually assigned probability to, not just what survived truncation. Entirely opt-in: gated behind the request's own `return_logprob` flag, and every line of the patch sits inside that check, so a deployment that never sets the flag runs identically to before, including cost — we verified this by reading the diff, not just testing the happy path.

## 2026-08-07 update: depth-5 root cause fixed, gamma 7, structured outputs

Nine patches join the set (rows at the bottom of the [patch table](#patches)) and the serving shape changes. The headline: the draft-depth-5 corruption is root-caused and fixed, so draft depth stopped being a safety constraint and became a throughput knob. We now run depth 7 (DeepSeek's recipe value) with a profiled SPS cost table under compact ragged verify — the confidence-scheduled verify path that was listed as rejected in earlier revisions of this README.

What the new patches add, beyond the depth fix:

- Structured outputs (`json_schema` / `regex` / `ebnf` / `structural_tag`, and `tool_choice: required`) now work under speculative decoding — previously HTTP 400. Grammar requests de-fold the accept epilogue for their batch, a modest per-batch cost; traffic without grammars is unaffected.
- Long generations no longer hit a ~280K-token single-request ceiling: SWA KV was never evicted on the spec path (#33805). Validated with a 309K-token single generation.
- Tool-schema prompt encoding now byte-matches the checkpoint's reference encoder (#33568) — pydantic serialization was leaking unset defaults like `strict: false` into the rendered prompt.
- DP dispatch learned routing-key affinity (#31170): keyed multi-turn conversations pin to the DP rank holding their radix-cache prefix. With a prefill delayer (#31835/#32880) holding large prefills while small requests queue, resume storms stopped starving interactive traffic.

Measured 2026-08-07 on this config, real prompts at bs=1: 102-112 tok/s on prose, 141-184 on content-heavy generations (code, tables — draft accepts run higher there). Aggregate: 1,276 out tok/s at conc16, 2,227 at conc64. The composed gamma-7 config trades ~7% of conc64 throughput against gamma-4 for +25% at bs=1 — we take that trade for interactive agent traffic; run depth 4 without the SPS table if aggregate is all you care about. Multi-hundred-K-token session resumes prefill at 4.1K tok/s cold, and we see radix prefix-cache hits up to 569K tokens on resume with the affinity dispatch.

### Regenerating the SPS table

`sps/dspark_sps_g7.json` is the gamma-7 SPS additive cost table the compose file mounts; compact verify uses it to price verify-row counts. It was profiled at this exact TP4/DP4 topology and depth. If you change the draft depth, card count, or parallel layout, regenerate: boot the server with `SGLANG_DSPARK_ENABLE_SPS_RECORD=1`, `SGLANG_RAGGED_VERIFY_MODE=compact` and `SGLANG_SIMULATE_ACC_LEN=1.0`, then run

```sh
python -m sglang.benchmark.dspark_sps_profiler all \
    --base-url http://localhost:8000 \
    --fracs 0.125 0.25 0.375 0.5 0.625 0.75 0.875 1.0 \
    --batch-size 1 2 4 8 16 24 32 40 48 56 64
```

and point `--speculative-dspark-sps-table-path` at the emitted JSON.

## 2026-08-06 update: faster prefill

The patch set now carries two additions past the published image: a backport of open PR [#29927](https://github.com/sgl-project/sglang/pull/29927) (the SM120 prefill stack) and a completion patch that puts the #32183 backport on the code path v0.5.16 actually executes. Together with an sgl-deep-gemm bump in the Dockerfile (0.1.4.post1 → 0.1.5.post1, the version #29927 was developed against) and three env vars in the compose file, single-request prefill improves 19–25% at 256–512K contexts and TTFT drops 16–20%. Decode is unchanged (bs=1 within 4%, conc64 +2%).

| context, single request | published image | this repo |
|---|---|---|
| 64K | 10.7 s TTFT / 5,747 tok/s | 9.7 s / 6,287 |
| 256K | 61.1 s / 4,234 | 48.8 s / 5,283 |
| 512K | 143.7 s / 3,626 | 120.5 s / 4,315 |

The updated stack passed the same ship gate as the published image: 5 cold launches under the bursty repro protocol below, 0 corruption events across 11,187 requests, 8/8 streaming truncation probes complete.

This shipped as tag `:2026-08-06.2`, digest `sha256:b4f21873370080c5b996d38cb82d6005aae9c10e50cda644b2ecbf912b0029aa` (`:latest` has since moved on to the 2026-08-07 stack). The 2026-08-06 image remains at `:2026-08-06` — note the compose/env recipe from this update on aborts at boot on that older build (its DeepGEMM predates SM120 support), so keep compose and image in step.

One thing the DeepGEMM bump does not unlock: its FP4 grouped MoE GEMM still fails on SM120 inside DeepGEMM's own warmup (CUDA 719 at DSv4 per-rank shapes), so the MoE runner stays `flashinfer_mxfp4` and the remaining piece of #29927's recipe waits on a DeepGEMM fix.

## Run the prebuilt image

The image is public, so there's no build step:

```sh
docker pull ghcr.io/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000:latest
```

`:latest` tracks `main`; date tags (e.g. `:2026-08-06`) pin a specific build. It's the exact build the [2026-08-07 update](#2026-08-07-update-depth-5-root-cause-fixed-gamma-7-structured-outputs) numbers came from; older benchmark sections below state the shape they were measured at.

The weights are not in the image. Download the ~158 GB checkpoint and mount it read-only; the commands below assume `/models/DeepSeek-V4-Flash-0731` on the host:

```sh
hf download deepseek-ai/DeepSeek-V4-Flash-0731 \
    --local-dir /models/DeepSeek-V4-Flash-0731
```

Minimal `docker run` with the validated shape. The flags mirror [`docker-compose.example.yml`](./docker-compose.example.yml); that file is canonical if the two ever differ, and it documents why each flag is set. One file comes from the repo rather than the image: the SPS cost table (`sps/dspark_sps_g7.json`) — clone the repo or fetch that file before running:

```sh
docker run -d --name sglang \
  --gpus '"device=0,1,2,3"' --ipc=host --shm-size 32g \
  -p 8000:30000 \
  -v /models:/models:ro \
  -v "$PWD/sglang-cache:/root/.cache" \
  -v "$PWD/sps:/sps:ro" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS=1024 \
  -e SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=0 \
  -e SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  -e SGLANG_OPT_DEEPGEMM_HC_PRENORM=1 \
  -e SGLANG_RAGGED_VERIFY_MODE=compact \
  --entrypoint python3 \
  ghcr.io/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000:latest \
  -m sglang.launch_server \
  --model-path /models/DeepSeek-V4-Flash-0731 \
  --served-model-name deepseek-v4-flash \
  --host 0.0.0.0 --port 30000 \
  --tp-size 4 --dp-size 4 --enable-dp-attention --enable-dp-lm-head \
  --ep-size 4 \
  --trust-remote-code \
  --mem-fraction-static 0.85 \
  --context-length 1048576 \
  --swa-full-tokens-ratio 0.1 \
  --max-running-requests 256 --cuda-graph-max-bs 64 \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend flashinfer_mxfp4 \
  --speculative-algorithm DSPARK \
  --speculative-attention-mode decode \
  --speculative-dspark-block-size 7 \
  --speculative-dspark-sps-table-path /sps/dspark_sps_g7.json \
  --disable-custom-all-reduce \
  --chunked-prefill-size 4096 \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --enable-cache-report \
  --default-chat-template-kwargs '{"thinking": true}' \
  --load-balance-method prefix_affinity \
  --prefix-affinity-fallback round_robin \
  --enable-prefill-delayer \
  --prefill-delayer-max-delay-passes 8 \
  --prefill-delayer-token-usage-low-watermark 0.5
```

For anything long-lived, use the compose file instead (healthcheck, restart policy, JIT-cache persistence notes). It references the local build tag, so retag the pulled image first:

```sh
docker tag ghcr.io/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000:latest \
    sglang:v0.5.16-dsv4-sm120
docker compose -f docker-compose.example.yml up -d
```

First boot takes 10–15 minutes (JIT kernel compile plus flashinfer autotune); the compose healthcheck allows for it. The OpenAI-compatible API lands on `:8000`.

Send `temperature 1.0 / top_p 1.0` from clients. That's DeepSeek's calibration for this checkpoint; lower temperatures drive repetition loops.

## Hardware

| | |
|---|---|
| GPUs | 4× NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB (SM120 / GB202) |
| Interconnect | no NVLink; each GPU on its own PCIe gen5 x16 root port, all TP traffic crosses the CPU fabric |
| Host RAM | ≥ 128 GB recommended (the ~158 GB checkpoint is mmap'd) |
| Driver / CUDA | 595-server-open / CUDA 13.0 (`cu130` base image) |

On this topology TP=4 wins aggregate throughput and TP=2 wins bs=1 latency (fewer PCIe hops). bs=1 decode is interconnect-latency bound, not bandwidth bound. EP4 helps bs=1 by shrinking the MoE all-reduce. `nvidia-smi topo -m` shows `NODE` for every pair on this box.

## Building the image yourself

Equivalent to pulling the prebuilt one; the build is deterministic given the pinned base image and patch set. `.github/workflows/build-image.yml` automates build+push on a GitHub-hosted larger runner (`ubuntu-8core-300gb`, 300 GB disk) — no self-hosted infrastructure needed.

```sh
git clone https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000
cd deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000
docker build -t sglang:v0.5.16-dsv4-sm120 .

# put the DeepSeek-V4-Flash-0731 checkpoint under /models, then:
docker compose -f docker-compose.example.yml up -d
```

## Measured performance

`sglang.bench_serving`, random dataset, measured 2026-08-07 on the current shipped config (γ=7, compact ragged verify, the profiled SPS cost table, prefix-affinity dispatch, prefill delayer — everything in the [2026-08-07 update](#2026-08-07-update-depth-5-root-cause-fixed-gamma-7-structured-outputs)), fresh server boot for a clean cache. Numbers are output tok/s unless noted.

Real-prose bs=1 (not the synthetic random dataset): 102–112 tok/s on prose, 141–184 on content-heavy generations — see the 2026-08-07 update for that measurement and the caveat below on why it differs from the random-dataset number.

One caveat you should not skip: synthetic prompts flatter spec decode. Random-token prompts drive the model into highly predictable continuations, which DSPARK predicts almost perfectly — treat the random-dataset decode figures below as optimistic relative to real agentic traffic, where accept length runs lower on reasoning-heavy prose and higher on code/tool output. The bs=1 real-prose numbers above are the honest single-stream figures.

Prefill runs ~5.4K tok/s at 90K ctx and stays roughly flat to large context with the indexer-threshold env set (see the compose file). Without it, prefill decays to ~2K tok/s at large context because every DP prefill chunk falls back to a paged-gather kernel.

## Concurrency and operating points

Concurrency sweep on this exact image and config, 1024-in / 512-out unless noted, `num_prompts = 6×C`, fresh server boot. Random dataset, so the synthetic-prompt caveat above applies to the absolute decode numbers; the scaling shape is the point here.

| C | out tok/s | total tok/s | TTFT mean | TTFT P99 | ITL mean |
|---|---|---|---|---|---|
| 1 | 218 | 653 | 164 ms | 178 ms | 4.3 ms |
| 8 | 798 | 2,394 | 353 ms | 966 ms | 8.6 ms |
| 16 | 1,288 | 3,865 | 382 ms | 961 ms | 11.1 ms |
| 32 | 1,823 | 5,470 | 388 ms | 1.10 s | 15.8 ms |
| 64 | 2,461 | 7,382 | 566 ms | 2.12 s | 23.8 ms |
| 96 | 3,196 | 9,587 | 577 ms | 1.79 s | 27.3 ms |
| 128 | 3,560 | 10,680 | 663 ms | 2.34 s | 32.9 ms |
| 192 | 3,457 | 10,370 | 1.16 s | 6.64 s | 51.3 ms |
| 256 | 3,236 | 9,707 | 5.22 s | 24.7 s | 65.4 ms |

The knee is sharper than the previous γ=4 config: 96→128 still scales (+11.4% throughput), but past 128 throughput actively *regresses* — 128→192 is −2.9%, 192→256 is −6.4% — while TTFT grows 7.9× and ITL doubles. `--max-running-requests` is still 256, and it only just engages at C=256, so the falloff past 128 isn't the request cap; it's more likely the added dispatch/delayer/compact-verify bookkeeping starting to cost more than it saves once queue depth is very high, though we haven't isolated which piece. **C=32–64 remains the sweet spot for interactive agent work** (ITL 16–24 ms, TTFT ≤0.6 s), and **C=128 for max aggregate** — past 128 you're paying real latency for negative throughput, not just diminishing returns.

Long context moves the knee, same as before, but the absolute numbers improved. At 8192-in / 512-out: C=32 gives 545 out tok/s, TTFT 2.90 s mean / 16.1 s P99, ITL 52.6 ms mean; C=128 gives 723 out tok/s, TTFT 4.58 s mean / 33.3 s P99, ITL 167 ms mean — both TTFT figures well under the old γ=4 config's 4.0 s / 18 s and 11.1 s / 70 s at the same concurrency, consistent with the prefill-stack gains in the updates above. The regime is still prefill-bound and decode still stalls behind prefill chunks (`--chunked-prefill-size 4096` is 1024 per DP rank) — this is the strict prefill-first scheduling tracked upstream in [sglang#32549](https://github.com/sgl-project/sglang/issues/32549); we reproduced it as a global stall under DP attention (a decode victim on a rank with no prefill freezes for the same duration as one sharing a rank with the prefill), not a per-rank contention effect. No fix or knob avoids it today short of bounding concurrency. Practically: keep effective concurrency ≤32 for cold large contexts; warm sessions fare better via radix-cache prefix hits.

## Known issues

| # | issue | status / workaround |
|---|---|---|
| 1 | **DSPARK draft depth γ=5 corrupted output on SM120 — root-caused, fixed in this image.** At γ=5 generations garbled under real load: token loops, word salad, `</think>` leaking into content, a broken spec-decode greedy invariant. Root cause (found 2026-08-07): the SM120 mHC combine fallback ran a reduction inside the NCCL symmetric-memory context, so its transients intermittently aliased in-flight collective buffers — an allocation-context bug, not arithmetic, which is why it was shape-dependent and stochastic per launch. The #29927 hc_combine kernel carried in this stack replaces that fallback and fixes it as a side effect; draft depth is now a throughput choice, and this recipe runs 7 (DeepSeek's recipe value). If you're not taking #29927 wholesale, we filed the minimal standalone fix as [sglang#34021](https://github.com/sgl-project/sglang/pull/34021). Investigation trail and resolution: [sglang#33800](https://github.com/sgl-project/sglang/issues/33800). Measured on SM120; other archs may differ. Full history + repro protocol below. | fixed here (hc_combine via `pr29927-notest.diff`), or take the standalone [#34021](https://github.com/sgl-project/sglang/pull/34021). On stock v0.5.16 or upstream `main` without either, γ=5 — the value inferred when the flag is omitted — still corrupts: pin a different depth there |
| 1b | **Assistant prose is truncated mid-sentence when a tool call follows (streaming only).** The DeepSeek streaming detector drops normal text that shares a delta with the DSML tool-call opener; speculative decoding makes multi-token deltas common, so it fires often. Measured on the unpatched image with a preamble-forcing prompt: **4/8 streaming responses cut mid-sentence** (sometimes empty), while non-streaming was 8/8 complete. | fixed by `dsv4-streaming-preamble-fix.diff` in this repo (extends upstream [#31786](https://github.com/sgl-project/sglang/pull/31786) to every DSML marker form): **0/8 cut** |
| 2 | **flashinfer must be exactly 0.6.15.post1** on this base. 0.6.16.post1 segfaults v0.5.16 CUDA-graph capture on SM120 (tested). | pinned in the Dockerfile |
| 3 | **Grammar-constrained decoding under DSPARK — fixed in this image.** Stock v0.5.16 returns HTTP 400 for `tool_choice: required` / strict `json_schema` with spec decode on. | fixed by `pr30096-family-notest.diff`: `json_schema`, `regex`, `ebnf` and `structural_tag` all work under DSPARK. Grammar requests de-fold the accept epilogue for their batch (modest per-batch cost); requests without grammars are unaffected |
| 4 | **`repetition_penalty` was silently ignored under DSPARK verify — fixed in this image.** Even with #33531 applied — that PR restores only the *additive* penalties — the multiplicative penalizer rode a dense-fallback branch whose zeros buffer annihilates any scale (`where(0<0, 0*s, 0/s)` is 0 regardless of scale). Verified pre-fix: `repetition_penalty 1.3` stopped a repetition probe with spec off, did nothing with spec on. | fixed by `dsv4-spec-scaling-penalties.diff`: applies the multiplicative penalty on the real verify logits the same way `eagle_utils.verify` does, in `additive → scaling → logit_bias` order. `frequency_penalty` / `presence_penalty` remain a valid alternative either way |
| 5 | **MoE runner must be `flashinfer_mxfp4`** for this checkpoint on SM120: default triton runner crashes ("Hidden size mismatch"), `flashinfer_trtllm` corrupts FP4 output (sglang#26324). | pinned in the compose |
| 6 | **Custom all-reduce fails CUDA-graph capture** on PCIe GPU pairs (sglang#11957 class). | `--disable-custom-all-reduce` |
| 7 | **The SM120 page-split kernel does 32-bit offset arithmetic** — `page_idx * stride` wraps at page_idx ≈ 57,359 (dst side), reachable at ~3.67M tokens/rank on the pristine byte-offset stride (this stack's u64-lane rewrite from #29927 pushes that out to ~29.4M, 8.9x relief, but the site itself was still int32). A wrapped, sign-extended offset lands the load/store ~2GiB outside the buffer: an IMA if unmapped, or a silent stray write into adjacent GPU allocations if mapped. Filed with hardware validation (the exact wrap reproduced in isolation, plus a <1% perf-cost check on the int64 promotion): [sglang#34025](https://github.com/sgl-project/sglang/issues/34025) / [sglang#34027](https://github.com/sgl-project/sglang/pull/34027). | fixed in this stack via the #29927 u64-lane rewrite (8.9x relief, not a full fix); the standalone fix is #34027 |
| 8 | **Scheduler livelock on cached-prefix resumes under LPM — fixed in this image.** Distinct from #33805 above (that one is eviction; this one is admission). `_swa_budget_for_req` charged a resume the full sliding-window cost even though its window was already funded by its locked radix-cache prefix; at a ~2-window pool the recheck rejects it forever, spinning the scheduler at 100% CPU while the GPU idles. Needs hybrid SWA + `--schedule-policy lpm` + a cached-prefix resume — this recipe's exact shape, and prefix-affinity dispatch (2026-08-06) makes it more likely to trigger by pinning conversations onto their prefix-owning rank. | fixed by backporting merged [#32379](https://github.com/sgl-project/sglang/pull/32379) + [#32700](https://github.com/sgl-project/sglang/pull/32700) |

Levers we tried and rejected, so you don't re-try them on this hardware: `--enable-flashinfer-allreduce-fusion` (SM90/SM10x only, crashes), `--enable-quant-communications` (NPU only), `--enable-torch-symm-mem` ("Device capability 12 not supported"), NCCL P2P via IOMMU (engages but net-negative for decode latency here). One earlier rejection has graduated: `SGLANG_RAGGED_VERIFY_MODE=compact` (pre-#32467 it IMAs at graph capture) is now what this recipe serves — with #32467 plus the `dsv4-compact-gamma-runtime` patch it is capture-safe at every depth we run, and it is what makes the SPS table do anything.

## The draft-depth corruption boundary (issue 1, in full)

Resolved 2026-08-07 — see Known issues #1 for the root cause (mHC combine fallback allocating its reduction transients inside the NCCL symmetric-memory context), [sglang#33800](https://github.com/sgl-project/sglang/issues/33800) for the investigation and [our resolution comment](https://github.com/sgl-project/sglang/issues/33800#issuecomment-5221544765) for the summary, and [sglang#34021](https://github.com/sgl-project/sglang/pull/34021) for the standalone fix. Everything below is the measurement record that got there, kept because the repro protocol transfers to any stochastic spec-decode corruption hunt, and because the boundary map is what falsified every cheaper hypothesis.

Spec decode is supposed to be distribution-preserving, so any temp-0 divergence between spec-on and spec-off is a verify-path mis-commit, not a sampling artifact. What we measured, all on this hardware:

| arm | base | γ | verify rows | verdict |
|---|---|---|---|---|
| this stack | v0.5.16 | 3 | 4 | **clean** — 0 events / 10,885 req (5 cold launches) |
| **this stack (shipped)** | v0.5.16 | **4** | **5** | **clean — 0 events / 11,040 req (5 cold launches)** |
| this stack | v0.5.16 | 5 (inferred) | 6 | **dirty** — 10 events / 2,148 req |
| this stack | v0.5.16 | 5 (explicit) | 6 | **dirty** — 7 events / 2,138 req |
| this stack | v0.5.16 | 6 | 7 | **clean** — 0 events / 2,282 req |
| this stack | v0.5.16 | 7 | 8 | **clean** — 0 events / 2,198 req |
| + #32277 clamp backport | v0.5.16 | 5 | 6 | dirty 5/5 |
| upstream `main` @ 211ee642 + rebased stack | main 2026-08-05 | 5 | 6 | **dirty 5/5** — live upstream, not an artifact of this backport stack |

The γ=3 and γ=4 rows are 5-cold-launch arms; γ=5/6/7 are single-launch screens of the same 4-phase load (~2.1–2.3K req), where the γ=5 control produced 10 events. A zero there is a strong signal, not a small-sample artifact.

Our working hypothesis at the time — a native-block-size specialised path, since γ=5 is the checkpoint's native block size and its immediate neighbours were clean — turned out wrong: the confirmed mechanism is the mHC combine fallback's transient allocation landing in the NCCL symmetric-memory pool, where whether it aliases an in-flight collective buffer depends on allocation timing and shape, and γ=5's shapes happened to line up. A useful reminder that a razor-sharp reproduction boundary does not imply a specialised code path. It was at least not a capacity, window, or ring bound — we ruled those out by measurement, not argument: c4 compress-state ring capacity (doubling it changed nothing, 32 events / 10,209 req), verify window vs compress ratio (γ=4 and 6 cross the same boundaries and are clean), NaN logits, KV-store padding, the #32277 sentinel clamp, CUTLASS-vs-Triton attention dispatch, and the config inference path (explicit γ=5 is equally dirty).

Supporting evidence:

- Greedy-invariant repro (~10 min, no benchmarks): boot with and without `--speculative-*` at the same shape, send identical prompts at `temperature: 0`, diff. At corrupting shapes the spec-on output is garbage while spec-off is flawless.
- [sglang#32183](https://github.com/sgl-project/sglang/pull/32183) (verifier state rewrite window, `kMaxMTPDraftTokens=4` vs γ+1=6 verify rows) is the closest upstream fix and is necessary but insufficient: with the backport applied and instrumented, `verify_width=6` demonstrably reaches the patched plan kernel, and γ=5 still corrupts. The ≤4-row assumption is broken somewhere one level deeper. ([sglang#33872](https://github.com/sgl-project/sglang/pull/33872), open independently, targets the same class from a different angle — worth cross-reviewing both if you're touching this path.)
- External corroboration: [sglang#32666](https://github.com/sgl-project/sglang/issues/32666) reports the same boundary on a different backend: depth 5, 23/24 runs corrupt; depth 3, 0/607.
- A NaN tripwire (sanitize-nan-logits ported into the DSPARK verify path) fired zero times across all corrupting launches. The poisoned logits are finite; output classification, not NaN scrubbing, is the right detector.

### Repro protocol (and why easier tests lie)

Two things that do not reproduce this bug:

- **Single-launch test batteries.** The fault is stochastic per server launch. A config can pass a full correctness battery on one boot and corrupt on the next. Anything less than ~5 cold launches per arm is noise.
- **Steady-concurrency soak.** Two 45-minute steady-load soaks (~8K requests) came back clean on a config that then failed 5/5 under bursty load. High accept rate with clean output also occurs, so accept-rate drift is not a usable signature either.

What does reproduce it, 5/5: per arm, 5 cold launches × ~12 min of bursty load each (phases of 3 min @ 4 workers, 3 min @ 20, 2 min @ 2, 4 min @ 14) of streaming chat completions with thinking enabled (`chat_template_kwargs: {thinking: true}`, high reasoning effort), ~20-tool schemas, multi-turn conversations. Score outputs with a salad classifier: U+FFFD replacement chars, punctuation density, single-char spray, trigram loops. The batch-shape sweeps from burst transitions + streaming + thinking-on are what single-shape steady load never exercises.

## Patches

All patches apply to `lmsysorg/sglang:v0.5.16-cu130-runtime`. `prNNNNN-notest.diff` files are unmerged-at-pin-time upstream PR diffs, authorship belongs to their respective PR authors; test hunks stripped where the runtime image lacks the test tree. Paths are rewritten where v0.5.16 predates upstream's kernel-tree restructuring (`kernels/jit/csrc` ↔ `jit_kernel/csrc` etc.); details in each diff header.

| patch | upstream | what it fixes |
|---|---|---|
| `dsv4-spec-scaling-penalties.diff` | ours — upstream-PR candidate | `acc_scaling_penalties` (the multiplicative family — `repetition_penalty` is the only one) never reached DFlash/DSpark verify logits: the fast path never read it, and the dense-fallback branch folded it into a zeros buffer that annihilates any scale. Adds `apply_scaling_penalties` on the real verify logits, ordered `additive → scaling → logit_bias` as `apply_logits_bias` does off-spec, broadcasting `[bs, vocab]` over the block instead of `repeat_interleave`. Also closes `verify_logits_adjustments_are_noop` so a pending scaling penalty can't ride DSpark's folded greedy epilogue past the adjustment. Fixes known issue 4. Covered by a bundled CPU-only test exercising `apply_scaling_penalties` at 3-D tensor rank — untested by any upstream call site |
| `dsv4-c4-ring-depth-scale.diff` | ours — not yet filed | makes the c4 compress-state ring honour draft depth (it was a constant 16 while the SWA ring already scales with `speculative_num_draft_tokens`). Hardening only — measured **not** to fix issue 1; kept because a depth-independent ring is wrong on its face |
| `dsv4-compact-gamma-runtime.diff` | ours — [sglang#34023](https://github.com/sgl-project/sglang/issues/34023) / [sglang#34024](https://github.com/sgl-project/sglang/pull/34024) | the compact-verify confidence path viewed draft tensors by the checkpoint-native gamma instead of the runtime draft window, so any configured `--speculative-dspark-block-size` != native failed decode-graph capture with a shape error; derives the window from the tensor. Prerequisite for running depth 7 under compact — and until this fix, compact mode was only ever testable at the one depth known to corrupt on SM120 (issue 1), so the two bugs were masking each other |
| `dsv4-store-padding-guard.diff` | ours — [sglang#33816](https://github.com/sgl-project/sglang/pull/33816) | `store.cuh` fused KV-store kernels skip padded slot-0 writes (implements the kernel's own documented intent) and fix a latent negative-page OOB **write** when the SWA LUT yields `-1`. Memory-safety hardening; verified not the cause of issue 1 |
| `dsv4-streaming-preamble-fix.diff` | ours — [sglang#33813](https://github.com/sgl-project/sglang/pull/33813), extending [#31786](https://github.com/sgl-project/sglang/pull/31786) | streaming detector returned no normal text on the tool-call branch, discarding assistant prose that shared a delta with the DSML opener. Upstream's fix covers `<｜DSML｜tool_calls>`; V4 also opens with a bare `<｜DSML｜invoke`, so this covers every marker form plus trailing partial-tag prefixes. Fixes known issue 1b |
| `pr33805-notest.diff` | [#33805](https://github.com/sgl-project/sglang/pull/33805) OPEN (ormandj) | SWA KV eviction (and the `decode_batch_idx` tick that gates it) never ran on the dflash-family spec path, so hybrid-SWA models kept SWA KV for every generated token: ~280K single-request generation ceiling on our pools, then retraction livelock under concurrent long generations. Hunk re-anchored for v0.5.16 |
| `pr33795-notest.diff` | [#33795](https://github.com/sgl-project/sglang/pull/33795) MERGED | missing `synchronize()` before the TP barrier in the CUDA-graph runner backends (full + piecewise) on a rank-divergent path. Already running in production; this repo's patch set had gone stale by one file — added here for parity, no serving-config change |
| `pr33568-notest.diff` | [#33568](https://github.com/sgl-project/sglang/pull/33568) OPEN | tool schemas were rendered into the prompt with pydantic-default noise (`strict: false` etc.); `exclude_unset` + `by_alias` serialization makes the encoding byte-match the checkpoint's reference encoder |
| `pr33531-notest.diff` | [#33531](https://github.com/sgl-project/sglang/pull/33531) OPEN | verify path reads a renamed-away attr → ALL sampling penalties silently dead under spec decode on stock v0.5.16. Restores the additive ones (frequency/presence/min_new_tokens); hunks re-derived for v0.5.16. The multiplicative gap is closed separately by `dsv4-spec-scaling-penalties.diff` above (known issue 4) |
| `pr33459-notest.diff` | [#33459](https://github.com/sgl-project/sglang/pull/33459) MERGED 2026-08-05 | adds `return_logprob` support for DFlash spec decode — reports the target model's temperature-scaled distribution per position (pre-truncation), via the existing EAGLE/NGRAM `compute_spec_v2_logprobs` machinery. Deliberately left DSpark rejected upstream (no server-level DSpark test to validate it against, not an architectural obstacle) |
| `dspark-return-logprob.diff` | ours — extends #33459 to DSpark; upstream-PR candidate | removes DSpark's `return_logprob` rejection and wires the same `compute_spec_v2_logprobs` call after `accept_and_finalize`. Chain-draft accept indices are a plain `arange` over the strided verify rows, so no kernel changes are needed. Gated entirely behind the request's `return_logprob` flag; verified every added line sits inside that check, so cost is zero unless a client asks for it |
| `dspark-sm120-decode-dispatch.diff` | ours — [sglang#33407](https://github.com/sgl-project/sglang/pull/33407) | DSPARK crashes at warmup on SM120: draft/verify batches with non-bucket indexer topk (192) fall through to the prefill kernel's `num_tokens > 64` assert. Pads indices to the next instantiated CUTLASS decode bucket with `-1` skip sentinels (scan capped via `topk_length`), Triton fallback for shapes that remain non-dispatchable. Same failure family as [#33134](https://github.com/sgl-project/sglang/issues/33134) (DGX Spark, sm_121) |
| `pr33098-notest.diff` | [#33098](https://github.com/sgl-project/sglang/pull/33098) MERGED | DSpark draft ForwardBatch misses `original_global_num_tokens_cpu` + non-padded token counts under `--enable-dp-attention` → scheduler crash on first request. **Mandatory for DP+DSPARK** |
| `pr32880-notest.diff` | [#32880](https://github.com/sgl-project/sglang/pull/32880) MERGED 2026-08-03 | delayer "all"-branch delay bounded by `max_delay_passes` (saturated engines could delay forever); the `max_prefill_bs` high-watermark decays 0.998/pass instead of ratcheting for the process lifetime. scheduler.py hunks re-anchored for v0.5.16 |
| `pr32700-notest.diff` | [#32700](https://github.com/sgl-project/sglang/pull/32700) MERGED 2026-08-06 | restricts the SWA chunk-cap escape hatch to genuine head-of-line livelock (adds a "never fits at all" check); today it also fires on merely transient pressure, which admits into decode headroom and forces running requests to retract. Companion to `pr32379-notest.diff` below, applied after it |
| `pr32686-notest.diff` | [#32686](https://github.com/sgl-project/sglang/pull/32686) OPEN | DeepGEMM JIT warmup could size its probe GEMMs past the free-memory budget (the reducer had a hard 4096-M floor and no skip path); picks the largest M within budget, or skips the shape with a warning |
| `pr32467-notest.diff` | [#32467](https://github.com/sgl-project/sglang/pull/32467) OPEN | missing `__syncthreads()` race in `plan_compress_prefill_kernel0` → ragged extend misdetected as MTP-uniform → `ragged_id` overrun → illegal memory access at decode-graph capture (shape-dependent) |
| `pr32379-notest.diff` | [#32379](https://github.com/sgl-project/sglang/pull/32379) MERGED 2026-07-25 | SWA admission livelock on cached-prefix resumes: `_swa_budget_for_req` charges a full sliding window to a resume already funded by its locked radix-cache prefix, so a ~2-window pool rejects it forever under `--schedule-policy lpm` — scheduler spins at 100% CPU, GPU idle. Needs hybrid SWA + LPM + a cached-prefix resume (this recipe's shape); prefix-affinity dispatch makes resumes hit their prefix-owning rank far more often, raising exposure. Fixes known issue 8 |
| `pr30096-family-notest.diff` | [#30096](https://github.com/sgl-project/sglang/pull/30096) + [#32393](https://github.com/sgl-project/sglang/pull/32393) + [#32409](https://github.com/sgl-project/sglang/pull/32409), all MERGED, consolidated + re-anchored to v0.5.16 | grammar-constrained decoding (`json_schema` / `regex` / `ebnf` / `structural_tag`) under DSPARK/DFLASH spec: grammar requests de-fold the accept epilogue for their batch and apply vocab masks across verify rows. Fixes known issue 3 |
| `pr32332-notest.diff` | [#32332](https://github.com/sgl-project/sglang/pull/32332) OPEN | DSML streaming-detector buffer poisoning → garbled/duplicated/truncated tool-call arguments + error flood behind OpenAI-compatible proxies |
| `pr32320-notest.diff` | [#32320](https://github.com/sgl-project/sglang/pull/32320) MERGED | FlashMLA SM120 page-split rewrote the ENTIRE KV pool every decode step; touched-page mask only copies pages referenced this step. Biggest single decode win in this stack (conc32 +26% measured on an earlier non-DP variant) |
| `pr32277-notest.diff` | [#32277](https://github.com/sgl-project/sglang/pull/32277) MERGED | clamps all-sentinel DSpark draft rows to token 0 in `_online_combine_kernel` (they otherwise emit an out-of-range token id into verify), plus NaN guards in the reject-sampling path. Measured **not** to fix known issue 1, kept as correctness hardening |
| `pr32183-notest.diff` | [#32183](https://github.com/sgl-project/sglang/pull/32183) OPEN | DSpark verifier compressed-KV rewrite window capped at 4 draft tokens regardless of verify width → stale state in verify rows. Necessary but **not sufficient** for issue 1 (see above) |
| `pr32183-hipradix-completion.diff` | ours — v0.5.16-specific, no upstream counterpart | upstream #32183 threads `verify_width` only through `deepseek_v4_backend.py`, but the live raw-verify path on v0.5.16 is the hip_radix backend variant, where it still defaulted to 0 and the write plan kept dropping verifier rows at depth ≥ 4. Without this the row above never executes on the serving path |
| `pr32167-notest.diff` | [#32167](https://github.com/sgl-project/sglang/pull/32167) OPEN | tool calls completing in the final streamed delta delivered with empty arguments (common with spec decode) |
| `pr31975-notest.diff` | [#31975](https://github.com/sgl-project/sglang/pull/31975) MERGED 2026-07-22 | closes a second escape into the same buffer-poisoning loop as `pr32332-notest.diff` above: `partial_json_parser.fix_fast()` can raise a bare `AssertionError` on some partial inputs, which sails past both handlers into the streaming catch-all. Different file, composes cleanly with the existing fix |
| `pr31835-notest.diff` | [#31835](https://github.com/sgl-project/sglang/pull/31835) MERGED 2026-07-21 (missed the v0.5.16 branch point) | PrefillDelayer negotiates only after the KV-budget admission checks, and mid-chunk ranks report prefillable — the old placement made storms read "mixed" and hold queued small requests |
| `pr31170-notest.diff` | [#31170](https://github.com/sgl-project/sglang/pull/31170) OPEN | `prefix_affinity` DP load-balance method: requests keyed by the `x-smg-routing-key` header map to the rendezvous-(HRW-)hashed live rank so multi-turn conversations hit their radix-cache prefix, with a load-skew overload guard; keyless traffic defers to the configured fallback. server_args hunks re-derived for v0.5.16. **Superseded on the guard's load metric by `dsv4-prefix-affinity-skew-by-requests.diff` below** |
| `dsv4-prefix-affinity-skew-by-requests.diff` | ours — upstream-PR candidate | The overload guard above fed itself resident KV-cache token count as "load": a rank steadily decoding one huge, long-lived context (e.g. 500K tokens) reads as many times the fleet-average token footprint despite having full compute/memory headroom, so it got rerouted away from — and lost the radix-cache prefix of — its own long-running session on every subsequent turn, forcing repeated full re-prefills of exactly the contexts affinity exists to protect. Every production system we found that combines cache-affinity routing with overload protection (sglang's own `sgl-router` cache-aware policy, AIBrix, llm-d, Ray Serve's `PrefixCacheAffinityRouter`, Mooncake) keys the skew check off request/queue count instead, treating memory occupancy as a separate admission ceiling for *new* requests — never a reason to reroute an *existing* pinned continuation. Fix: the guard's load signal is now live running+waiting request count (already tracked internally), not token footprint |
| `pr31017-notest.diff` | [#31017](https://github.com/sgl-project/sglang/pull/31017) MERGED | MoE top-k renormalization epsilon for degenerate rows |
| `pr31009-notest.diff` | [#31009](https://github.com/sgl-project/sglang/pull/31009) OPEN | think/tool structural tokens split across stream chunk boundaries leaking into content |
| `pr29927-notest.diff` | [#29927](https://github.com/sgl-project/sglang/pull/29927) OPEN | the SM120 prefill stack: batched sparse-MLA prefill for >64-row calls, chunked indexer metadata, u64-lane page-split, HC-prenorm dispatch, and the env switches the compose file enables (which also need the Dockerfile's sgl-deep-gemm bump). This backport gates the >64-row route on `topk == 512`: ungated, DSPARK's draft indexer (topk=192) lands in the prefill kernel and crash-loops the boot — upstream can't see this because `main` can't boot DSPARK on SM120 without #33407. Also the carrier of the Triton `hc_combine` kernel that fixes known issue 1 (the mHC combine fallback it replaces was the corruption source). Details in the diff header |
| `pr27199-notest.diff` | [#27199](https://github.com/sgl-project/sglang/pull/27199) OPEN | `GenerateReqInput.__getitem__`'s field allowlist dropped `routing_key` / `require_reasoning` when n>1 batches are sliced — companion correctness fix for the affinity dispatch |

Everything in this table, including the nine 2026-08-07 rows and the five 2026-08-08 rows, is in the published image. Retire each backport when it lands in an sglang release. The stack also rebases onto upstream `main` (the merged diffs drop, the flashinfer pin becomes upstream's own), but note that `main` still lacks #29927's hc_combine, so known issue 1 is live there.

## What here generalizes

The name promises one exact rig. These parts don't need it:

- **The draft-depth corruption (issue 1)** is fixed in this image, but the vulnerable pattern — a large transient allocated inside a symmetric-memory / collective-buffer context — is not specific to this card count, and any stack without the fix that infers the draft depth from the checkpoint sits at depth 5, the value we measured as broken. Independent reports match on other hardware ([sglang#32666](https://github.com/sgl-project/sglang/issues/32666), and the same phenotype under vLLM on the same GPUs in [rtx6kpro#53](https://github.com/local-inference-lab/rtx6kpro/issues/53)). Our root cause is measured on SM120; other archs may differ. Test your own depth before trusting any of us.
- **The patches** are per-bug, not per-rig. The SM120 dispatch fix, the streaming-detector fixes, and the store guard apply to 2× and 8× configs the same way; ormandj's 2×-card repo already carries overlapping fixes.
- **The pins** (flashinfer 0.6.15.post1 on this base; the DeepGEMM constraints) hold for Blackwell workstation silicon generally, not just four of them.
- **What doesn't travel:** every tuned number. TP4/DP4/EP4, mem-fraction, chunk size, the γ=7 choice and its SPS table, and all benchmarks are 4×-specific measurements. On different hardware, re-measure; the repro protocol above is the part you can reuse.

## Related work

- [ormandj/sglang-deepseek-v4-flash-sm120](https://github.com/ormandj/sglang-deepseek-v4-flash-sm120) — same model/framework/silicon on 2× RTX PRO 6000, TP=2. The lock-and-verify repo structure there is worth copying.
- [0xSero/deepseek-v4-flash-sm120](https://github.com/0xSero/deepseek-v4-flash-sm120) — the earliest SM120 recipe for this model family.
- [vllm#41834](https://github.com/vllm-project/vllm/pull/41834) — the SM12x/DSpark track on vLLM; also the source of the healthy accept-rate calibration (draft accept 0.1–0.3 is normal for this checkpoint — low accept is not by itself a corruption signal).

## License

Apache-2.0 (see `LICENSE`, `NOTICE`). Patches under `patches/` are derivative works of [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0); the unmerged PR diffs remain the work of their upstream authors.
