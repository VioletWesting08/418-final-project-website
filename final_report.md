---
layout: default
title: "15-418 Final Project Report"
---

# Chunked Recirculation: Optimizing Parallel Prefill for a Token-Serial Inference Technique

**Sarah Huang (sarahh2) and Gene Yang (geney)**  
15-418 Final Project Report · December 2026

[Project website](https://violetwesting08.github.io/418-final-project-website/)

## Abstract

Recirculation, proposed by Mozer et al. in 2026 [\[1\]](#reference-1), is a training-free inference method that, at every token, mixes a deeper layer's activation into a lower layer of the same token then recomputes the layers between them. This allows information to propagate downward across tokens: later tokens can read, at intermediate layers, information that earlier tokens only computed at greater depth, so state updates are no longer capped by the model's depth. This empirically improves prediction quality but makes the upper layers of each token depend on those of the previous tokens, so prefill becomes partly sequential. On Gemma 3 1B on an NVIDIA GB10, a 1024 token prefill goes from 64 ms to 17.4 s.
We restore most of the parallelism with two changes. *Chunking* processes K tokens per sequential step instead of one, making it an approximation of recirculation but giving large efficiency gains.
*Lower layer parallelism* runs the lower 21 layers in parallel over tokens. At K=64 the prefill takes 150 ms, 116x faster than serial recirculation and 2.3x the cost of ordinary prefill, while keeping 99% of recirculation's perplexity benefit. Even without chunking (K=1), where the output is the same as serial recirculation, lower layer parallelism alone gives a 3.13x speedup (5.57 s). Further attempts to reduce GPU kernel launch overhead (`torch.compile` and a hand-written upper stack) and cache copying did not provide meaningful speedups. Our deliverables are the chunked controllers and their tests, a benchmark and profiling harness, an interactive results explorer, and the poster.

## 1. Background

### 1.1 Recirculation

A decoder-only transformer passes each token's hidden state up through a stack of layers once. Recirculation [\[1\]](#reference-1) adds a second, partial pass per token without changing any weights. After a token's state leaves a late *source* layer, a small share of it is mixed back into the same token's state at an earlier *destination* layer, and the layers above the destination run again on the mixed state.

We use Gemma 3 1B IT [\[3\]](#reference-3), which has 26 layers numbered from zero, with source layer 25, destination layer 20 and feedback strength α = 0.04. For token t, let d<sub>t</sub> and s<sub>t</sub> be its first-pass outputs at the destination and source layers. The mixed state is
<a id="equation-1"></a>

**(1)** &nbsp; ŝ<sub>t</sub> = (‖d<sub>t</sub>‖₂ / ‖s<sub>t</sub>‖₂) s<sub>t</sub> &emsp; d<sub>t</sub><sup>mix</sup> = (1 − α) d<sub>t</sub> + α ŝ<sub>t</sub>

Note the token's logits still come from the first pass. The second pass changes only what *later* tokens can read through attention.

### 1.2 Data structures and operations

- **Hidden states.** Hidden states within a model while processing text are vectors of 1152 dimensions per token per layer. The progression of a hidden state over layers at a single token is called the residual stream; each layer of the model adds to the residual stream by processing the hidden state at the previous layer.
- **Key-value (KV) cache.** Each layer stores one key and one value per earlier token. Attention at token t reads the keys and values of the tokens before t in the same layer. This is the only way information moves between tokens.
- **The weights.** 51.2 MiB per layer in fp16, 1.3 GiB for all 26 layers. They are read-only.

Inference has two phases. Prefill processes the N prompt tokens and fills the KV cache. All prompt tokens are known in advance, so an ordinary transformer runs each layer once over all of them in parallel. Decoding then generates one token at a time, each reading the cache. Decoding is sequential anyways, so this report optimizes prefill. Its input is N token ids. Its output is the first-pass logits for every token and the KV cache that decoding continues from, which with recirculation holds first-pass entries for layers 0-20 and second-pass entries for layers 21-25.

### 1.3 Prefill serialization

Ordinary prefill is data-parallel across tokens: every layer processes all N tokens in one batched call, so a 1024 token prompt takes 26 layer calls. Recirculation breaks that. Token t+1's first pass through layers 21-25 must read token t's *second-pass* keys and values, and those exist only after token t's second pass. The reference implementation therefore processes one token per step:

```text
for t in 0 .. N-1:                      # one sequential step per token
    h = embed(token[t])
    for layer in 0 .. 25:               # first pass, reads the cache
        h = layer(h, cache[layer])
        cache[layer].append(keys and values of t)
    logits[t] = readout(h)
    m = mix(d_t, s_t)                   # Equation (1)
    for layer in 21 .. 25:              # second pass
        m = layer(m, cache[layer] without t)
        cache[layer].replace(t, keys and values from m)
```

[Figure 1](#figure-1) shows how we change this schedule for a four-token prompt. We run layers 0–20 once across all four tokens, then process layers 21–25 in two chunks of two. The second chunk reads the upper-layer KV entries from the first chunk's replay.

<a id="figure-1"></a>

![Layers 0–20 run once over four tokens. Two chunks then run the upper layers and replay them, with replayed KV entries passed to the next chunk.](figures/fig01-combined-schedule.png)

**Figure 1.** Chunked recirculation with lower layer parallelism for a four-token prompt

### 1.4 Naive implementation profiling

Serial recirculation is 273x slower than ordinary prefill, despite only requiring ≈ 31/26 times more arithmetic operations (because each token passes through 31 layer evaluations instead of 26). The sequential slowdown causes the other 229x slowdown ([Table 1](#table-1)). We measured kernel launches and durations with the PyTorch profiler on a 128-token prompt.

<a id="table-1"></a>

**Table 1.** Runtime and GPU kernel statistics for ordinary prefill and serial recirculation on the GB10

| Metric | Ordinary prefill | Serial recirculation |
| --- | --- | --- |
| Layer calls for 1024 tokens | 26 | 31744 |
| Tokens per layer call | 1024 | 1 |
| GPU kernel launches per token | 18.1 | 2689 |
| Median kernel duration | 1.76 µs | 1.06 µs |
| Share of wall time with a kernel running | 37.5% | 43.7% |
| Time for 1024 tokens | 63.8 ms | 17.4 s |

A layer call launches about 87 kernels no matter how many tokens it carries. Ordinary prefill shares those launches across the whole prompt, while serial recirculation pays them 31 times for every token. Each of its kernels processes a single token, which is why the median kernel is also shorter.

### 1.5 What can be parallelized

The dependencies in [Figure 1](#figure-1) have two properties that we exploit.

- **Layers 0-20 never read recirculated state.** Feedback enters at the output of layer 20. The inputs of the lower layers are known before the loop starts, so they are as data-parallel as ordinary prefill.
- **We can approximate full recirculation by updating chunks of tokens at a time.** If K tokens share a step, the sequential chain through layers 21-25 has N/K links instead of N.

## 2. Approach

### 2.1 Technologies and starting point

The code is Python on PyTorch 2.14.1 (CUDA 13.0 build) and Transformers 5.26.0, running `google/gemma-3-1b-it` in half precision (fp16) with scaled-dot-product attention at batch size 1. The hardware used is the NVIDIA GB10 in a DGX Spark: one GPU that shares unified memory with a 20-core Arm CPU. (Note: our milestone baseline was measured on a Google Colab L4, but all results in this report were re-measured on the GB10).

We started from the ModelCloud reproduction of Recirculation [\[2\]](#reference-2). Its serial Torch controller is our reference and our baseline. Everything else is our implementation (two new controllers in `recirculation/chunked.py`, their tests, and the benchmark, profiling and analysis scripts).

### 2.2 Hardware mapping

A layer call on K tokens is a fixed sequence of GPU kernels over a K × 1152 tensor. The tokens of a step are the batch dimension of every kernel, so the GPU's threads parallelize across tokens and across the output of each matrix multiply. Steps run one after another on one CUDA stream, and one CPU thread launches every kernel.

Processing more tokens increases the work within each kernel, but lets those tokens share the kernel launch and weight reads. The serial reference makes 31744 layer calls for a 1024 token prompt. We reduce that overhead by processing more tokens in each call.

### 2.3 Change 1: chunking

Chunking runs K tokens per sequential step: one first pass over K tokens, one mix, then the second pass over the tokens ([Figure 2](#figure-2)).

This changes the algorithm. Inside a chunk, a token's first pass reads the *first-pass* keys and values of earlier tokens in the same chunk, because their second passes have not run yet. Across chunks, every read sees second-pass entries, as in the serial algorithm. Note here that K=1 recovers the serial algorithm exactly.

The chunk size determines the task granularity. Only K=1 reproduces serial recirculation exactly. Increasing K reduces the number of sequential steps to ⌈N/K⌉, but changes the KV entries available within each chunk and can reduce prediction quality. [Section 3](#section-results) measures this tradeoff.

<a id="figure-2"></a>

![Four serial token steps compared with two chunks of two tokens. Arrows distinguish first-pass KV entries within a chunk from replayed entries between chunks.](figures/fig02-chunked-recirculation.png)

**Figure 2.** Serial recirculation and chunked recirculation with two tokens per chunk

### 2.4 Change 2: lower layer parallelism

Lower layer parallelism takes layers 0-20 out of the sequential loop. They never read recirculated state, so one causal pass over the whole prompt fills their caches and produces every destination state. The loop then runs only layers 21-25, twice per chunk:

```text
d = lower_pass(tokens)                  # layers 0-20 on all N tokens
for each chunk c of K tokens:           # N/K sequential steps
    s = upper(d[c], cache)              # first pass for layers 21-25
    logits[c] = readout(s)
    m = mix(d[c], s)
    upper(m, cache without c)           # second pass for layers 21-25 (rewrites Ks and Vs)
```

This optimization is exact: it computes the same function as naive chunking for all K, but each sequential step makes 10 layer calls instead of 31, because the lower layers are prefilled in parallel over tokens ([Figure 3](#figure-3)). [Table 2](#table-2) gives the resulting number of sequential layer calls. The same change computes the attention masks and rotary position embeddings once per chunk and reuses them for both passes, instead of computing them once per pass.

<a id="figure-3"></a>

![For eight tokens and a chunk size of four, serial recirculation takes 248 layer calls, chunking takes 62, and adding lower layer parallelism reduces the count to 41.](figures/fig03-layer-calls.png)

**Figure 3.** Layer-call counts for three recirculation schedules with eight tokens and a chunk size of four

<a id="table-2"></a>

**Table 2.** Layer calls by prefill method for a 1024-token prompt

| Method | Calls per step | N=1024, K=1 | N=1024, K=64 |
| --- | --- | --- | --- |
| Serial reference | 31 | 31744 | - |
| Naive chunking | 31 | 31744 | 496 |
| Chunking + lower layer parallelism | 21 once, then 10 | 10261 | 181 |

### 2.5 Iteration process

We started by implementing chunking to the existing recirculation code.

1. **Naive chunking.** Each step calls the stock decoder on K tokens with the running cache. Forward hooks on layers 20 and 25 capture the destination and source states, which are mixed with [Equation 1](#equation-1). The step then crops the chunk's K first-pass entries from the caches of layers 21-25 and runs those layers again on the mixed states, which appends the second-pass entries. The last chunk may be shorter than K. At K=1 it runs in 17.0 s against 17.4 s for the reference, so the controller by itself buys nothing. Time then falls almost in proportion to K, which told us the cost was per step and no longer per token.
1. **Profile naive chunking.** At K=1, 84% of GPU time was the first pass over all 26 layers and 16% was the second pass over 5. In [Figure 1](#figure-1), no recirculated state enters layers 0-20, so they do not need to be inside the loop.
1. **Lower layer parallelism.** We stopped calling the decoder as a whole and call its layers directly. One pass embeds the full prompt and runs layers 0-20 with a causal mask, keeping every destination state. The loop then slices out each chunk's destination states and runs layers 21-25 on them twice, with the same crop between the passes. Kernel launches per token at K=1 fell from 2689 to 904, and the fitted cost per step from 16.3 ms to 5.47 ms.
1. **Profile again.** The GPU still ran a kernel only 44% of the time, issuing 904 kernels per token with a median length of 1.1 µs. That pointed at launch overhead and motivated the attempts below.

<a id="section-failed"></a>

### 2.6 Failed attempts

[Table 3](#table-3) reports medians from three interleaved trials after one warm-up. The compilation experiment used random token IDs, giving an uncompiled baseline of 5.34 s compared with 5.39 s on BookSum.

<a id="table-3"></a>

**Table 3.** Prefill performance of upper-layer and KV cache optimizations at K=1 and K=64

| Attempt | K=1 | K=64 | What happened |
| --- | --- | --- | --- |
| Lower layer parallelism (kept) | 5.39 s | 154 ms | Baseline for this comparison. |
| `torch.compile` on the stock upper layers | 5.36 s (5.34 s uncompiled) | no gain | Recompiled 8 times, then fell back to uncompiled code. |
| Hand-written upper stack | 4.72 s (1.14x) | 142 ms (1.09x) | Works, but not worth about 250 lines of model-specific code. |
| Preallocated KV buffers | 0.5% faster | 2.0% faster | The copies it removes are under 1% of the bytes a step moves. |

**`torch.compile`.** Of 115665 kernels at K=1, 79340 came from normalization, which was only 20% of GPU time. Each normalization is eight separate elementwise kernels and each layer has six, so fusing them looked like the obvious win. We wrapped each of the five upper layers in `torch.compile`. This failed because the compiler specializes compiled code on the shapes of its inputs, and one input is the KV cache, which grows by K every step. It recompiled for each new cache length, hit its limit of 8 recompilations, and ran the layers uncompiled from then on. The result was 5.36 s against 5.34 s uncompiled, after a 10.4 s first call.

**Hand-written upper stack.** We rewrote a Gemma 3 layer as plain functions with packed projection weights and preallocated key and value buffers. This gave a 1.14x speedup at K=1 and reduced launches per token from 904 to 724, but it left normalization, the source of most launches, untouched. The gain did not justify about 250 lines of model-specific code.

**Removing cache copies.** Unlike the two attempts above, this one targets memory traffic and not kernel launches. The stock cache concatenates each upper layer's keys and values with the new entries on every step, which copies the whole cache. We replaced this with buffers allocated once for the full prompt and written in place. The gain was 0.5% at K=1 and 2.0% at K=64, measured by switching this feature on and off inside an experimental version of the hand-written stack. By our count from tensor shapes, copied keys and values are 0.77% of the bytes a step moves, against 98.4% for reading weights, so the copies were never the bottleneck.

### 2.7 Checking correctness

Each faster version is checked against a slower one in three ways.

- **Unit tests.** Nine test functions on small random Gemma 3 and Llama models in fp32. K=1 matches the serial reference in hidden states and in every cached key and value, and α=0 matches ordinary inference at every K. Additionally, lower layer parallelism with chunking matches naive chunking at every K.
- **Full-model comparison.** The unit tests use small random models, so we also compare the real Gemma 3 1B on a 1024 token prompt in fp32. The logits of every version differ from its reference's by about 5 × 10<sup>−6</sup> on average (mean absolute error), well under the starting repository's acceptance threshold of 0.002.
- **Perplexity**, reported in [Section 3](#section-results).

**Note: A bug in the reference.** The initial K=1 comparison failed, and after debugging, we found that the bug was in **the serial reference**. It cut Gemma's sliding-window cache before the second pass removed the token's own entry, so the second pass saw one less key than it should have when the prompt was longer than 512 tokens. All comparisons are done to this fixed version, where α=0 matches non-recirculated inference.

<a id="section-results"></a>

## 3. Results

### 3.1 Metrics

We measure speedup over serial recirculation and the fraction of its perplexity improvement retained. We compare chunk sizes to find the **Pareto frontier**: configurations for which no other measured configuration is faster with equal or better quality, or better in quality with equal or lower runtime.

- **Speed.** Wall-clock time to prefill one prompt. The prompt is 1024 tokens from the first BookSum [\[4\]](#reference-4) test chapter. Model loading and tokenization are excluded.
- **Quality.** Perplexity on 256 BookSum/Chapter test windows of 1024 tokens (261888 graded tokens), computed from first-pass logits. *Benefit retained* is the share of serial recirculation's perplexity improvement that a chunk size keeps. Intervals are 95% paired bootstrap intervals over windows with 20000 draws.
- **Baselines.** Serial recirculation from the starting repository and ordinary prefill are both baselines optimized for perplexity and speed, respectively.

Note: All versions are timed in interleaved rounds (each round times every version once, so a change in machine load affects all versions alike) and reported as medians. Timing runs and profiler runs are separate, because the profiler slows execution by up to 1.6x.

### 3.2 Speed and quality

At K=64 the prefill is 116x faster than serial recirculation and keeps 99% of its benefit. [Figure 4](#figure-4) plots every chunk size for both versions, [Figure 5](#figure-5) shows benefit retained alone, and [Table 4](#table-4) gives selected values. The shaded bands show 95% paired bootstrap intervals for the fraction of the perplexity benefit retained. In the table, LLP stands for lower layer parallelism. Speedups compare chunking with LLP to serial recirculation (17.4 s), and ordinary prefill takes 63.8 ms.

<a id="figure-4"></a>

![Prefill time versus retained perplexity benefit across chunk sizes, with and without lower layer parallelism.](figures/fig04-speed-and-quality.png)

**Figure 4.** Prefill time and perplexity benefit retained across chunk sizes

<a id="table-4"></a>

**Table 4.** Prefill time, speedup and perplexity benefit retained at selected chunk sizes

| K | Naive chunking | + LLP | Speedup | Benefit retained (95% interval) |
| --- | --- | --- | --- | --- |
| 1 (exact) | 17.0 s | 5.57 s | 3.13x | 100% by definition |
| 16 | 1.13 s | 425 ms | 41x | 103% (99-108) |
| 64 | 297 ms | 150 ms | 116x | 99% (94-105) |
| 256 | 109 ms | 85.8 ms | 203x | 62% (57-69) |
| 1024 | 75.7 ms | 75.0 ms | 232x | 0% by definition |

- **Chunking reduces prefill time.** Naive chunking scales almost linearly in K up to K=64, where it is 59x faster than serial recirculation. Increasing K further gives smaller gains, reaching 159x at K=256.
- **LLP adds a further speedup over naive chunking.** The speedup is 3.04x at K=1 and 1.98x at K=64. The gain shrinks as K grows because the sequential loop accounts for less of the total runtime.
- **Prediction quality holds to K=64.** Every chunk size smaller than the prompt improves perplexity, and up to K=64 the perplexity gain is preserved to within its interval.

Note that the absolute benefit being preserved is small: Serial recirculation lowers perplexity from 47.106 to 46.997, improving 206 of 256 tested windows.

<a id="figure-5"></a>

![Retained perplexity benefit versus chunk size, including 99% at K = 64 and 62% at K = 256.](figures/fig05-benefit-by-chunk-size.png)

**Figure 5.** Perplexity benefit retained by chunk size

### 3.3 Problem size

The results above use one prompt length. We also vary the prompt length N at K=64. The speedup grows with prompt length up to about 1024 tokens and then holds near 110x ([Table 5](#table-5)). For lengths other than 1024 tokens, we ran five timing trials for each method except serial recirculation, which we timed twice. Short prompts gain less because fixed costs dominate: ordinary prefill itself does not get faster below 256 tokens, and a 128 token prompt at K=64 has only two sequential steps to save. Peak allocated GPU memory is the same for every version to within 1% (7.57 to 7.64 GiB at 1024 tokens), so chunk size is not limited by memory at these lengths.

<a id="table-5"></a>

**Table 5.** Prefill time and speedup over serial recirculation by prompt length at K=64

| Tokens | Ordinary | Serial | Ours, K=64 | Speedup over serial | Cost over ordinary |
| --- | --- | --- | --- | --- | --- |
| 128 | 25.5 ms | 2.04 s | 37.7 ms | 54x | 1.48x |
| 256 | 25.5 ms | 4.43 s | 47.0 ms | 94x | 1.84x |
| 512 | 40.7 ms | 8.55 s | 84.0 ms | 102x | 2.06x |
| 1024 | 63.8 ms | 17.4 s | 150 ms | 116x | 2.34x |
| 2048 | 131 ms | 34.6 s | 301 ms | 115x | 2.29x |
| 4096 | 305 ms | 69.8 s | 641 ms | 109x | 2.10x |

### 3.4 Limitations

The remaining costs come from sequential dependencies, per-step overhead, kernel launches, and memory traffic.

**1. Sequential nature.** The chain through layers 21-25 has N/K irreducible links. Quality sets the largest usable K at about 64, so a 1024 token prompt keeps 16 sequential steps.

**2. Per-step overhead.** Prefill time fits a three-term model with a median error of 3% over 31 measured (N, K) points:

<a id="equation-2"></a>

**(2)** &nbsp; T(N, K) = 14.8 ms + (53.3 µs) · N + (5.47 ms) · ⌈N / K⌉

In Amdahl's law terms, the per-step term is the serial fraction: it is paid once per sequential step and does not shrink when a step processes more tokens in parallel. A step costs 5.47 ms no matter how many tokens it carries, as much as 103 tokens of per token work. At K=16 the per-step term is 83% of the predicted time. Naive chunking has a per-step cost of 16.3 ms, so lower layer parallelism cut it by a factor of 3.

**3. Launch overhead.** With lower layer parallelism at K=1, the GPU runs a kernel only 44% of the time. A token needs 904 kernels with a median length of 1.1 µs, and 27% of wall time is the CPU inside the launch call. This is a task granularity problem: each kernel is a task of about a microsecond, comparable to the cost of launching it, so the single CPU thread that issues kernels is the bottleneck and the GPU sits idle between them.

**4. Memory bandwidth.** At K=1 the kernels are memory-bound. Each layer call reads 51.2 MiB of weights to do one token of arithmetic, against a GPU cache that we estimate at about 4.5 MiB. Dividing the bytes a step moves by the measured 184 GB/s gives 2.96 ms, which is 75% of the measured GPU time per step. However arithmetic per byte (the arithmetic intensity) grows in proportion to K, so this limit fades as chunks grow.

### 3.5 Final profiling

As K grows, the lower pass accounts for a larger share of GPU time, reaching 55% at K=64 on the 128 token profiling prompt ([Table 6](#table-6)). Before lower layer parallelism, 84% of GPU time at K=1 was spent in the first pass and 16% in the second. Afterwards, the two passes through layers 21–25 take nearly equal shares of GPU time; both run the same five layers.

<a id="table-6"></a>

**Table 6.** Share of GPU kernel time by phase for chunking with lower layer parallelism, profiled on a 128-token prompt

| Phase | K=1 | K=16 | K=64 |
| --- | --- | --- | --- |
| Layers 0-20, once for the prompt | 1.9% | 23% | 55% |
| Layers 21-25, first pass | 49% | 36% | 22% |
| Layers 21-25, second pass | 48% | 39% | 22% |
| Mix, masks and cache handling | 1.1% | 1.3% | 0.6% |

The room to improve depends on K. At K=1 nearly all time is in the loop, and the remaining gain is in launch overhead. At K=64 on this short prompt more than half the time is the lower pass, which already runs as ordinary prefill does.

By kernel type, matrix multiplies are 74% of GPU time at K=1 and 41% at K=64. Normalization is the opposite case: 69% of all kernel launches at K=1 and only 20% of GPU time.

### 3.6 Was the GPU the right target?

The GPU is effective when each step processes a chunk of tokens. In our measurements, a 64 token matrix multiplication takes almost as long as a 2 token one, so larger chunks make better use of the GPU with little additional time per call.

For K=1 the answer is less clear, and we did not measure a CPU implementation. A one token step is thousands of microsecond kernels launched from a single CPU thread, with the GPU idle more than half the time. A CPU implementation would pay no launch cost and has the same memory to read from on this unified-memory machine. We did not test this, so we cannot say whether it would be faster.

### 3.7 Goals and outcomes

[Table 7](#table-7) compares the outcome with the deliverables in our proposal and milestone report.

<a id="table-7"></a>

**Table 7.** Project goals and outcomes

| Goal | Outcome |
| --- | --- |
| Chunked prefill where K=1 matches serial recirculation | Met. Hidden states and all cached keys and values match in fp32. |
| Latency and memory for at least four chunk sizes | Met. 11 chunk sizes at 1024 tokens and 6 prompt lengths. |
| Perplexity on BookSum/Chapter and an explanation of the speedup limits | Met. 256 windows, and the limitations analysis above. |
| Reproducible benchmarks and GPU profiling | Met. Scripts and result files are in the repository. |
| Stretch: at least 2x prefill speedup with minimal perplexity loss | Met. 116x at K=64 with 99% of the benefit retained. |
| Stretch: one further optimization chosen from the profile | Met with lower layer parallelism. Three later attempts did not help. |
| Decode measurements | Not done after the milestone. |

### 3.8 Caveats

- The quality benefit is a 0.23% change in perplexity, so benefit-retained ratios carry wide intervals.
- fp16 comparisons cannot separate a correct reordering from an error below the rounding floor. In fp16, ordinary inference run one token at a time already differs from the same inference in one batched pass by 4.9 × 10<sup>−3</sup> mean absolute logit error, which is larger than the differences we need to detect. We therefore check correctness in fp32, while timings and perplexity are measured in fp16.
- Quality is measured only by perplexity on BookSum. We did not test whether chunking preserves recirculation's gains on downstream tasks.

## 4. Conclusion

Chunking and lower layer parallelism substantially reduce recirculation prefill time in our Gemma 3 1B experiments on the GB10. At K=64, a 1024 token prompt takes 150 ms instead of 17.4 s, which is 2.3x the cost of ordinary prefill, and keeps 99% of the perplexity benefit. Chunking gave most of the speedup (59x at K=64) and lower layer parallelism roughly doubled it. The cost that remains at small K is kernel launch overhead, which we could not remove with `torch.compile` or a hand-written upper stack. Next we would try fusing each normalization into a single kernel, and test whether the perplexity result holds on larger models, where the paper reports a larger benefit from recirculation.

## 5. Work by Each Student

- **Sarah Huang:** Helped implement chunked prefill, benchmarked the original serial recirculation implementation, and set up the initial test environment.
- **Gene Yang:** Lower layer parallelism; kernel overhead and scheduling experiments; the benchmark and profiling harness; the memory and roofline analysis.
- **Both:** Discussed optimizations, implemented chunking, designed and created the poster, wrote the proposal, milestone report, and final report.

**Distribution of credit:** 50% - 50%

## References

<a id="reference-1"></a>

**[1]** M. C. Mozer, S. A. Siddiqui, D. Sawyer, S. Sanyal, and R. Liu. Recirculation. arXiv:2608.17981, 2026. <https://arxiv.org/abs/2608.17981>

<a id="reference-2"></a>

**[2]** ModelCloud. Recirculation (independent reproduction; our starting code). <https://github.com/ModelCloud/Recirculation>

<a id="reference-3"></a>

**[3]** Gemma Team, Google DeepMind. Gemma 3 Technical Report. arXiv:2503.19786, 2025.

<a id="reference-4"></a>

**[4]** W. Kryściński, N. Rajani, D. Agarwal, C. Xiong, and D. Radev. BookSum: A Collection of Datasets for Long-form Narrative Summarization. arXiv:2105.08209, 2021. Dataset: <https://huggingface.co/datasets/kmfoda/booksum>
