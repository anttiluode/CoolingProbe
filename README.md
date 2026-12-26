# Cooling probe

**Does a trained neural network obey the songbird cooling law?** Teach a small state-space model with its internal clock running s times slower, then run it at normal speed. A learned interval T comes back at (T - L)/s + L, where L is the part of the path that does not slow down. In this probe the law holds to within a twentieth of a sample when L is known, and running the cooling backwards recovers a latency the network chose for itself.

Background: Bahle, Fiete and Fee (2026) found that cooling a songbird's song area while it learns makes the adult song faster. Our two simulations reproduce the effect with fibres of many lengths ([ReturnToGeometricNeuron](https://github.com/anttiluode/ReturnToGeometricNeuron), round 7) and with waves on an excitable sheet ([Return2Deerskin](https://github.com/anttiluode/Return2Deerskin), round 9). This asks whether the same law appears in an ordinary trained network. Design and predictions were written before any training: [PREDICTIONS.md](PREDICTIONS.md). The positive control and the independent latency estimate were Astra's (Codex) recommendations.

## Setup
A pulse on input channel j must produce a bump on output channel j, T_j = 12, 16, ..., 40 samples later. The path is: an input stage fixed in samples, a diagonal complex state-space layer with step dt (S4D style, x[k+1] = exp(A dt) x[k] + B u[k]), a pointwise MLP, and optionally a fixed delay line. Only the state-space layer depends on dt. Cooling = training at dt0/s, testing at dt0. Three arms, four training slownesses s (1, 1.25, 1.5, 2), three seeds each, 36 trainings in about 90 seconds on a CPU.

| Arm | Fixed latency, measured from the weights | Fixed latency read from cooling | Error of T/s | Error of (T - L)/s + L, L measured | Held-out intervals |
|---|---|---|---|---|---|
| Zero-delay baseline | 0 | -0.05 | **0.04** | 0.04 | 0.04 |
| Positive control: 6-sample delay line | 6 | 5.97 | 2.18 | **0.04** | 0.03 |
| Learned causal convolution, width 8 | 3.58 (1.5-5.1 per channel) | 3.12 | 1.51 | **0.49** | 0.69 |

Errors are RMS in samples over all intervals, seeds and s > 1. "Read from cooling" fits one L per arm from intervals 12, 20, 28, 36 and predicts 16, 24, 32, 40 (last column). All models learned their targets (error 0.00 at the training speed). No trained arm stays at T (errors 8-10).

All three predictions held.

## What it shows
- The two controls behave as the algebra says: they test the probe, not the network. A state-space kernel sampled at a different step is the same kernel stretched in time, so pure state-space timing compresses by exactly 1/s, and a fixed delay line does not compress at all.
- The third arm is the real result. Given a short convolution it was free to use, the network put a part of every interval there, about 3.6 samples on average. Nothing in the training told it how much. Cooling reads that hidden fixed latency from behaviour alone (3.1, against 3.6 measured from the weights). So **train-slow, test-normal works as a probe that separates the part of a learned timing held in a scalable clock from the part held in fixed computation.**
- The 0.5 gap is partly the measure's fault. The first latency measure (energy centroid of the convolution's output) weights all 16 hidden channels equally, including ones an output barely uses. Gemini suggested weighting each hidden channel and lag by how much output j at its target time depends on it (gradient x activation, still measured on the trained model at training speed, not from the cooling curve). Prediction written first ([PREDICTIONS.md](PREDICTIONS.md), addendum). Result: the weighted latencies spread wider (1.0-6.0 per channel instead of 1.5-5.1), and predicting each channel's recall with its own weighted latency cuts the error from 0.49 to **0.38** samples. Baseline and delay arms unchanged (0.04). So cooling reads functional latency, the delay the output actually depends on, better than it reads raw weight energy. The remaining 0.38 is plausibly the pointwise MLP and the filter's shape, which a single latency number cannot capture.

## Part 2: a transformer, cooled through its position encoding
Design proposed by Gemini; predictions written before training: [PREDICTIONS_ROPE.md](PREDICTIONS_ROPE.md). A two-layer, four-head causal transformer whose only sense of position is rotary encoding (RoPE). Cooling = training with every rotation frequency divided by s, testing at normal frequencies. One model learns three tasks at once: **clock** (fire T = 6, 10, 14 or 18 tokens after an anchor), **content** (fire where a token appears for the second time) and **mixed** (fire 6 tokens after a token's second appearance). Two seeds at each s; scored on 512 fresh sequences.

| s | Clock, median fire time for T = 6 / 10 / 14 / 18 (prediction T/s) | Content, shift (prediction 0) | Mixed (prediction 6/s) | Detected within 1 token: clock / content / mixed |
|---|---|---|---|---|
| 1 | 6.00 / 10.00 / 14.00 / 18.00 | +0.05 | 6.00 | 100 / 100 / 100% |
| 1.5 | 4.00 / 6.87 / 9.11 / 12.02 (4, 6.67, 9.33, 12) | +0.03 | 4.00 (4) | 100 / 99-100 / 100% |
| 2 | 3.00 / 4.99 / 7.00 / 9.00 (3, 5, 7, 9) | -0.01 | 3.00 (3) | 100 / 80-88 / 54-96% |

- **The probe splits clock from content inside one set of weights.** The clock task compresses to T/s, the content task does not move, and the mixed task compresses only its clock part: the content-set start plays the role of L. Medians match all three predictions; at s = 1.5 the clock rounds toward whole tokens, since outputs live on token positions.
- **Not every prediction held.** The RMS-error criterion failed in one clock run (2.73 tokens at s = 1.5, from a few gross misses, with 100% of trials within one token), and in several content and mixed runs. At s = 2 content detection fell to 80-88% (predicted within 10 points of 100%) and mixed to 54% in one seed.
- **Why content is not fully immune** (explanation, not tested): with RoPE, even a pure content match is scored through the rotation between the two positions, so a model trained with slow rotation sees every match at test time as if it were twice as far away. The content part keeps its timing but loses some reliability. In a transformer, content and clock are separable in *when*, but not fully in *whether*.

`python rope.py` (6 trainings, about 14 minutes on a CPU), `python analyse_rope.py`.

## Part 3: a pretrained language model, no training
Predictions written before running: [PREDICTIONS_PRETRAINED.md](PREDICTIONS_PRETRAINED.md). For a pure clock, training slow and testing at normal speed equals training normally and testing fast, so a pretrained model can be probed by multiplying its rotary frequencies by s at inference only. Model: Qwen3-1.7B (on CPU, attention read directly). At s = 1 the probe finds 6 previous-token heads (over half their attention on offset 1, on random tokens) and 14 induction heads (over 30% on the token after the earlier copy, on a repeated random sequence); induction accuracy 96%.

| s | Previous-token heads, peak offset (prediction 1/s) | Induction heads, shift from target | Induction accuracy | Low-band-only scaling: peak offset |
|---|---|---|---|---|
| 0.67 | 1.34 (1.49) | +0.14 (worst head 0.68) | 82% | 0.99 |
| 0.8 | 1.09 (1.25) | -0.01 | 96% | 0.99 |
| 1 | 0.99 | -0.05 | 96% | 0.99 |
| 1.25 | 0.95 (0.80) | -0.08 | 97% | 0.99 |
| 1.5 | 0.92 (0.67) | -0.10 | 98% | 0.99 |

Against the predictions:
1. **Holds by its criterion, short in size.** The previous-token heads move the predicted way at every s (mean error 0.18 tokens, limit 0.3), but by only 40-60% of 1/s. Likely partly the measure: tokens sit at whole offsets, and the neighbours of offset 1 are the token itself and offset 2, so an interpolated peak cannot travel far. Not tested.
2. **Holds on average.** Induction heads stay on their target (mean shift at most 0.14 tokens); one head moves 0.68 at s = 0.67.
3. **Holds strongly.** Scaling only the slow rotary pairs (wavelength over 64 tokens) does not move the previous-token heads at all: they read position from the fast pairs.
4. **Partly.** Accuracy at 0.8 and 1.25 is within 15 points (96%, 97%) and drops at 0.67 (82%), but not at 1.5 (98%). Speeding the rotation up costs nothing here; slowing it down does.

So the probe works on a real model without training: one inference-time knob separates heads that read position (they move, and only through the fast rotary pairs) from heads that read content (they stay). It is one model, two head types, and small random-token tests. `python pretrained.py` (needs Qwen/Qwen3-1.7B in the Hugging Face cache; about 3 minutes on a CPU once loaded).

## Part 4: write the past cold, read it warm, across three model families
Predictions written before running: [PREDICTIONS_WRITECOLD.md](PREDICTIONS_WRITECOLD.md), which also gives the literature check (the fast-frequency/positional, slow-frequency/semantic split is published: Barbero et al. 2024, arXiv 2410.06205, so part 3's frequency result is a replication). The write/read asymmetry below I did not find in the literature. Its form inside one forward pass came from a second Claude session working on the same disk.

A 64-token context (random segment A, random filler B) gets positions n/s ("written cold"); the next 8 tokens (A again) continue at normal spacing from where the compressed past ends ("read warm"). Only position ids change. A head that attends by time should then land s times further back into the past, less the warm steps (the mixed law (T - L)/s + L, with the warm steps as L). A head that attends by content should not move. Per head, a clock fraction f = 1 for pure time, 0 for pure content, fitted over s = 0.67-1.5 from the mean attended offset into the past. 16 sequences per model.

| | Qwen3-1.7B | SmolLM2-1.7B | Pythia-1B |
|---|---|---|---|
| Induction heads with \|f\| < 0.2 | 41/41 | 28/29 | 10/10 |
| Local heads with 0.7 < f < 1.3 (predicted: all) | 1/64 | 3/90 | 0/20 |
| Local heads, median f | 0.05 | 0.00 | 0.18 |
| Heads with at least 20% attention on the past: f near 0 / near 1 / between | 94% / 0% / 5% | 95% / 0% / 3% | 92% / 0% / 8% |
| Continuation accuracy at s = 0.8, 1, 1.25 (1.5) | 91, 89, 88% (70%) | 80, 80, 79% (54%) | 88, 88, 84% (63%) |

Against the predictions:
1. **Holds.** Induction heads read content: 79 of 80 heads across the three models stay on their target whatever clock the past was written on.
2. **Fails.** Local heads were predicted to read time (f near 1). Averaged as pre-registered they barely move (median f 0.00-0.18).
3. **Holds by its wording, fails in spirit.** Over 90% of heads sit near 0 or 1, but every one of them is near 0. Not one head reads the past purely by rotary time.
4. **Holds** in all three families (Qwen, Llama-style SmolLM2, GPT-NeoX Pythia with rotary on a quarter of each head).
5. **Holds** for s = 0.8 and 1.25 (within 6 points); all three drop at s = 1.5.

**After-the-fact analysis (not pre-registered).** Looking only at the first token after the past and only at s >= 1, local heads do move with the clock, by a median 44% (Qwen), 36% (SmolLM2) and 40% (Pythia) of the pure-clock amount; induction heads stay at about 0 in the same analysis. That is close to the 40-60% that the previous-token heads moved in part 3. My reading, untested: a local head takes about half its sense of "recent" from the rotary angle and the rest from a position signal that rotary scaling cannot touch. Transformers are known to learn positional information without any positional encoding, from the causal mask alone (Haviv et al. 2022), so that signal exists. On this reading the L of a real language model is not a fixed latency but a token count it keeps on its own. **Withdrawn in part 5:** without the rotation these heads lose their recency entirely. Testing that would mean comparing with models trained without positional encoding, or ablating the rotary part of a head's scores.

So in these three models, writing the past on a different clock changes almost nothing: content heads do not care, and the heads that look positional count tokens as much as they read the rotary clock. The cooling probe sorts heads cleanly, but it finds no pure clocks. `python writecold.py` (needs the three models in the Hugging Face cache; about 8 minutes on a CPU).

## Part 5: take the rotation out, and what the 40% really is
Predictions written before running: [PREDICTIONS_NOROT.md](PREDICTIONS_NOROT.md). Part 4's local heads moved only about 40% as far as a pure rotary clock would. I guessed the rest came from position information in the hidden states (token counting through the causal mask). Test: same inputs and heads as part 4, normal positions; each head's attention recomputed from the layer's own input with the rotation left out of queries and keys, everything upstream unchanged. Self-check: recomputing with the rotation reproduces the model's attention exactly (maximum difference 0). `python norot.py`.

| | Qwen3-1.7B (27 local heads) | SmolLM2-1.7B (15) |
|---|---|---|
| Recency kept without rotation, median | 3% | 3% |
| Heads still at over twice the uniform share on the last 8 tokens | 0 | 0 |
| Correlation of kept recency with part 4's clock fraction (Spearman) | -0.43 | -0.52 |

1. **Fails, decisively.** Without the rotation these heads attend almost uniformly. Their sense of "recent" comes from the rotation alone; there is no hidden token counter in them. The token-count reading I gave in part 4 is withdrawn.
3. The predicted negative correlation appears, but on values near zero, so it carries little weight.

**What explains the 40% instead (after the fact, not pre-registered).** `python kernel.py`. For each local head I computed its score as a smooth function of time offset, averaged over the context's keys (the query rotated by any offset, fractional included). Two findings:
- The score is smooth between whole tokens (the largest deviation at half-token offsets is 2% of its range), so compressing the past onto fractional positions does not read garbage.
- Feeding that kernel alone, with no other position source, into a simulation of part 4 reproduces the partial movement: clock fraction 0.49 simulated vs 0.44 measured (Qwen), 0.58 vs 0.36 (SmolLM2), head-by-head correlation 0.86 and 0.84.

So these heads are pure rotary clocks after all; the shortfall is in what part 4's measure sees. My reading, untested: a local head's kernel is a recency bump on top of a broad floor that spreads over the whole finite context, and that floor's weight stays put in token count however the past is clocked, diluting the mean offset. On that reading the "L" of these heads is the finite context, not a counter.

## Part 6: which rotary pairs are clock and which are content
Predictions written before the run: [PREDICTIONS_FLOOR.md](PREDICTIONS_FLOOR.md). Code: `python floor.py` → `results_floor.json`.

A head's score is a sum over rotary pairs, each turning at its own rate. A reading from Antti's moiré work: a pair whose wavelength is longer than the context barely turns across it, so it acts as content, not as a clock.

- **Test:** freeze sets of pairs by wavelength (give them angle 0 at every position) and measure what each head's attention loses.
- **Inputs:** 6 long papers, context 64 and 1,024 tokens, last 16 queries.
- **Models:** Qwen3-1.7B and SmolLM2-1.7B.
- **Self-check:** the recomputed attention matches each model's own, with a maximum difference of 0.

**Results (part 4's local heads, medians; Qwen / SmolLM2):**

| | context 64 | context 1,024 |
|---|---|---|
| freeze pairs with λ > context: change in attention (TV) | 0.36 / 0.36 | 0.41 / 0.67 |
| freeze pairs with λ ≤ context: recency kept | 63% / 61% | 18% / 16% |
| freeze band 64 < λ ≤ 1,024: TV | | 0.50 / 0.49 |
| far-key share (offsets 512–1023 vs 128–511) | | 0.55 / 0.52 |

**Predictions scored:**
1. **Slow pairs (λ > context) are content: failed.** Freezing them changes attention as much as freezing the fast pairs does.
2. **Fast pairs (λ ≤ context) are the whole clock: failed at 64** (they carry only about 40% of recency). **Held, just, at 1,024** (18% and 16%, limit 20%).
3. **The band 64–1,024 matters at long context: the moiré prediction held** (TV 0.50 / 0.49). My competing expectation failed.
4. **The floor is flat: failed for local heads.** A key 900 tokens back gets about half the share of one 200 back. Across all heads it is flat (0.92 / 1.07).

**Post hoc: where the content starts.** `python floor.py posthoc` → `results_floor_posthoc.json`. I split the slow pairs at 16 times the context, so a "very slow" pair turns less than 22° across it.

| | Qwen 64 | Qwen 1,024 | SmolLM2 64 | SmolLM2 1,024 |
|---|---|---|---|---|
| pairs: fast / middle / very slow | 11 / 13 / 40 | 24 / 13 / 27 | 7 / 7 / 18 | 14 / 8 / 10 |
| freeze very slow (λ > 16 × context): TV | **0.02** | **0.03** | **0.04** | 0.24 |
| freeze very slow: recency kept | 97% | 96% | 96% | 74% |
| freeze middle (context < λ ≤ 16 × context): TV | 0.29 | 0.30 | 0.27 | 0.29 |
| freeze middle: recency kept | 65% | 69% | 70% | 69% |

**Reading.** The moiré reading is right in kind; the cutoff is wrong by a factor of about 16. A head's pairs fall into three bands:
- **Fast** (λ ≤ context): the sharp recency bump.
- **Middle** (one to sixteen times the context): they turn only part of a cycle, but a slight turn of a pair with large amplitude adds a smooth downward ramp in score with distance. This is the sloped floor, and it carries about a third of recency.
- **Very slow** (λ > 16 × context): content. In three of four cases freezing them leaves attention unchanged.
- **The exception:** SmolLM2 at 1,024 tokens. Its 10 very slow pairs still matter there (TV 0.24); it has fewer, larger pairs (base 130,000, head size 64). Untested why.

Since the bands scale with the context, a pair moves from content to clock as the context grows. Pairs therefore act as clocks across a span of about 16 times the context, not just over the context itself.

**Link to SurpriseClock.** The local heads' floor slopes down, so distant keys are already cheap for them. The dilution that made truncation win in SurpriseClock comes from the other heads, whose floor is flat (all-heads ratio about 1).

## Part 7: the clock head writes into the content planes
Predictions written before the run: [PREDICTIONS_COMPOSITION.md](PREDICTIONS_COMPOSITION.md). Code: `python composition.py` → `results_composition.json`. Weights only.

ClockToContent showed that Qwen3-1.7B's previous-token heads (the clock) feed its induction heads, which are immune to their own clock. Part 6 showed which rotary planes act as content.

**Question:** when a previous-token head writes "the token before", which planes of the induction head's key does it land in?

**Method:** for each of 55 sender → receiver pairs (6 previous-token heads × 12 induction key/value groups, sender earlier), I computed the Elhage-style K-composition resolved by plane and normalised per plane, so a plane with large weights does not win by size alone. Then:
- **Content preference A:** mean over content planes (wavelength > 16 × context, 35 planes) divided by mean over clock planes (wavelength ≤ context, 16 planes).
- **Null:** every other head in the sender's layer, writing into the same receiver.

| | result | prediction |
|---|---|---|
| 0. whole-head K-composition, previous-token vs other heads (median percentile) | 100 | > 75: **held** (sanity) |
| 1. content preference A_K, median | 1.20 (other heads: 1.00) | > 1: **held** |
| 2. A_K percentile against other heads, median | 100 | > 75: **held** |
| 3. A_Q percentile on the query side, median | 86 | ≤ 75: **failed** |

**Reading.**
- **Previous-token heads write into the induction key's content planes,** the ones that barely turn over the context. Other heads in the same layers show no such preference (A = 1.00). This is the timing-to-content step, seen in the weights: the clock head uses rotation to pick the token before, then writes that token's identity into planes where position no longer matters. That is why the induction head is immune to its own clock.
- **The control failed** because of the early-layer senders.
  - (0,2) is at the 100th percentile for query composition too, whole-head and per plane. In layer 0 it acts more like a general token writer than a dedicated key feeder.
  - Split after the fact: the two late previous-token heads (15,3) and (20,0) are K-specific, with A_K of 1.39 and 1.51 at the 100th percentile, against a median A_Q percentile of 40.
  - The early ones are not.

**Caveats:**
- Weights only; the per-token RMS scalings are exact for plane shares, but nothing here is measured on text.
- 14–15 other heads per layer make the percentiles coarse.
- One model.

## What it does not show
This is a small linear-time-invariant model on a toy timing task. Part 2 tests a toy RoPE transformer; parts 3-4 test pretrained models of 1-1.7B parameters on short random-token inputs. Mamba (input-dependent step), larger models and behaviour beyond attention heads are untested. Those are the next steps if this direction is worth pursuing.

## Reproduce
```sh
python probe.py --pilot   # three runs, ~30 s
python probe.py           # all 36, ~90 s, writes results.json
python analyse.py         # scores against PREDICTIONS.md, writes summary.json
```
PyTorch (tested 2.13 CPU) and NumPy.
