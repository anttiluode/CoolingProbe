# Cooling probe

**Does a trained neural network obey the songbird cooling law?** Teach a small state-space model with its internal clock running s times slower, then run it at normal speed. A learned interval T comes back at (T - L)/s + L, where L is the part of the path that does not slow down. In this probe the law holds to within a twentieth of a sample when L is known, and running the cooling backwards recovers a latency the network chose for itself.

Background: Bahle, Fiete and Fee (2026) found that cooling a songbird's song area while it learns makes the adult song faster. Our two simulations reproduce the effect with fibres of many lengths ([ReturnToGeometricNeuron](https://github.com/anttiluode/ReturnToGeometricNeuron), round 7) and with waves on an excitable sheet ([Return2Deerskin](https://github.com/anttiluode/Return2Deerskin), round 9). This asks whether the same law appears in an ordinary trained network. Design and predictions were written before any training: [PREDICTIONS.md](PREDICTIONS.md). The positive control and the independent latency estimate were Astra's (Codex) recommendations.

## Setup
A pulse on input channel j must produce a bump on output channel j, T_j = 12, 16, ..., 40 samples later. The path is: an input stage fixed in samples, a diagonal complex state-space layer with step dt (S4D style, x[k+1] = exp(A dt) x[k] + B u[k]), a pointwise MLP, and optionally a fixed delay line. Only the state-space layer depends on dt. Cooling = training at dt0/s, testing at dt0. Three arms, four training slownesses s (1, 1.25, 1.5, 2), three seeds each, 36 trainings in about 90 seconds on a CPU.

| Arm | Fixed latency, measured from the weights | Fixed latency read from cooling | Error of T/s | Error of (T - L)/s + L, L measured | Held-out intervals |
|---|---|---|---|---|---|
| Zero-delay baseline | 0 | -0.05 | **0.04** | 0.04 | 0.04 |
| Positive control: 6-sample delay line | 6 | 5.97 | 2.18 | **0.04** | 0.03 |
| Learned causal convolution, width 8 | 3.58 (2.1-4.9 per channel) | 3.12 | 1.51 | **0.49** | 0.69 |

Errors are RMS in samples over all intervals, seeds and s > 1. "Read from cooling" fits one L per arm from intervals 12, 20, 28, 36 and predicts 16, 24, 32, 40 (last column). All models learned their targets (error 0.00 at the training speed). No trained arm stays at T (errors 8-10).

All three predictions held.

## What it shows
- The two controls behave as the algebra says: they test the probe, not the network. A state-space kernel sampled at a different step is the same kernel stretched in time, so pure state-space timing compresses by exactly 1/s, and a fixed delay line does not compress at all.
- The third arm is the real result. Given a short convolution it was free to use, the network put a part of every interval there, about 3.6 samples on average. Nothing in the training told it how much. Cooling reads that hidden fixed latency from behaviour alone (3.1, against 3.6 measured from the weights). So **train-slow, test-normal works as a probe that separates the part of a learned timing held in a scalable clock from the part held in fixed computation.**
- The 0.5 gap is expected: the energy centroid is a rough latency for a multi-tap filter, and the latency varies by channel.

## What it does not show
This is a small linear-time-invariant model on a toy timing task. Whether the law can separate clock from content in Mamba (input-dependent step), in RoPE transformers (positions, not durations) or in trained real-world models is untested. Those are the next steps if this direction is worth pursuing.

## Reproduce
```sh
python probe.py --pilot   # three runs, ~30 s
python probe.py           # all 36, ~90 s, writes results.json
python analyse.py         # scores against PREDICTIONS.md, writes summary.json
```
PyTorch (tested 2.13 CPU) and NumPy.
