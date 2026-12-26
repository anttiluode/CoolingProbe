# Cooling probe: predictions (written 26 December 2026, before any training)

## Question
The songbird result (Bahle, Fiete & Fee 2026) and our two simulations (ReturnToGeometricNeuron round 7, Return2Deerskin round 9) say: a memory written in an internal medium stores time in units of that medium. If the medium runs s times slower while learning and at normal speed while recalling, a learned interval T comes back as (T - L)/s + L, where L is the part of the path that does not slow down. Does the same law show up in an ordinary trained neural network, a diagonal state-space model (S4D style)?

## Model
Eight input channels, eight output channels. A one-sample pulse on input channel j must produce a bump on output channel j at T_j samples later, T_j = 12, 16, ..., 40. Path: optional causal convolution (fixed in samples) -> diagonal complex linear SSM, x[k+1] = exp(A*dt) x[k] + B u[k], with step dt -> pointwise MLP -> optional explicit delay line of L samples -> output. Only the SSM depends on dt. "Cooling during teaching" = train with dt_train = dt0/s, test at dt0.

## Arms (3 seeds each; s_train in 1, 1.25, 1.5, 2)
1. **Zero-delay baseline**: no convolution, no delay line. Prediction: recalled time = T/s. Fixed latency estimated independently ~0.
2. **Positive control**: explicit delay line L = 6, no convolution. Prediction: (T - 6)/s + 6. The network can only put T - 6 in the SSM.
3. **Learned convolution**: causal convolution of width 8, no delay line. The network may store part of each interval in the convolution. Its fixed latency is measured independently from the trained weights: drive the convolution alone with a pulse and take the centroid of its output energy per channel (L_conv). Prediction: (T - L_conv)/s + L_conv, using that measured L_conv, not one fitted from the cooling curve. Note (Astra): a causal convolution can use the current sample, so its width does not fix its latency; L_conv may be anywhere from 0 to 7.

## Scoring
Recalled time = peak of the output bump with parabolic interpolation, at dt0. For each arm and s, compare against the prediction (RMS error in samples) and against the two wrong laws (T/s and T). Held-out check: fit a single L per arm from the cooling curves of intervals 12, 20, 28, 36 only, and predict 16, 24, 32, 40.

Predictions: arm 1 follows T/s within 0.5 samples RMS; arm 2 follows (T-6)/s + 6 within 0.5 and T/s is off by more than 1; arm 3 follows the law with measured L_conv better than with L = 0. Any of these failing is reported as a failure.

## Addendum: functional latency (26 December 2026, written before running)
Gemini pointed out that the energy centroid in `conv_latency()` weights all 16 hidden channels equally, including ones output j barely uses, which pulls it toward the middle of the 0-7 window. Proposed instead: weight each hidden channel and lag by how much output j at its target time depends on it (gradient x activation, |dy_j(T_j)/dz_h(t) * z_h(t)|), measured on the trained model at its training speed, so still independent of the cooling curve. One latency per output channel.

Prediction: in the conv8 arm, predicting each channel's recalled time with its functional latency gives a lower RMS error than with the unweighted centroid (0.49), and the per-channel functional latencies spread more widely than the unweighted ones (1.5-5.1). Baseline and delay arms unchanged.
