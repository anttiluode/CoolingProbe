"""Cooling probe: does a trained state-space model obey the mixed-clock law (T - L)/s + L?
Design and predictions in PREDICTIONS.md (written before training).
python probe.py          full run, writes results.json
python probe.py --pilot  one quick run
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CH, H, NS, SEQ, DT0, SIG = 8, 16, 16, 64, 0.05, 1.5
TARGETS = [12, 16, 20, 24, 28, 32, 36, 40]
START = 2                                   # pulse at sample 2; target bump at START + T
S_TRAIN = [1.0, 1.25, 1.5, 2.0]
ARMS = {"baseline": dict(conv=0, delay=0), "delay6": dict(conv=0, delay=6), "conv8": dict(conv=8, delay=0)}
STEPS = 2500


class SSM(nn.Module):
    """Diagonal complex SSM, x[k+1] = exp(A dt) x[k] + B u[k]; y = Re(C x). dt is set from outside (the 'temperature')."""
    def __init__(self):
        super().__init__()
        self.log_re = nn.Parameter(torch.log(0.5*torch.ones(H, NS)))
        self.im = nn.Parameter(np.pi*torch.arange(NS).float().repeat(H, 1))
        self.B = nn.Parameter(torch.randn(H, NS, dtype=torch.cfloat)*0.3)
        self.C = nn.Parameter(torch.randn(H, NS, dtype=torch.cfloat)*0.3)

    def kernel(self, L, dt):
        A = -torch.exp(self.log_re) + 1j*self.im
        k = torch.arange(L).float()
        return torch.einsum("hn,hnl->hl", self.C*self.B, torch.exp(A[..., None]*dt*k)).real   # (H, L)

    def forward(self, u, dt):                     # u: (batch, H, L), causal convolution with the SSM kernel
        L = u.shape[-1]
        K = self.kernel(L, dt)
        n = 2*L
        y = torch.fft.irfft(torch.fft.rfft(u, n)*torch.fft.rfft(K, n), n)[..., :L]
        return y


class Net(nn.Module):
    def __init__(self, conv, delay):
        super().__init__()
        self.convw, self.delay = conv, delay
        self.inp = nn.Conv1d(CH, H, conv) if conv else nn.Conv1d(CH, H, 1)
        self.ssm = SSM()
        self.mlp = nn.Sequential(nn.Conv1d(H, 64, 1), nn.GELU(), nn.Conv1d(64, CH, 1))

    def front(self, u):                           # the fixed-in-samples input stage
        if self.convw:
            u = nn.functional.pad(u, (self.convw - 1, 0))
        return self.inp(u)

    def forward(self, u, dt):
        y = self.mlp(self.ssm(self.front(u), dt))
        if self.delay:
            y = nn.functional.pad(y, (self.delay, 0))[..., :-self.delay]
        return y


def data(L=SEQ):
    u = torch.zeros(CH, CH, L)
    y = torch.zeros(CH, CH, L)
    t = torch.arange(L).float()
    for j, T in enumerate(TARGETS):
        u[j, j, START] = 1
        y[j, j] = torch.exp(-(t - START - T)**2/(2*SIG**2))
    return u, y


def peak(trace):
    k = int(np.argmax(trace))
    if 0 < k < len(trace) - 1:
        a, b, c = trace[k-1], trace[k], trace[k+1]
        d = a - 2*b + c
        if d < 0:
            return k + 0.5*(a - c)/d
    return float(k)


def conv_latency(net):
    """Independent fixed-latency estimate of the input stage: drive it alone with a pulse, centroid of output energy."""
    if not net.convw:
        return [0.0]*CH
    u, _ = data()
    with torch.no_grad():
        z = net.front(u)[..., START:START + net.convw].pow(2).sum(1)   # (CH, convw): energy per lag, per input channel
    lags = torch.arange(net.convw).float()
    return ((z*lags).sum(1)/z.sum(1)).tolist()


def functional_latency(net, dt):
    """Per output channel j: centroid over lag of |dy_j(T_j)/dz * z| summed over hidden channels (gradient x activation),
    where z is the input-stage output. Measured at the training speed; independent of the cooling curve."""
    if not net.convw:
        return [0.0]*CH
    u, _ = data()
    out = []
    for j, T in enumerate(TARGETS):
        z = net.front(u[j:j+1]).detach().requires_grad_(True)
        y = net.mlp(net.ssm(z, dt))
        y[0, j, START + T].backward()
        a = (z.grad*z).detach()[0, :, START:START + net.convw].abs().sum(0)      # contribution per lag
        lags = torch.arange(net.convw).float()
        out.append(float((a*lags).sum()/a.sum()))
    return out


def run(a):
    arm, s, seed = a
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Net(**ARMS[arm])
    u, y = data()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    dt = DT0/s
    for i in range(STEPS):
        loss = ((net(u, dt) - y)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        warm = net(u, DT0).numpy()
        same = net(u, dt).numpy()
    rec = [float(peak(warm[j, j]) - START) for j in range(CH)]
    fit = [float(peak(same[j, j]) - START) for j in range(CH)]
    Lc = conv_latency(net)
    Lf = functional_latency(net, dt)
    return dict(arm=arm, s=s, seed=seed, loss=float(loss.detach()), taught=fit, recalled=rec, L_conv=Lc,
                L_total=[x + ARMS[arm]["delay"] for x in Lc],
                L_func=[x + ARMS[arm]["delay"] for x in Lf])


def main():
    if "--pilot" in sys.argv:
        for arm in ARMS:
            r = run((arm, 2.0, 0))
            print(arm, "loss %.2e" % r["loss"], "taught", np.round(r["taught"], 1), "\n   recalled", np.round(r["recalled"], 1),
                  "L", np.round(r["L_total"], 2))
        return
    jobs = [(arm, s, seed) for arm in ARMS for s in S_TRAIN for seed in range(3)]
    with Pool(6) as p:
        rows = p.map(run, jobs)
    Path("results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
