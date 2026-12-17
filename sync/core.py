"""Synchronisation building blocks, each written from its textbook definition.

Conventions: complex baseband, unit symbol energy (Es = 1), complex AWGN of
variance N0 per sample, SNR = Es/N0. Frequencies are in cycles per sample.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 1. carrier frequency
def crlb_freq(snr, n):
    """CRLB on the frequency of one complex tone in AWGN (cycles/sample)^2 (Rife and Boorstyn 1974)."""
    return 6.0 / ((2 * np.pi) ** 2 * snr * n * (n ** 2 - 1))


def freq_ml(x, pad=16):
    """ML frequency of a single complex tone: periodogram peak, then golden-section refinement."""
    n = len(x)
    k = np.arange(n)
    spec = np.abs(np.fft.fft(x, pad * n))
    f0 = np.argmax(spec) / (pad * n)
    obj = lambda f: -np.abs(np.sum(x * np.exp(-2j * np.pi * f * k)))
    a, b = f0 - 1.0 / (pad * n), f0 + 1.0 / (pad * n)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(60):
        if obj(c) < obj(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    f = (a + b) / 2
    return (f + 0.5) % 1.0 - 0.5


# ---------------------------------------------------------------- 2. phase-locked loop
def pll_gains(bl_t, zeta=1 / np.sqrt(2)):
    """Proportional-integral gains of a second-order digital PLL (phase-detector and NCO gain 1).

    Standard design (Rice, Digital Communications, app. C): theta_n = BLT / (zeta + 1/(4 zeta)).
    """
    th = bl_t / (zeta + 1 / (4 * zeta))
    den = 1 + 2 * zeta * th + th ** 2
    return 4 * zeta * th / den, 4 * th ** 2 / den


def loop_impulse_response(k1, k2, n=20000):
    """Closed-loop response from phase-detector noise to NCO phase, linear model."""
    h = np.zeros(n)
    theta = integ = 0.0
    for i in range(n):
        e = (1.0 if i == 0 else 0.0) - theta
        integ += k2 * e
        theta = theta + k1 * e + integ
        h[i] = theta
    return h


def noise_bandwidth(k1, k2):
    """B_L T = (1/2) sum h_k^2 for the discrete closed loop."""
    h = loop_impulse_response(k1, k2)
    return 0.5 * np.sum(h ** 2)


def run_pll(y, k1, k2, data=None):
    """Track the carrier phase of unit-modulus symbols. With `data`, the loop is data-aided;
    without it, BPSK decision-directed (Costas-type: decide the symbol, then remove it).
    Returns the NCO phase estimate per sample (the estimate used for that sample)."""
    theta = integ = 0.0
    out = np.empty(len(y))
    for i, yi in enumerate(y):
        out[i] = theta
        z = yi * np.exp(-1j * theta)
        a = data[i] if data is not None else (1.0 if z.real >= 0 else -1.0)
        e = np.imag(z * np.conj(a))
        integ += k2 * e
        theta = theta + k1 * e + integ
    return out


# ---------------------------------------------------------------- 3. symbol timing
def rrc(alpha, sps, span=8):
    """Root-raised-cosine taps, unit energy."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif alpha > 0 and abs(abs(4 * alpha * ti) - 1) < 1e-9:
            h[i] = alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                                         + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))) / \
                   (np.pi * ti * (1 - (4 * alpha * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def matched_output(symbols, alpha, sps, tau, n0=0.0, rng=None):
    """Matched-filter output sampled at sps per symbol, delayed by tau symbols (fractional, by
    shifting the transmit pulse), with optional AWGN of variance n0 per symbol before the matched filter."""
    h = rrc(alpha, sps)
    up = np.zeros(len(symbols) * sps, complex)
    up[::sps] = symbols
    t = np.arange(len(h)) - (len(h) - 1) / 2
    htx = np.interp(t - tau * sps, t, h, left=0.0, right=0.0)
    s = np.convolve(up, htx)
    if n0 > 0:
        rng = rng or np.random.default_rng()
        w = np.sqrt(n0 * sps / 2) * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s)))
        s = s + w / np.sqrt(sps)
    return np.convolve(s, h)[len(h) - 1: len(h) - 1 + len(up)]


def gardner_s_curve(alpha, taus, n_sym=4000, seed=0):
    """Mean Gardner detector output e_k = Re{(y_k - y_{k-1}) conj(y_{k-1/2})} versus timing offset (2 sps)."""
    rng = np.random.default_rng(seed)
    a = rng.choice([-1.0, 1.0], n_sym) + 1j * rng.choice([-1.0, 1.0], n_sym)
    a /= np.sqrt(2)
    out = []
    for tau in taus:
        y = matched_output(a, alpha, 2, tau)[40:-40]
        on, mid = y[0::2], y[1::2]
        m = min(len(on) - 1, len(mid))
        e = np.real((on[1:m + 1] - on[:m]) * np.conj(mid[:m]))
        out.append(e.mean())
    return np.array(out)


def oerder_meyr(y4):
    """Feedforward timing estimate from 4 samples per symbol (Oerder and Meyr 1988), in symbols.
    tau_hat = -(1/2pi) arg sum |y(k/4)|^2 exp(-j 2 pi k / 4)."""
    k = np.arange(len(y4))
    return -np.angle(np.sum(np.abs(y4) ** 2 * np.exp(-2j * np.pi * k / 4))) / (2 * np.pi)


# ---------------------------------------------------------------- 4. frame synchronisation
def m_sequence(n=7, taps=(7, 6)):
    """Maximal-length sequence (+/-1) from a Fibonacci LFSR, length 2^n - 1."""
    reg = [1] * n
    out = []
    for _ in range(2 ** n - 1):
        out.append(reg[-1])
        fb = 0
        for t in taps:
            fb ^= reg[t - 1]
        reg = [fb] + reg[:-1]
    return 1.0 - 2.0 * np.array(out)


def pfa_threshold(pfa, n, n0):
    """Threshold on |c|^2 for c = sum conj(p_k) w_k over noise only: |c|^2 ~ Exp(mean n * n0),
    so P(|c|^2 > g) = exp(-g / (n n0))."""
    return -n * n0 * np.log(pfa)
