# Synchronisation

[![checks](https://github.com/VedaMahi321/synchronisation/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/synchronisation/actions/workflows/checks.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416856.svg)](https://doi.org/10.5281/zenodo.25416856)

How a receiver finds the carrier frequency, the carrier phase, the symbol instant and the start of a frame, each
built from its definition and checked against a closed-form result. Every check is implemented twice, in Python
([sync/core.py](sync/core.py), [tests/test_sync.py](tests/test_sync.py)) and independently in base MATLAB
([matlab/check_sync.m](matlab/check_sync.m)).

Conventions: complex baseband, unit symbol energy, complex AWGN of variance N0, SNR = Es/N0, frequency in cycles
per sample.

## 1. Carrier frequency: ML estimate against the Cramer-Rao bound

For one complex tone in AWGN the ML frequency is the peak of the periodogram. Here: a 16x zero-padded FFT, then a
golden-section search on |sum x_k exp(-j 2 pi f k)|. The bound (Rife and Boorstyn 1974):

    var(f_hat) >= 6 / ((2 pi)^2 SNR N (N^2 - 1))

**Checked:** N = 64, 600 trials, random phase: var / CRLB = 0.85 to 1.25 at 0 dB and 10 dB (measured about 1.04 to
1.10 in Python, 0.91 to 1.06 in MATLAB), mean error within its Monte Carlo error. Below about -5 dB the estimator
leaves the bound (threshold effect); that region is not tested here.

## 2. Carrier phase: second-order PLL

Phase detector e_k = Im{ y_k exp(-j theta_k) conj(a_k) }, proportional-integral loop filter, NCO gain 1. Gains from
the standard design (Rice, *Digital Communications*, app. C), with theta_n = B_L T / (zeta + 1/(4 zeta)):

    K1 = 4 zeta theta_n / (1 + 2 zeta theta_n + theta_n^2),   K2 = 4 theta_n^2 / (1 + 2 zeta theta_n + theta_n^2)

The exact loop noise bandwidth is B_L T = (1/2) sum h_k^2 over the closed-loop impulse response, and in the linear
region the phase-error variance is the detector noise variance times 2 B_L T:

    var(phi) = (N0 / (2 Es)) * 2 B_L T = B_L T / SNR

**Checked:**
- designed vs exact B_L T within 3 % (0.01 -> 0.0101, 0.02 -> 0.0204);
- data-aided QPSK at 15 dB, 150 000 symbols: measured phase-error variance within 12 % of B_L T / SNR;
- a frequency offset of 0.002 cycles/sample is tracked with zero steady-state phase error (the integrator
  absorbs it; a first-order loop would leave a constant error);
- BPSK decision-directed (Costas-type) loop locks to the true phase **modulo pi**: the pi ambiguity is inherent and
  is resolved in practice by a known preamble or differential coding.

## 3. Symbol timing

**Gardner detector** (2 samples per symbol): e_k = Re{(y_k - y_{k-1}) conj(y_{k-1/2})}. For a raised-cosine overall
pulse its mean output against the timing offset (the S-curve) is a sinusoid, A sin(2 pi tau / T), zero at the
correct instant and odd.
**Checked:** roll-off 0.5, 4000 QPSK symbols, 21 offsets: residual from the fitted sine below 6 % (measured 3.7-3.8 %),
S(0) below 1 % of the amplitude, odd symmetry.

**Oerder-Meyr square-law estimator** (feedforward, 4 samples per symbol):

    tau_hat = -(1 / 2 pi) arg sum_k |y(kT/4)|^2 exp(-j 2 pi k / 4)

**Checked:** true offset 0.2 T at 15 dB: mean within 0.01 T, and 4x more data cuts the variance by more than 3.5x.
Observed: the reduction is about 5x between 64 and 256 symbols, so short blocks carry extra variance beyond the 1/L
law, and there is a small bias of about +0.003 T. Both are reported, not hidden.

## 4. Frame synchronisation

A length-127 maximal-length sequence (LFSR taps 7, 6) has a two-valued periodic autocorrelation: 127 at zero lag, -1
everywhere else. Over noise only, the correlator output c = sum p_k w_k is complex Gaussian, so |c|^2 is exponential
with mean N N0 and the threshold for a false-alarm probability P_fa is

    gamma = -N N0 ln(P_fa)

**Checked:** all 126 off-peak lags equal -1; at P_fa = 0.01, 100 000 noise-only trials give 0.0101 (within 10 %).

## Run

    pip install -r requirements.txt
    pytest -q
    # MATLAB, no toolboxes:
    cd matlab; check_sync

## References

- D. C. Rife, R. R. Boorstyn, "Single-tone parameter estimation from discrete-time observations", IEEE Trans.
  Inf. Theory, 1974.
- F. M. Gardner, "A BPSK/QPSK timing-error detector for sampled receivers", IEEE Trans. Commun., 1986.
- M. Oerder, H. Meyr, "Digital filter and square timing recovery", IEEE Trans. Commun., 1988.
- M. Rice, *Digital Communications: A Discrete-Time Approach*, Pearson, 2009.
- U. Mengali, A. N. D'Andrea, *Synchronization Techniques for Digital Receivers*, Plenum, 1997.

MIT licence.
