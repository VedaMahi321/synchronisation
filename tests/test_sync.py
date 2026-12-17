import numpy as np
import pytest
from sync.core import (crlb_freq, freq_ml, pll_gains, noise_bandwidth, run_pll, gardner_s_curve,
                       matched_output, oerder_meyr, m_sequence, pfa_threshold)

RNG = np.random.default_rng(7)


def awgn(n, snr):
    return np.sqrt(1 / snr / 2) * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))


@pytest.mark.parametrize("snr_db", [0, 10])
def test_frequency_ml_meets_crlb_above_threshold(snr_db):
    snr, n, f = 10 ** (snr_db / 10), 64, 0.1234
    k = np.arange(n)
    e = np.array([freq_ml(np.exp(2j * np.pi * f * k + 1j * RNG.uniform(0, 2 * np.pi)) + awgn(n, snr)) - f
                  for _ in range(600)])
    assert abs(e.mean()) < 3 * np.sqrt(crlb_freq(snr, n) / 600) + 1e-6
    assert 0.85 < e.var() / crlb_freq(snr, n) < 1.25


@pytest.mark.parametrize("blt", [0.01, 0.02])
def test_pll_design_bandwidth_and_phase_noise(blt):
    k1, k2 = pll_gains(blt)
    bn = noise_bandwidth(k1, k2)
    assert bn == pytest.approx(blt, rel=0.03)            # design formula vs exact sum of h^2
    snr, n, phi = 10 ** 1.5, 150_000, 0.7
    data = np.exp(1j * np.pi / 2 * RNG.integers(0, 4, n))
    th = run_pll(data * np.exp(1j * phi) + awgn(n, snr), k1, k2, data)
    err = np.angle(np.exp(1j * (phi - th[5000:])))
    assert err.var() == pytest.approx(2 * bn / (2 * snr), rel=0.12)   # sigma^2 = sigma_e^2 * 2 B_L T
    assert abs(err.mean()) < 0.01


def test_second_order_pll_tracks_frequency_offset_without_steady_state_error():
    k1, k2 = pll_gains(0.02)
    n, df = 20_000, 0.002
    k = np.arange(n)
    th = run_pll(np.exp(2j * np.pi * df * k), k1, k2, np.ones(n))
    assert np.max(np.abs(np.angle(np.exp(1j * (2 * np.pi * df * k[-1000:] - th[-1000:]))))) < 1e-6


def test_bpsk_decision_directed_loop_locks_modulo_pi():
    n, phi = 50_000, 0.5
    b = RNG.choice([-1.0, 1.0], n)
    th = run_pll(b * np.exp(1j * phi) + awgn(n, 10.0), *pll_gains(0.01))
    est = np.angle(np.exp(2j * th[-5000:]).mean()) / 2                 # modulo-pi comparison
    assert abs(est - phi) < 0.03


def test_gardner_s_curve_is_odd_and_sinusoidal_for_raised_cosine():
    taus = np.linspace(-0.5, 0.5, 21)
    s = gardner_s_curve(0.5, taus)
    a = np.dot(np.sin(2 * np.pi * taus), s) / np.dot(np.sin(2 * np.pi * taus), np.sin(2 * np.pi * taus))
    assert np.linalg.norm(s - a * np.sin(2 * np.pi * taus)) / np.linalg.norm(s) < 0.06
    assert abs(s[10]) < 0.01 * abs(a)                                   # zero at the correct instant
    assert np.allclose(s, -s[::-1], atol=0.01 * abs(a))


def test_oerder_meyr_unbiased_and_variance_falls_at_least_as_one_over_length():
    rng = np.random.default_rng(3)
    var = {}
    for L in (64, 256):
        est = []
        for _ in range(400):
            a = (rng.choice([-1.0, 1.0], L + 40) + 1j * rng.choice([-1.0, 1.0], L + 40)) / np.sqrt(2)
            y = matched_output(a, 0.5, 4, 0.2, n0=10 ** -1.5, rng=rng)[80:80 + 4 * L]
            est.append(oerder_meyr(y))
        est = np.array(est)
        assert est.mean() == pytest.approx(0.2, abs=0.01)
        var[L] = est.var()
    assert var[64] / var[256] > 3.5                                     # 4x the data, ~4x (or better) less variance


def test_m_sequence_autocorrelation_and_frame_sync_false_alarm():
    p = m_sequence()
    n = len(p)
    assert n == 127
    side = [np.dot(p, np.roll(p, k)) for k in range(1, n)]
    assert np.all(np.array(side) == -1)                                 # two-valued autocorrelation
    g = pfa_threshold(1e-2, n, 1.0)
    w = np.sqrt(0.5) * (RNG.standard_normal((100_000, n)) + 1j * RNG.standard_normal((100_000, n)))
    pfa = np.mean(np.abs(w @ p) ** 2 > g)
    assert pfa == pytest.approx(1e-2, rel=0.1)
