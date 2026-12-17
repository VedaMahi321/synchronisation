function check_sync
% Independent base-MATLAB checks of the synchronisation results (no toolboxes).
rng(11);
% 1. Frequency ML vs CRLB
n = 64; f = 0.1234; k = (0:n-1).';
for snr_db = [0 10]
    snr = 10^(snr_db/10); e = zeros(600,1);
    for i = 1:600
        x = exp(1j*(2*pi*f*k + 2*pi*rand)) + sqrt(1/snr/2)*(randn(n,1) + 1j*randn(n,1));
        e(i) = freq_ml(x) - f;
    end
    crlb = 6/((2*pi)^2*snr*n*(n^2-1)); r = var(e)/crlb;
    fprintf('CFO %2d dB: var/CRLB = %.3f\n', snr_db, r);
    assert(r > 0.85 && r < 1.25);
end
% 2. PLL bandwidth and phase-error variance (data-aided, QPSK)
for blt = [0.01 0.02]
    [k1,k2] = pll_gains(blt); bn = noise_bw(k1,k2);
    assert(abs(bn/blt - 1) < 0.03);
    N = 150000; snr = 10^1.5; phi = 0.7;
    d = exp(1j*pi/2*randi([0 3],N,1));
    y = d*exp(1j*phi) + sqrt(1/snr/2)*(randn(N,1) + 1j*randn(N,1));
    th = pll(y,k1,k2,d); err = angle(exp(1j*(phi - th(5001:end))));
    r = var(err)/(bn/snr);
    fprintf('PLL BLT %.2f: B_L T exact %.4f, var/theory = %.3f\n', blt, bn, r);
    assert(abs(r - 1) < 0.12);
end
% 3. Frequency offset: zero steady-state phase error for a second-order loop
[k1,k2] = pll_gains(0.02); N = 20000; kk = (0:N-1).'; df = 0.002;
th = pll(exp(2j*pi*df*kk),k1,k2,ones(N,1));
assert(max(abs(angle(exp(1j*(2*pi*df*kk(end-999:end) - th(end-999:end)))))) < 1e-6);
% 4. BPSK decision-directed loop locks modulo pi
N = 50000; b = sign(randn(N,1)); phi = 0.5;
[k1,k2] = pll_gains(0.01);
th = pll(b*exp(1j*phi) + sqrt(0.05)*(randn(N,1)+1j*randn(N,1)),k1,k2,[]);
est = angle(mean(exp(2j*th(end-4999:end))))/2;
fprintf('Costas BPSK: phase %.4f (true 0.5)\n', est); assert(abs(est - phi) < 0.03);
% 5. Gardner S-curve for a raised-cosine pulse is sinusoidal and odd
taus = linspace(-0.5,0.5,21); s = zeros(size(taus));
a = (sign(randn(4000,1)) + 1j*sign(randn(4000,1)))/sqrt(2);
for i = 1:numel(taus)
    yy = mf_out(a,0.5,2,taus(i)); yy = yy(41:end-40);
    on = yy(1:2:end); mid = yy(2:2:end); m = min(numel(on)-1,numel(mid));
    s(i) = mean(real((on(2:m+1) - on(1:m)).*conj(mid(1:m))));
end
sn = sin(2*pi*taus); A = (sn*s.')/(sn*sn.');
res = norm(s - A*sn)/norm(s);
fprintf('Gardner: amplitude %.4f, residual from sine %.3f\n', A, res);
assert(res < 0.06 && abs(s(11)) < 0.01*abs(A));
% 6. m-sequence and frame-sync false alarm
p = mseq(); nn = numel(p); assert(nn == 127);
for sh = 1:nn-1, assert(dot(p,circshift(p,sh)) == -1); end
g = -nn*log(1e-2); w = sqrt(0.5)*(randn(100000,nn) + 1j*randn(100000,nn));
pfa = mean(abs(w*p).^2 > g); fprintf('Frame sync Pfa %.4f (target 0.0100)\n', pfa);
assert(abs(pfa/1e-2 - 1) < 0.1);
disp('all synchronisation checks passed');
end

function f = freq_ml(x)
n = numel(x); pad = 16; k = (0:n-1).';
[~,i] = max(abs(fft(x,pad*n))); f0 = (i-1)/(pad*n);
obj = @(f) -abs(sum(x.*exp(-2j*pi*f*k)));
a = f0 - 1/(pad*n); b = f0 + 1/(pad*n); g = (sqrt(5)-1)/2;
c = b - g*(b-a); d = a + g*(b-a);
for it = 1:60
    if obj(c) < obj(d), b = d; else, a = c; end
    c = b - g*(b-a); d = a + g*(b-a);
end
f = mod((a+b)/2 + 0.5,1) - 0.5;
end

function [k1,k2] = pll_gains(blt)
z = 1/sqrt(2); th = blt/(z + 1/(4*z)); den = 1 + 2*z*th + th^2;
k1 = 4*z*th/den; k2 = 4*th^2/den;
end

function bn = noise_bw(k1,k2)
h = zeros(20000,1); th = 0; ig = 0;
for i = 1:20000
    e = (i == 1) - th; ig = ig + k2*e; th = th + k1*e + ig; h(i) = th;
end
bn = 0.5*sum(h.^2);
end

function out = pll(y,k1,k2,d)
th = 0; ig = 0; out = zeros(size(y));
for i = 1:numel(y)
    out(i) = th; z = y(i)*exp(-1j*th);
    if isempty(d), a = 1 - 2*(real(z) < 0); else, a = d(i); end
    e = imag(z*conj(a)); ig = ig + k2*e; th = th + k1*e + ig;
end
end

function h = rrc(al,sps)
t = (-8*sps:8*sps)/sps; h = zeros(size(t));
for i = 1:numel(t)
    ti = t(i);
    if abs(ti) < 1e-12
        h(i) = 1 - al + 4*al/pi;
    elseif abs(abs(4*al*ti) - 1) < 1e-9
        h(i) = al/sqrt(2)*((1+2/pi)*sin(pi/(4*al)) + (1-2/pi)*cos(pi/(4*al)));
    else
        h(i) = (sin(pi*ti*(1-al)) + 4*al*ti*cos(pi*ti*(1+al)))/(pi*ti*(1-(4*al*ti)^2));
    end
end
h = h/norm(h);
end

function y = mf_out(sym,al,sps,tau)
h = rrc(al,sps); up = zeros(numel(sym)*sps,1); up(1:sps:end) = sym;
t = (0:numel(h)-1) - (numel(h)-1)/2;
htx = interp1(t,h,t - tau*sps,'linear',0);
s = conv(up,htx(:)); y = conv(s,h(:)); L = numel(h);
y = y(L:L+numel(up)-1);
end

function p = mseq()
reg = ones(1,7); p = zeros(127,1);
for i = 1:127
    p(i) = reg(end); fb = xor(reg(7),reg(6)); reg = [fb reg(1:end-1)];
end
p = 1 - 2*p;
end
