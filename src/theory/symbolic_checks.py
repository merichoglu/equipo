"""SymPy / quadrature verification of PBRS-GAE telescoping, baseline-invariance condition,
and heteroscedastic-noise inward drift of the PPO-clip surrogate."""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy import integrate, stats


# ------------------------------------------------------------ 1. PBRS-GAE telescoping
def pbrs_gae_finite(H: int):
    """sum_{l<H}(g*lam)^l (g*Phi_{l+1} - Phi_l)  ==
       -Phi_0 + g(1-lam) sum_{l<=H-2} (g lam)^l Phi_{l+1} + g (g lam)^{H-1} Phi_H   (exact, symbolic)."""
    g, lam = sp.symbols("gamma lambda")
    Phi = sp.symbols(f"Phi0:{H + 1}")
    lhs = sum((g * lam) ** l * (g * Phi[l + 1] - Phi[l]) for l in range(H))
    rhs = (-Phi[0] + g * (1 - lam) * sum((g * lam) ** l * Phi[l + 1] for l in range(H - 1))
           + g * (g * lam) ** (H - 1) * Phi[H])
    return sp.simplify(sp.expand(lhs - rhs)) == 0


def pbrs_gae_infinite():
    """Infinite horizon, Phi_k = a + b rho^k (|rho|<=1... |g lam|<1): geometric sums in closed form
    (sum_l q^l = 1/(1-q), sum_l (q rho)^l = 1/(1-q rho)); identity must hold exactly."""
    g, lam, a, b, rho = sp.symbols("gamma lambda a b rho")
    q = g * lam
    geo = lambda x: 1 / (1 - x)
    # sum_l q^l Phi_{l+1} = a/(1-q) + b rho /(1-q rho);  sum_l q^l Phi_l = a/(1-q) + b/(1-q rho)
    S_next = a * geo(q) + b * rho * geo(q * rho)
    S_cur = a * geo(q) + b * geo(q * rho)
    lhs = g * S_next - S_cur
    rhs = -(a + b) + g * (1 - lam) * S_next
    return sp.simplify(lhs - rhs) == 0


# ------------------------------------------------------------ 2. mixed partial condition
def mixed_partials():
    """d^2 psi / dr dAhat in each smooth region, for the four surrogates."""
    r, A, eps, tau = sp.symbols("r A epsilon tau", positive=True)
    out = {}
    # PPO-clip: region-wise smooth forms (A>0 / A<0 ; r<1-eps, mid, >1+eps)
    ppo = {
        "A>0,r<1-eps": r * A, "A>0,mid": r * A, "A>0,r>1+eps": (1 + eps) * A,
        "A<0,r<1-eps": (1 - eps) * A, "A<0,mid": r * A, "A<0,r>1+eps": r * A,
    }
    out["ppo_clip"] = {k: sp.simplify(sp.diff(v, r, A)) for k, v in ppo.items()}
    # SPO: |A| = s A, s=+-1
    spo = {}
    for s in (1, -1):
        spo[f"sign(A)={s}"] = sp.simplify(sp.diff(r * A - s * A / (2 * eps) * (r - 1) ** 2, r, A))
    out["spo"] = spo
    out["bipo_chi2"] = {"all": sp.simplify(sp.diff(r * A - tau / (2 * eps) * (r - 1) ** 2, r, A))}
    out["bipo_kl"] = {"all": sp.simplify(sp.diff(r * A - tau / eps * (r * sp.log(r) - r + 1), r, A))}
    return {k: {kk: str(vv) for kk, vv in v.items()} for k, v in out.items()}


def mixed_partial_verdicts():
    mp = mixed_partials()
    res = {}
    for m, d in mp.items():
        vals = set(d.values())
        res[m] = {"mixed_partials": d, "constant_c1": len(vals) == 1 and next(iter(vals)) == "1"}
    return res


def shift_invariance_symbolic():
    """psi(r,A+db)-psi(r,A) for chi2 and KL equals db*r (plus r-free term) => sum_a p_a (.) constant on simplex."""
    r, A, db, eps, tau = sp.symbols("r A db epsilon tau", positive=True)
    chi = lambda a: r * a - tau / (2 * eps) * (r - 1) ** 2
    kl = lambda a: r * a - tau / eps * (r * sp.log(r) - r + 1)
    return {
        "bipo_chi2": str(sp.simplify(chi(A + db) - chi(A))),
        "bipo_kl": str(sp.simplify(kl(A + db) - kl(A))),
        "spo_(A>0,A+db>0)": str(sp.simplify(
            (r * (A + db) - (A + db) / (2 * eps) * (r - 1) ** 2) - (r * A - A / (2 * eps) * (r - 1) ** 2))),
    }


# ------------------------------------------------------------ 3. Gaussian-noise PPO-clip expectation
def clip_expectation(r, A, sigma, eps):
    """E_xi~N(0,s^2)[ min(r(A+xi), clip(r)(A+xi)) ] closed form for any r>=0, and dL/dr.

    X=A+xi. E[X+]=A Phi(A/s)+s phi(A/s); E[X-]=s phi(A/s) - A Phi(-A/s).
    r>1+eps : L=(1+eps)E[X+] - r E[X-]   -> dL/dr = -E[X-]   (<0 if A<=0 or noisy: inward drift)
    r<1-eps : L= r E[X+] - (1-eps)E[X-]  -> dL/dr = +E[X+]
    mid     : L= r A,                    -> dL/dr = A
    """
    z = A / sigma
    Xp = A * stats.norm.cdf(z) + sigma * stats.norm.pdf(z)
    Xm = sigma * stats.norm.pdf(z) - A * stats.norm.cdf(-z)
    if r > 1 + eps:
        return (1 + eps) * Xp - r * Xm, -Xm
    if r < 1 - eps:
        return r * Xp - (1 - eps) * Xm, Xp
    return r * A, A


def clip_expectation_quad(r, A, sigma, eps):
    f = lambda x: min(r * (A + x), np.clip(r, 1 - eps, 1 + eps) * (A + x)) * stats.norm.pdf(x, scale=sigma)
    v, _ = integrate.quad(f, -12 * sigma, 12 * sigma, points=[-A], epsabs=1e-13, epsrel=1e-13, limit=400)
    return v


def noise_drift_sweep(eps=0.2):
    rows = []
    max_err = 0.0
    for A in (-1.0, -0.3, 0.0, 0.3, 1.0):
        for sigma in (0.1, 0.5, 1.0, 2.0):
            for r in (0.0, 0.3, 0.7, 0.85, 1.0, 1.15, 1.3, 2.0, 5.0):
                L, dL = clip_expectation(r, A, sigma, eps)
                Lq = clip_expectation_quad(r, A, sigma, eps)
                h = 1e-5
                dq = (clip_expectation_quad(r + h, A, sigma, eps) - clip_expectation_quad(max(r - h, 0), A, sigma, eps)) / (r + h - max(r - h, 0)) if abs(r - (1 + eps)) > 1e-3 and abs(r - (1 - eps)) > 1e-3 else dL
                err = abs(L - Lq)
                max_err = max(max_err, err)
                rows.append(dict(A=A, sigma=sigma, r=r, eps=eps, L=L, dL_dr=dL, L_quad=Lq,
                                 abs_err=err, dL_fd_err=abs(dL - dq)))
    # inward drift: A=0 => dL/dr = -sigma phi(0) (r>1+eps), +sigma phi(0) (r<1-eps)
    drift = [dict(sigma=s, outer_drift_hi=clip_expectation(1.5, 0.0, s, eps)[1],
                  outer_drift_lo=clip_expectation(0.5, 0.0, s, eps)[1],
                  predicted=s * stats.norm.pdf(0)) for s in (0.1, 0.5, 1.0, 2.0)]
    return {"eps": eps, "max_abs_err_vs_quad": max_err,
            "max_deriv_err": max(r["dL_fd_err"] for r in rows), "rows": rows, "drift_A0": drift}
