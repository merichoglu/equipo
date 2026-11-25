"""Exact tabular MDP solver on a 7x7 U-wall trap GridWorld: exact policy gradient, exact
expected GAE gradient with potential-based shaping (PBRS) leakage, APRP, and exact
simplex policy-optimisation trajectories (PPO-Clip / SPO / BIPO-chi2 / BIPO-chi2+APRP)."""
from __future__ import annotations

import numpy as np

from .simplex_solvers import solve, tau_of

GAMMA = 0.97
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
N = 7
GOAL = (0, 3)
START = (3, 3)
# U-shaped wall, opening DOWNWARD: top bar row 2 cols 1..5, side walls col 1 & 5 rows 3..4.
WALLS = {(2, c) for c in range(1, 6)} | {(r, 1) for r in (3, 4)} | {(r, 5) for r in (3, 4)}


class GridMDP:
    def __init__(self, gamma=GAMMA):
        self.gamma = gamma
        self.cells = [(r, c) for r in range(N) for c in range(N) if (r, c) not in WALLS]
        self.idx = {s: i for i, s in enumerate(self.cells)}
        self.S, self.A = len(self.cells), 4
        self.goal = self.idx[GOAL]
        P = np.zeros((self.S, self.A, self.S))
        R = np.zeros((self.S, self.A))
        for s, (r, c) in enumerate(self.cells):
            for a, (dr, dc) in enumerate(ACTIONS):
                if s == self.goal:
                    P[s, a, s] = 1.0
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < N and 0 <= nc < N) or (nr, nc) in WALLS:
                    nr, nc = r, c
                s2 = self.idx[(nr, nc)]
                P[s, a, s2] = 1.0
                R[s, a] = 1.0 if s2 == self.goal else 0.0
        self.P, self.R = P, R
        self.rho0 = np.zeros(self.S)
        self.rho0[self.idx[START]] = 1.0
        # critic features (low-rank, cannot represent U-wall structure or the potentials)
        rr = np.array([c[0] for c in self.cells]) / (N - 1)
        cc = np.array([c[1] for c in self.cells]) / (N - 1)
        self.feat = np.stack([np.ones(self.S), rr, cc], 1)
        gr, gc = GOAL
        self.phi_euclid = -np.array([np.hypot(r - gr, c - gc) for r, c in self.cells])
        self.v_star = self.optimal_values()
        self.phi_vstar = self.v_star.copy()

    # ---- exact quantities
    def optimal_values(self, iters=5000):
        V = np.zeros(self.S)
        for _ in range(iters):
            V2 = (self.R + self.gamma * self.P @ V).max(1)
            V2[self.goal] = 0
            if np.abs(V2 - V).max() < 1e-14:
                V = V2
                break
            V = V2
        return V

    def quantities(self, pi):
        g = self.gamma
        Ppi = np.einsum("sa,sat->st", pi, self.P)
        rpi = (pi * self.R).sum(1)
        I = np.eye(self.S)
        V = np.linalg.solve(I - g * Ppi, rpi)
        Q = self.R + g * self.P @ V
        A = Q - V[:, None]
        d = (1 - g) * np.linalg.solve(I - g * Ppi.T, self.rho0)
        return dict(Ppi=Ppi, V=V, Q=Q, A=A, d=d, J=float(self.rho0 @ V))

    def true_grad(self, theta):
        pi = softmax(theta)
        q = self.quantities(pi)
        return q["d"][:, None] * pi * q["A"] / (1 - self.gamma)

    def J_theta(self, theta):
        return self.quantities(softmax(theta))["J"]

    # ---- exact expected GAE advantage with shaping
    def gae_adv(self, pi, Ppi, Vt, Phi, beta, lam):
        """E[ sum_l (g lam)^l delta_{t+l} | s_t=s, a_t=a ] exactly, with shaped reward
        r + beta (g Phi(s') - Phi(s)), critic Vt (Vt(goal)=Phi(goal)=0)."""
        g = self.gamma
        rs = self.R + beta * (g * self.P @ Phi - Phi[:, None])
        delta = rs + g * self.P @ Vt - Vt[:, None]
        dpi = (pi * delta).sum(1)
        w = np.linalg.solve(np.eye(self.S) - g * lam * Ppi, dpi)
        return delta + g * lam * self.P @ w

    def grad_from_adv(self, pi, d, Aadv):
        base = (pi * Aadv).sum(1, keepdims=True)
        return d[:, None] * pi * (Aadv - base) / (1 - self.gamma)

    # ---- critics
    def ridge_critic(self, target, d, alpha=1e-3):
        D = np.diag(d)
        F = self.feat
        w = np.linalg.solve(F.T @ D @ F + alpha * np.eye(F.shape[1]), F.T @ D @ target)
        v = F @ w
        v[self.goal] = 0.0
        return v

    def aprp(self, Vpsi, target, Phi, d, alpha=1e-6):
        """APRP: V_hat = V_psi + eta*Phi + c.  (V_psi, eta, c) are the d^pi-weighted least-squares
        fixed point: V_psi = F w is refit on target - eta*Phi - c (Frisch-Waugh: eta, c are the
        coefficients of [Phi, 1] after projecting out the critic features F).  Vpsi arg is ignored
        (kept for API symmetry) -- the fit is joint."""
        D = np.diag(d + 1e-12)
        X = np.concatenate([self.feat, Phi[:, None]], 1)
        coef = np.linalg.solve(X.T @ D @ X + alpha * np.eye(X.shape[1]), X.T @ D @ target)
        eta = coef[-1]
        c = coef[0]  # constant column of F plays the role of c_hat
        Vps = self.feat[:, 1:] @ coef[1:-1]
        v = Vps + eta * Phi + c
        v[self.goal] = 0.0
        return v, np.array([eta, c])


def softmax(theta):
    z = theta - theta.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.sum(a * b) / (na * nb)) if na > 1e-300 and nb > 1e-300 else float("nan")


def deceptive_policy(mdp, kappa=1.5):
    """softmax over -euclid-distance-to-goal of next cell (walks into the wall)."""
    theta = np.zeros((mdp.S, 4))
    for s, (r, c) in enumerate(mdp.cells):
        for a, (dr, dc) in enumerate(ACTIONS):
            s2 = int(np.argmax(mdp.P[s, a]))
            theta[s, a] = kappa * mdp.phi_euclid[s2]
    return theta


def potentials(mdp):
    return {"v_star": mdp.phi_vstar, "euclid": mdp.phi_euclid}


# ------------------------------------------------------------ gradient / leakage sweep
LAMBDAS = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0]
BETAS = [-10, 0, 1, 5, 10, 50]


def gradient_sweep(mdp):
    rows = []
    pols = {"uniform": np.zeros((mdp.S, 4)), "deceptive": deceptive_policy(mdp)}
    for pname, theta in pols.items():
        pi = softmax(theta)
        q = mdp.quantities(pi)
        gtrue = mdp.true_grad(theta)
        gn = np.linalg.norm(gtrue)
        for pot_name, Phi in potentials(mdp).items():
            for beta in BETAS:
                shaped_V = q["V"] - beta * Phi  # exact shaped value of pi
                critics = {
                    "linear": mdp.ridge_critic(shaped_V, q["d"]),
                    "oracle": shaped_V,          # exact shaped critic (sanity: no leakage for any lambda)
                    "unshaped_oracle": q["V"],   # critic ignorant of the potential
                }
                for lam in LAMBDAS:
                    for cname, Vt in critics.items():
                        for aprp in (False, True):
                            if aprp and cname != "linear":
                                continue
                            V_use, eta = (Vt, None)
                            if aprp:
                                V_use, coef = mdp.aprp(Vt, shaped_V, Phi, q["d"])
                                eta = float(coef[0])
                            Aadv = mdp.gae_adv(pi, q["Ppi"], V_use, Phi, beta, lam)
                            g = mdp.grad_from_adv(pi, q["d"], Aadv)
                            rows.append(dict(policy=pname, potential=pot_name, beta=beta, lam=lam,
                                             critic=cname, aprp=aprp, eta_hat=eta,
                                             cosine=cos(g, gtrue),
                                             rel_err=float(np.linalg.norm(g - gtrue) / gn),
                                             improvement_dir=float(np.sum(g * gtrue) / max(np.linalg.norm(g), 1e-300) / gn)))
    return rows


def leakage_identity_check(mdp, lam=0.9, beta=7.0, seed=0):
    """Numerical identities. (i) lam=1: expected GAE grad equals true grad for ANY critic/beta.
    (ii) exact shaped critic: A_GAE == A_pi for every lambda. (iii) beta-shift leak:
    with exact unshaped critic V^pi, A_GAE - A^pi == beta * leak(s,a), where
    leak = g(1-lam) E[sum (g lam)^l Phi_{t+l+1}] - (Phi_t - g E[Phi_{t+1}]-style state terms)."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(mdp.S, 4))
    pi = softmax(theta)
    q = mdp.quantities(pi)
    Phi = mdp.phi_euclid
    gt = mdp.true_grad(theta)
    out = {}
    Vrand = rng.normal(size=mdp.S)
    Vrand[mdp.goal] = 0
    A1 = mdp.gae_adv(pi, q["Ppi"], Vrand, Phi, beta, 1.0)
    out["lam1_grad_err_random_critic"] = float(np.abs(mdp.grad_from_adv(pi, q["d"], A1) - gt).max())
    A2 = mdp.gae_adv(pi, q["Ppi"], q["V"] - beta * Phi, Phi, beta, lam)
    out["exact_shaped_critic_adv_err"] = float(np.abs(A2 - q["A"]).max())
    # closed-form leak (g(1-lam) sum (g lam)^l Phi_{t+l+1}), conditioned on (s,a)
    g = mdp.gamma
    M = np.linalg.inv(np.eye(mdp.S) - g * lam * q["Ppi"])
    Ephi_next_sa = mdp.P @ (M @ (q["Ppi"] @ Phi))  # E[sum_l (g lam)^l Phi_{t+l+2}] ... build directly:
    # sum_l (g lam)^l Phi_{t+l+1} given (s,a) = P(s'|s,a) [ Phi(s') + g lam * (M Ppi Phi)(s') ]  = P @ (M Phi)
    leak_sum = mdp.P @ (M @ Phi)
    A3 = mdp.gae_adv(pi, q["Ppi"], q["V"], Phi, beta, lam)
    # A3 - A_pi = beta * ( -Phi(s)*[telescoped] ...) -> state term cancels in the centered form:
    pred = beta * g * (1 - lam) * leak_sum
    c = lambda X: X - (pi * X).sum(1, keepdims=True)
    # unshaped oracle critic V^pi: lam-weighted TD error with true V gives A^pi exactly; shaping adds
    # beta * sum (g lam)^l (g Phi' - Phi) = beta(-Phi_t + g(1-lam) sum (g lam)^l Phi_{t+l+1})
    out["leak_formula_err_centered"] = float(np.abs(c(A3 - q["A"]) - c(pred)).max())
    out["leak_magnitude_centered"] = float(np.abs(c(pred)).max())
    return out


# ------------------------------------------------------------ policy-optimisation trajectories
def run_optimisation(mdp, method, Phi, beta, use_aprp=False, eps=0.2, lam=0.95, iters=150):
    pi = np.full((mdp.S, 4), 0.25)
    Js, dead, reach = [], [], []
    Jstar = float(mdp.rho0 @ mdp.v_star)
    for _ in range(iters):
        q = mdp.quantities(pi)
        Js.append(q["J"])
        dead.append(int(((pi < 1e-12) & (q["d"][:, None] > 1e-8)).sum()))
        Vt = mdp.ridge_critic(q["V"] - beta * Phi, q["d"])
        if use_aprp:
            Vt, _ = mdp.aprp(Vt, q["V"] - beta * Phi, Phi, q["d"])
        Aadv = mdp.gae_adv(pi, q["Ppi"], Vt, Phi, beta, lam)
        new = pi.copy()
        for s in range(mdp.S):
            if s == mdp.goal or q["d"][s] < 1e-10:
                continue
            sup = pi[s] > 0
            p = pi[s, sup]
            Ah = Aadv[s, sup]
            if len(p) < 2:
                continue
            tau = np.sqrt(np.sum(p * (Ah - np.sum(p * Ah)) ** 2))  # shift-independent scale
            if method in ("bipo_chi2", "bipo_kl") and tau < 1e-12:
                continue
            r = solve(method, p, Ah, eps, tau)
            new[s, sup] = p * r
            new[s] /= new[s].sum()
        pi = new
    q = mdp.quantities(pi)
    Js.append(q["J"])
    return dict(J=Js, J_final=Js[-1], J_star=Jstar, frac_optimal=Js[-1] / Jstar,
                dead_actions_final=int(((pi < 1e-12) & (q["d"][:, None] > 1e-8)).sum()),
                dead_actions_traj=dead,
                max_J_ratio_first50=float(np.max(Js[:50]) / Jstar))


def optimisation_sweep(mdp, iters=150):
    out = []
    cfgs = [("euclid", 0), ("euclid", 10), ("euclid", 50), ("euclid", -10), ("v_star", 10), ("v_star", 50)]
    pots = potentials(mdp)
    runs = [("ppo_clip", False), ("spo", False), ("bipo_chi2", False), ("bipo_chi2", True)]
    for pn, beta in cfgs:
        for m, ap in runs:
            res = run_optimisation(mdp, m, pots[pn], beta, use_aprp=ap, iters=iters)
            res.update(potential=pn, beta=beta, method=m + ("+aprp" if ap else ""))
            out.append(res)
    return out
