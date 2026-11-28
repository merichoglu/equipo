"""Numerical verification of the theorems/propositions in
'Broken Symmetries in PPO and Equivariant Proximal Optimization'."""
import numpy as np
from scipy.optimize import linprog
from scipy.integrate import quad
from scipy.stats import norm

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
EPS = 0.2


def hdr(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------- Theorem 1
def ppo_lp(pi, A, eps=EPS):
    """Exact PPO-Clip simplex LP. Vars: r (K), t (K). max sum pi t.
    t <= A r ; t <= A*c, c = 1+eps if A>0 else 1-eps ; sum pi r = 1 ; r>=0."""
    K = len(pi)
    c = np.where(A > 0, 1 + eps, 1 - eps)
    obj = np.concatenate([np.zeros(K), -pi])
    A_ub, b_ub = [], []
    for a in range(K):
        row = np.zeros(2 * K); row[K + a] = 1; row[a] = -A[a]; A_ub.append(row); b_ub.append(0)
        row = np.zeros(2 * K); row[K + a] = 1; A_ub.append(row); b_ub.append(A[a] * c[a])
    A_eq = [np.concatenate([pi, np.zeros(K)])]
    bounds = [(0, None)] * K + [(None, None)] * K
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs")
    opt = -res.fun
    # range of each r_a over the optimal face
    lo, hi = np.zeros(K), np.zeros(K)
    A_ub2 = A_ub + [list(-np.concatenate([np.zeros(K), pi]))]
    b_ub2 = b_ub + [-(opt - 1e-9)]
    for a in range(K):
        e = np.zeros(2 * K); e[a] = 1
        lo[a] = linprog(e, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs").fun
        hi[a] = -linprog(-e, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs").fun
    return opt, lo, hi


def ppo_obj(pi, A, r, eps=EPS):
    return np.sum(pi * np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A))


hdr("THEOREM 1 / Table 2: three-action example")
pi3 = np.ones(3) / 3
A3 = np.array([1.0, 0.5, -1.5])
for db in [0.0, -1.5, 2.0]:
    opt, lo, hi = ppo_lp(pi3, A3 + db)
    print(f"db={db:+.1f}: opt={opt:.4f}  r range per action lo={lo} hi={hi}")
print("Centered: objective at (1.2,1.2,0.6) =", ppo_obj(pi3, A3, np.array([1.2, 1.2, 0.6])),
      " at (1.8,1.2,0.0) =", ppo_obj(pi3, A3, np.array([1.8, 1.2, 0.0])))

hdr("THEOREM 1: annihilation already at db=0 (K=10)")
pi10 = np.ones(10) / 10
A10 = np.array([0.1] * 9 + [-0.9])
print("mean A =", A10 @ pi10)
opt, lo, hi = ppo_lp(pi10, A10)
print("r range of the negative action at db=0:", lo[-1], hi[-1])

hdr("THEOREM 1 regime II: is r*=1-eps forced for sign-flipped actions?")
A = np.array([0.2] * 8 + [0.05, -1.65]); print("mean A =", A @ pi10)
db = -0.1  # flips action 9 (A=0.05) only; -A1=-0.2 < db < -A_K
opt, lo, hi = ppo_lp(pi10, A + db)
print(f"db={db}: sign-flipped action r range [{lo[8]:.4f}, {hi[8]:.4f}]  (paper: exactly {1-EPS})")

hdr("THEOREM 1 regime I: formula (5) with random non-uniform pi_old")
for trial in range(3):
    K = 6
    pi = rng.dirichlet(np.ones(K))
    A = rng.normal(size=K); A -= pi @ A
    db = -A.max() - 0.5
    opt, lo, hi = ppo_lp(pi, A + db)
    a = A.argmax()
    pred = 1 + EPS * (1 - pi[a]) / pi[a]
    print(f"r*(a*) LP [{lo[a]:.5f},{hi[a]:.5f}] formula {pred:.5f}; others lo/hi in [{np.delete(lo,a).min():.4f},{np.delete(hi,a).max():.4f}]")
print("K=32 uniform regime-I limit 1+31*0.2 =", 1 + 31 * EPS, "; pi(a*) giving 8.2:", EPS / (8.2 - 1 + EPS))

hdr("THEOREM 1 regime III: count of zeroed actions vs floor(K eps/(1+eps))")
bad = []
for K in [3, 5, 6, 7, 10, 16, 32, 64, 128]:
    pi = np.ones(K) / K
    A = np.linspace(1, -1, K); A -= A.mean()
    opt, lo, hi = ppo_lp(pi, A + (-A.min() + 1.0))
    nzero = int(np.sum(hi < 1e-5)); pred = int(np.floor(K * EPS / (1 + EPS)))
    bad.append((K, nzero, pred))
print("(K, LP zeros, formula):", bad)

# ---------------------------------------------------------------- SPO asymptotics
hdr("THEOREM 1 / Appendix A: SPO limits and sign of the O(1/db) term")


def spo_opt(pi, Ah, eps=EPS):
    def r_of(nu):
        r = np.where(Ah < 0, 1 - eps + eps * nu / Ah, 1 + eps - eps * nu / Ah)
        return np.maximum(r, 0)
    lo, hi = -1e9, 1e9
    for _ in range(400):
        mid = (lo + hi) / 2
        if pi @ r_of(mid) > 1: lo = mid
        else: hi = mid
    return r_of((lo + hi) / 2)


pi = np.array([0.2, 0.3, 0.5]); A = np.array([1.0, 0.2, -0.52]); A -= pi @ A
print("A centered:", A)
r = spo_opt(pi, A + (-A[0] - 1e-7))
print("db -> -A1^-: r1 =", r[0], " formula 1+eps(1-pi1)/pi1 =", 1 + EPS * (1 - pi[0]) / pi[0])
for db in [-1e4, 1e4]:
    r = spo_opt(pi, A + db)
    print(f"db={db:+.0e}: (r-1)*db/eps = {(r-1)*db/EPS}   paper (Abar-A) = {-A}   alt (A-Abar) = {A}")

# ---------------------------------------------------------------- Prop 1
hdr("PROPOSITION 1: eq.(6) when a shift flips the sign of a clipped action")


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def L_ppo(z, pi_old, Ah):
    r = softmax(z) / pi_old
    return ppo_obj(pi_old, Ah, r)


def grad(f, z, h=1e-6):
    g = np.zeros_like(z)
    for j in range(len(z)):
        e = np.zeros_like(z); e[j] = h
        g[j] = (f(z + e) - f(z - e)) / (2 * h)
    return g


pi_old = np.ones(4) / 4
target = np.array([0.325, 0.25, 0.25, 0.175])  # ratios 1.3, 1, 1, 0.7
z = np.log(target)
Ah = np.array([0.5, 0.3, -0.2, -0.6])
print("ratios:", softmax(z) / pi_old)
db = -1.0
g0 = grad(lambda q: L_ppo(q, pi_old, Ah), z)
g1 = grad(lambda q: L_ppo(q, pi_old, Ah + db), z)
p = softmax(z); r = p / pi_old
act = ~(((Ah > 0) & (r > 1 + EPS)) | ((Ah < 0) & (r < 1 - EPS)))
Mact = p[act].sum()
pred = db * p * (act.astype(float) - Mact)
print("active set (original A):", act)
print("true gradient change :", g1 - g0)
print("eq.(6) prediction    :", pred)
print("max abs error        :", np.abs(g1 - g0 - pred).max())
# No-flip case: shift +0.1 keeps signs
g2 = grad(lambda q: L_ppo(q, pi_old, Ah + 0.1), z)
print("no-flip shift +0.1 error:", np.abs(g2 - g0 - 0.1 * p * (act - Mact)).max())

# ---------------------------------------------------------------- Prop 2
hdr("PROPOSITION 2: noise-averaged slopes at A=0")
xi = rng.normal(size=4_000_000)
for (r1, r2) in [(1.5, 1.6), (0.4, 0.5)]:
    f1 = np.mean(np.minimum(r1 * xi, np.clip(r1, 0.8, 1.2) * xi))
    f2 = np.mean(np.minimum(r2 * xi, np.clip(r2, 0.8, 1.2) * xi))
    print(f"slope on [{r1},{r2}] = {(f2-f1)/(r2-r1):+.4f}   predicted {(-1 if r1>1 else 1)*norm.pdf(0):+.4f}")

# ---------------------------------------------------------------- Theorem 2
hdr("THEOREM 2: PBRS-GAE identity (finite H, bootstrap) and sign of offset")
H, gam, lam, beta = 12, 0.97, 0.9, 3.0
S = H + 1
r = rng.normal(size=H); Phi = rng.normal(size=S); V = rng.normal(size=S)


def gae(rw, V, gam, lam):
    d = rw + gam * V[1:] - V[:-1]
    return sum((gam * lam) ** l * d[l] for l in range(len(d)))


rt = r + beta * (gam * Phi[1:] - Phi[:-1])
lhs = gae(rt, V, gam, lam) - gae(r, V, gam, lam)
rhs = beta * (-Phi[0] + gam * (1 - lam) * sum((gam * lam) ** l * Phi[l + 1] for l in range(H - 1))
              + gam * (gam * lam) ** (H - 1) * Phi[H])
print("finite-H identity error:", abs(lhs - rhs))
print("shaped GAE(V) == unshaped GAE(V+beta*Phi):", abs(gae(rt, V, gam, lam) - gae(r, V + beta * Phi, gam, lam)))
lhs1 = gae(rt, V, gam, 1.0) - gae(r, V, gam, 1.0)
print("lambda=1, truncated: residual =", lhs1, " -beta*Phi_t =", -beta * Phi[0],
      " extra boundary term beta*gamma^H*Phi_T =", beta * gam ** H * Phi[H])
# alpha check: critic V = Vpi - alpha*beta*Phi
Vpi = rng.normal(size=S); alpha = 0.3
lam = 0.9
diff = gae(rt, Vpi - alpha * beta * Phi, gam, lam) - gae(r, Vpi, gam, lam)
pred_minus = (1 - alpha) * beta * (-Phi[0] + gam * (1 - lam) * sum((gam * lam) ** l * Phi[l + 1] for l in range(H - 1))
                                   + gam * (gam * lam) ** (H - 1) * Phi[H])
print("alpha residual matches (1-alpha)*[ -beta*Phi_t + ... ]:", abs(diff - pred_minus) < 1e-10,
      "-> state offset is -(1-alpha)*beta*Phi_t (appendix D writes +(1-alpha)*beta*Phi_t)")

# ---------------------------------------------------------------- Theorem 3
hdr("THEOREM 3 / Def.1: constant-difference test")


def psi_ppo(r, A): return np.minimum(r * A, np.clip(r, 1 - EPS, 1 + EPS) * A)
def psi_spo(r, A): return r * A - np.abs(A) / (2 * EPS) * (r - 1) ** 2
def psi_bppo(r, A): return np.minimum(r * A, np.clip(np.sqrt(r), 1 - EPS / 2, 1 + EPS / 2) ** 2 * A)
def psi_chi2(r, A): return r * A - 1 / (2 * EPS) * (r - 1) ** 2
def psi_kl(r, A): return r * A - 1 / EPS * (r * np.log(r) - r + 1)


def spread(psi, pi_old, A, db, n=400):
    vals = []
    for _ in range(n):
        pi = rng.dirichlet(np.ones(len(pi_old)) * 0.7)
        r = pi / pi_old
        vals.append(np.sum(pi_old * (psi(r, A + db) - psi(r, A))))
    return np.ptp(vals)


for K, pi_old, A, db, tag in [
    (3, np.ones(3) / 3, np.array([1.0, 0.5, -1.5]), -1.5, "K=3 uniform, flip"),
    (2, np.ones(2) / 2, np.array([1.0, -1.0]), 0.3, "K=2 uniform, no flip"),
    (2, np.array([0.3, 0.7]), np.array([0.7, -0.3]), 0.1, "K=2 non-uniform, no flip"),
]:
    out = {n: spread(f, pi_old, A, db) for n, f in
           [("PPO", psi_ppo), ("SPO", psi_spo), ("BPPO", psi_bppo), ("chi2", psi_chi2), ("KL", psi_kl)]}
    print(tag, {k: round(v, 6) for k, v in out.items()})

# EQUIPO D_B penalty is not a per-sample E[D(r)]
pi_old = np.array([0.2, 0.3, 0.5])
for pi in [np.array([0.3, 0.3, 0.4]), np.array([0.1, 0.6, 0.3])]:
    DB = -np.log(np.sum(np.sqrt(pi * pi_old)))
    print("D_B =", round(DB, 6), " vs E[1-sqrt r] (H^2) =", round(np.sum(pi_old * (1 - np.sqrt(pi / pi_old))), 6))

# ---------------------------------------------------------------- Theorem 4 / Table 8
hdr("THEOREM 4 / Table 8 arithmetic")
for name, ts, trb, tw, snr_s, snr_rb in [("Regime 1", 36.663, 7.441, 166.597, 0.11, 0.49),
                                          ("Regime 2", 1.005, 0.140, 2.892, 0.26, 0.02)]:
    cross = (tw - (ts - trb)) / 2
    print(f"{name}: sample/RB trace ratio = {ts/trb:.2f}x ; implied tr Cov(X,W) = {cross:.3f} ;"
          f" SNR_s/SNR_RB reported = {snr_s/snr_rb:.2f}, implied by equal means (= trRB/trS) = {trb/ts:.3f}")

# ---------------------------------------------------------------- Prop 3
hdr("PROPOSITION 3: NN-difference scale with GAE-correlated noise")
gl = 0.99 * 0.95
N, T = 32, 64
states, eps_all, var_t = [], [], []
for n in range(N):
    s = np.cumsum(rng.normal(scale=0.01, size=T)) + rng.uniform()
    xi = rng.normal(size=T)
    e = np.array([sum(gl ** l * xi[t + l] for l in range(T - t)) for t in range(T)])
    states.append(s); eps_all.append(e)
    var_t.append([(1 - gl ** (2 * (T - t))) / (1 - gl ** 2) for t in range(T)])
s = np.concatenate(states); e = np.concatenate(eps_all); tau2 = np.mean(np.concatenate(var_t))
B = len(s)
order = np.argsort(s)
nn = np.empty(B, int)
d = np.abs(s[:, None] - s[None, :]); np.fill_diagonal(d, np.inf); nn = d.argmin(1)
tau2_nn = np.mean((e - e[nn]) ** 2) / 2
same_traj_adj = np.mean((nn // T == np.arange(B) // T) & (np.abs(nn - np.arange(B)) == 1))
print(f"true tau^2 (avg) = {tau2:.3f}; NN estimate = {tau2_nn:.3f}; ratio = {tau2_nn/tau2:.3f};"
      f" share of NN pairs that are adjacent steps of one trajectory = {same_traj_adj:.2f}")

# ---------------------------------------------------------------- Prop 4
hdr("PROPOSITION 4: BC-APRP with a regressor correlated with return noise")


def simulate(N, T, gam, eta, c, reward_from_next=True, seed=1):
    g = np.random.default_rng(seed)
    Vpi = 0.5 / (1 - gam)
    rows = []
    for _ in range(N):
        st = g.integers(0, 2, size=T + 1)
        rew = st[1:].astype(float) if reward_from_next else g.integers(0, 2, size=T).astype(float)
        Vpsi = Vpi - eta * st - c
        for t in range(T):
            k = np.arange(T - t)
            tau = gam ** (T - t)
            G = np.sum(gam ** k * rew[t:]) + tau * Vpsi[T]
            u = G - Vpsi[t]
            rows.append((u, st[t] - tau * st[T], 1 - tau, st[t], tau))
    return np.array(rows)


def fits(R, gam, rho=1e-6):
    u, x1, x0, phi_t, tau = R.T
    X = np.c_[x1, x0]
    B = len(u)
    ols = np.linalg.solve(X.T @ X / B + np.diag([rho, 0]), X.T @ u / B)
    w = 1 / np.maximum(x0, 1 - gam)
    W = w / w.sum()
    gls = np.linalg.solve(X.T @ (W[:, None] * X) + np.diag([rho, 0]), X.T @ (W * u))
    Z = np.c_[phi_t, x0]
    iv = np.linalg.solve(Z.T @ X, Z.T @ u)
    return ols[0], gls[0], iv[0]


gam, eta, c = 0.97, 2.0, 1.0
for T in [1, 4, 16]:
    R = simulate(4000, T, gam, eta, c, reward_from_next=True)
    o, g_, iv = fits(R, gam)
    R2 = simulate(4000, T, gam, eta, c, reward_from_next=False)
    o2, g2_, iv2 = fits(R2, gam)
    print(f"T={T:2d} eta*={eta}: reward depends on next state -> OLS {o:.3f} GLS {g_:.3f} IV {iv:.3f} |"
          f" reward independent -> OLS {o2:.3f} GLS {g2_:.3f} IV {iv2:.3f}")

# ---------------------------------------------------------------- Gaussian divergences / Prop 6(ii)
hdr("Eq.(15), Appendix G formulas vs numerical integration")


def pdf(x, m, s): return np.exp(-(x - m) ** 2 / (2 * s * s)) / (np.sqrt(2 * np.pi) * s)


for (m1, s1, m0, s0) in [(0.3, 1.2, 0.0, 1.0), (0.5, 0.6, 0.1, 0.9)]:
    DB_num = -np.log(quad(lambda x: np.sqrt(pdf(x, m1, s1) * pdf(x, m0, s0)), -12, 12)[0])
    DB_f = (m1 - m0) ** 2 / (4 * (s1 ** 2 + s0 ** 2)) + 0.5 * np.log((s1 ** 2 + s0 ** 2) / (2 * s1 * s0))
    chi_num = quad(lambda x: pdf(x, m1, s1) ** 2 / pdf(x, m0, s0), -12, 12)[0] - 1
    chi_f = s0 ** 2 / (s1 * np.sqrt(2 * s0 ** 2 - s1 ** 2)) * np.exp((m1 - m0) ** 2 / (2 * s0 ** 2 - s1 ** 2)) - 1
    KL_num = quad(lambda x: pdf(x, m1, s1) * np.log(pdf(x, m1, s1) / pdf(x, m0, s0)), -12, 12)[0]
    KL_f = 0.5 * ((s1 ** 2 + (m1 - m0) ** 2) / s0 ** 2 - 1 + 2 * np.log(s0 / s1))
    print(f"D_B {DB_num:.6f}/{DB_f:.6f}  chi2 {chi_num:.6f}/{chi_f:.6f}  KL {KL_num:.6f}/{KL_f:.6f}")
for s1 in [1.40, 1.42, 1.45]:
    val = quad(lambda x: pdf(x, 0, s1) ** 2 / pdf(x, 0, 1.0), -30, 30, limit=400)[0]
    print(f"chi2 integral, s1^2/s0^2={s1**2:.3f}: {val:.3e}")
pi_old = np.array([0.2, 0.3, 0.5])
for scale in [1e-1, 1e-2]:
    dlt = scale * np.array([1.0, -1.0, 0.2]); dlt -= pi_old @ dlt
    pi = pi_old * (1 + dlt)
    DB = -np.log(np.sum(np.sqrt(pi * pi_old))); chi2 = np.sum(pi_old * dlt ** 2)
    print(f"|delta|~{scale}: 4*D_B - chi2/2 = {4*DB - chi2/2:.3e}  (chi2 = {chi2:.3e})")
print("Table 8b H^2/D_B gradient ratio e^-D_B:", [round(np.exp(-x), 3) for x in [0.0152, 0.0304, 0.0911, 0.1821, 0.3643]])
c1 = (1 + 131.84) ** (1 / 24)
print("Table 8b chi2 product form (1+chi2_1)^d - 1 with chi2_1 from d=24:",
      [round(c1 ** d - 1, 2) for d in [1, 2, 6, 12, 24]])

hdr("PROPOSITION 3 (extra): fewer, slower trajectories + uncorrelated control")
for (N, T, step) in [(8, 128, 0.002), (4, 256, 0.001)]:
    S, E, Vt = [], [], []
    for n in range(N):
        s_ = np.cumsum(rng.normal(scale=step, size=T)) + rng.uniform()
        xi = rng.normal(size=T)
        e_ = np.array([sum(gl ** l * xi[t + l] for l in range(T - t)) for t in range(T)])
        S.append(s_); E.append(e_); Vt.append([(1 - gl ** (2 * (T - t))) / (1 - gl ** 2) for t in range(T)])
    s_ = np.concatenate(S); e_ = np.concatenate(E); t2 = np.mean(np.concatenate(Vt))
    d = np.abs(s_[:, None] - s_[None, :]); np.fill_diagonal(d, np.inf); nn = d.argmin(1)
    idx = np.arange(len(s_))
    same = np.mean(nn // T == idx // T)
    est = np.mean((e_ - e_[nn]) ** 2) / 2
    e_sh = rng.permutation(e_)  # break temporal correlation, keep marginal variances roughly
    est_sh = np.mean((e_sh - e_sh[nn]) ** 2) / 2
    print(f"N={N},T={T}: same-trajectory NN share {same:.2f}; NN est/true = {est/t2:.3f}; shuffled-noise control = {est_sh/np.mean(e_sh**2):.3f}")
