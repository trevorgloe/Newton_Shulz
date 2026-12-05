# Runs the reverse pipeline and trace estimation tests.
# Needs run_kernel_tests.py in the same folder (does not need to be run first).
# Run from tests/: python run_extra_tests.py
# Output: tests/results/

import random
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

import run_kernel_tests as rk
from functions.iterative_inverse import Newton_Shulz
from functions.import_openML_data import download_and_mat

FRACTIONS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
TRACE_FRACTIONS = [0.05, 0.1, 0.25, 0.5, 1.0]


def matrices():
    for n in rk.M_SIZES:
        for kappa in rk.SYNTHETIC_KAPPAS:
            for trial in range(rk.TRIALS):
                rng = np.random.default_rng([rk.SEED, n, kappa, trial])
                A = rk.synthetic_spd(n, kappa, rng)
                M = np.random.default_rng([rk.SEED, n, kappa, trial, 7]).standard_normal((n, n))
                B = M @ M.T / n
                yield dict(source="synthetic", setting=f"kappa = {kappa}", n=n, trial=trial), A, B
    for name, theta in rk.THETA_TREVOR.items():
        for n in rk.M_SIZES:
            for nug in rk.NUGGETS:
                for trial in range(rk.TRIALS):
                    random.seed(rk.SEED * 100003 + n * 101 + trial)
                    K = np.asarray(download_and_mat(name, n, theta=theta), dtype=float)
                    K = (K + K.T) / 2
                    A = K + nug * np.eye(n)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        B = np.where(K > 0, -K * np.log(K / theta[0] ** 2) / theta[1], 0.0)
                    yield dict(source="real", setting=f"{name}, sigma^2 = {nug:g}",
                               n=n, trial=trial), A, B


def jacobi_pcg_solve(A, b):
    d = np.diag(A)
    return rk.pcg(A, b, np.diag(1.0 / d), tol=rk.CG_TOL, maxk=len(b))


def reverse_pipeline(info, A):
    n = A.shape[0]
    I = np.eye(n)
    Ainv = cho_solve(cho_factor(A), I)
    order = np.argsort(-np.linalg.norm(A, axis=0))
    rows = []
    for frac in FRACTIONS:
        k = int(round(frac * n))
        t = time.perf_counter()
        G0 = np.diag(1.0 / np.diag(A))
        cg_total, cg_ok = 0, True
        for i in order[:k]:
            x, its, ok = jacobi_pcg_solve(A, I[:, i])
            G0[:, i] = x
            cg_total += its
            cg_ok &= ok
        t_cg = time.perf_counter() - t
        E0 = I - G0 @ A
        norm2 = np.linalg.norm(E0, 2)
        rho = np.max(np.abs(np.linalg.eigvals(E0)))
        t = time.perf_counter()
        G, _, its = Newton_Shulz(A, loops=rk.NS_MAX_LOOPS, initial_guess=G0,
                                 convergence_threshold=rk.NS_TOL, verbose=False)
        t_ns = time.perf_counter() - t
        ok = bool(np.all(np.isfinite(G)) and np.linalg.norm(I - G @ A) < rk.NS_TOL)
        rows.append(dict(info, frac=frac, k=k, norm2_E0=norm2, rho_E0=rho,
                         pass_norm=norm2 < 1, pass_rho=rho < 1,
                         cg_iters_total=cg_total, cg_all_converged=cg_ok,
                         ns_iters=its, ns_converged=ok,
                         time_cg=t_cg, time_ns=t_ns, time_total=t_cg + t_ns,
                         err_G0=np.linalg.norm(G0 - Ainv) / np.linalg.norm(Ainv)))
    return rows


def trace_estimation(info, A, B, rng):
    n = A.shape[0]
    exact = np.trace(cho_solve(cho_factor(A), B))
    norms = np.linalg.norm(B, axis=0)
    order = np.argsort(-norms)
    rows = []
    cache = {}

    def t_i(i):
        if i not in cache:
            x, its, _ = jacobi_pcg_solve(A, B[:, i])
            cache[i] = (x[i], its)
        return cache[i]

    for frac in TRACE_FRACTIONS:
        s = max(1, int(round(frac * n)))
        ests = {}
        S = order[:s]
        ests["largest norm, unscaled"] = sum(t_i(i)[0] for i in S)
        S = rng.choice(n, size=s, replace=False)
        ests["uniform random, n/|S|"] = n / s * sum(t_i(i)[0] for i in S)
        p = norms / norms.sum()
        S = rng.choice(n, size=s, replace=True, p=p)
        ests["norm proportional"] = np.mean([t_i(i)[0] / p[i] for i in S])
        V = rng.choice([-1.0, 1.0], size=(n, s))
        vals = []
        for j in range(s):
            x, _, _ = jacobi_pcg_solve(A, B @ V[:, j])
            vals.append(V[:, j] @ x)
        ests["Hutchinson (Rademacher)"] = np.mean(vals)
        for method, est in ests.items():
            rows.append(dict(info, frac=frac, s=s, method=method, exact=exact,
                             estimate=est, rel_err=abs(est - exact) / abs(exact)))
    return rows


def main():
    rev, tr = [], []
    for info, A, B in matrices():
        if info["trial"] == 0:
            print(info["source"], info["setting"], "n =", info["n"])
        rev += reverse_pipeline(info, A)
        rng = np.random.default_rng([rk.SEED, info["n"], info["trial"], 99, len(tr)])
        tr += trace_estimation(info, A, B, rng)
    rk.OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rev).to_csv(rk.OUT_DIR / "reverse_runs.csv", index=False)
    pd.DataFrame(tr).to_csv(rk.OUT_DIR / "trace_runs.csv", index=False)
    print("Done:", rk.OUT_DIR / "reverse_runs.csv", rk.OUT_DIR / "trace_runs.csv")


if __name__ == "__main__":
    main()
