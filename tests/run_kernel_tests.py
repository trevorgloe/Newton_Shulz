# Compares NS alone, NS(k)+CG and Cholesky on synthetic and diamonds kernel matrices,
# and checks the NS convergence criterion for each.
# Run from tests/: python run_kernel_tests.py (use --quick for a small test run)
# Output: tests/results/

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from functions.iterative_inverse import Newton_Shulz
from functions.import_openML_data import datasets_openml, download_and_mat

SEED = 0
TRIALS = 20
M_SIZES = [100, 250]
NS_SWEEP = list(range(0, 13))
TABLE_STEPS = [0, 3, 5, 10]
CG_TOL = 1e-10
NS_TOL = 1e-8
NS_MAX_LOOPS = 100

GUESSES = ["jacobi", "scaled_jacobi"]

SYNTHETIC_KAPPAS = [10, 100, 500]

THETA_TREVOR = {"diamonds": [1, 10000000]}

DATASETS = ["ACSIncome", "diamonds"]
STANDARDIZE = True
THETA0 = 1.0
THETA1 = "median"
NUGGETS = [1e-1, 1e-2, 1e-3]

DATA_DIR = REPO_ROOT / "data"
OUT_DIR = TESTS_DIR / "results"


def synthetic_spd(n, kappa, rng):
    lam = 1 + np.arange(n) * (kappa - 1) / (n - 1)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(lam) @ Q.T
    return (A + A.T) / 2


def load_dataset(name):
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"{name}_features_target.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]

    import openml

    info = datasets_openml[name]
    print(f"Downloading {name} from OpenML...")
    ds = openml.datasets.get_dataset(info["id"])
    X, y, _, _ = ds.get_data(target=info["target"], dataset_format="dataframe")
    for col in info.get("remove_features", []):
        X = X.drop(columns=col, errors="ignore")
    X = X.select_dtypes(include="number")
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes
    keep = X.notna().all(axis=1) & y.notna()
    X = X[keep].to_numpy(dtype=float)
    y = y[keep].to_numpy(dtype=float)
    np.savez(cache, X=X, y=y)
    print(f"  {X.shape[0]} rows, {X.shape[1]} numeric features")
    return X, y


def rbf_kernel(X, theta0, theta1):
    sq = np.sum(X**2, axis=1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0)
    np.fill_diagonal(D, 0.0)
    if theta1 == "median":
        theta1 = np.median(D[np.triu_indices(len(X), 1)]) / 2
    K = theta0**2 * np.exp(-D / (2 * theta1))
    return (K + K.T) / 2, float(theta1)


def pcg(A, b, M=None, tol=1e-10, maxk=None):
    n = len(b)
    maxk = n if maxk is None else maxk
    x = np.zeros(n)
    r = b.copy()
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return x, 0, True
    z = r if M is None else M @ r
    p = z.copy()
    rz = r @ z
    for k in range(1, maxk + 1):
        q = A @ p
        pq = p @ q
        if not np.isfinite(pq) or pq <= 0 or rz <= 0:
            return x, k, False
        alpha = rz / pq
        x += alpha * p
        r -= alpha * q
        if np.linalg.norm(r) <= tol * bnorm:
            return x, k, True
        z = r if M is None else M @ r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxk, False


def initial_guess(A, kind):
    d = np.diag(A)
    if kind == "jacobi":
        return np.diag(1.0 / d)
    if kind == "scaled_jacobi":
        s = 1.0 / np.sqrt(d)
        c = np.max(np.sum(np.abs(s[:, None] * A * s[None, :]), axis=1))
        return np.diag(1.0 / (c * d))
    raise ValueError(kind)


def run_matrix(A, b, info):
    n = A.shape[0]
    I = np.eye(n)

    chol = cho_factor(A)
    x_ref = cho_solve(chol, b)
    Ainv_ref = cho_solve(chol, I)
    kappa = np.linalg.cond(A)
    rows = []
    for kind in GUESSES:
        rows += run_pipelines(A, b, I, x_ref, Ainv_ref,
                              dict(info, n=n, kappa=kappa, guess=kind))
    return rows


def run_pipelines(A, b, I, x_ref, Ainv_ref, info):
    n = A.shape[0]
    Ainv_norm = np.linalg.norm(Ainv_ref)
    G0 = initial_guess(A, info["guess"])
    resid0 = np.linalg.norm(I - G0 @ A, 2)
    base = dict(info, resid0=resid0, ns_criterion=bool(resid0 < 1))
    rows = []

    t = time.perf_counter()
    G, _, its = Newton_Shulz(A, loops=NS_MAX_LOOPS, initial_guess=G0,
                             convergence_threshold=NS_TOL, verbose=False)
    x = G @ b
    elapsed = time.perf_counter() - t
    ok = bool(np.all(np.isfinite(G)) and np.linalg.norm(I - G @ A) < NS_TOL)
    rows.append(dict(base, pipeline="NS alone", k=its, time=elapsed,
                     cg_iters=np.nan, converged=ok,
                     eps_ns=np.linalg.norm(G - Ainv_ref) / Ainv_norm,
                     sol_err=np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)))

    for k in NS_SWEEP:
        t = time.perf_counter()
        Gk, _, _ = Newton_Shulz(A, loops=k, initial_guess=G0,
                                convergence_threshold=0.0, verbose=False)
        if np.all(np.isfinite(Gk)):
            M = (Gk + Gk.T) / 2
            x, cg_its, conv = pcg(A, b, M, tol=CG_TOL, maxk=n)
            eps = np.linalg.norm(Gk - Ainv_ref) / Ainv_norm
            err = np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)
        else:
            cg_its, conv, eps, err = n, False, np.inf, np.inf
        elapsed = time.perf_counter() - t
        rows.append(dict(base, pipeline=f"NS({k})+CG", k=k, time=elapsed,
                         cg_iters=cg_its, converged=conv, eps_ns=eps,
                         sol_err=err))
    return rows


def run_synthetic(rows):
    for n in M_SIZES:
        for kappa in SYNTHETIC_KAPPAS:
            print(f"synthetic  n={n}  kappa={kappa}")
            for trial in range(TRIALS):
                rng = np.random.default_rng([SEED, n, kappa, trial])
                A = synthetic_spd(n, kappa, rng)
                b = rng.standard_normal(n)
                rows += run_matrix(A, b, dict(
                    source="synthetic", setting=f"kappa = {kappa}",
                    trial=trial, theta1=np.nan, nugget=np.nan))


def run_real_trevor(rows):
    for name, theta in THETA_TREVOR.items():
        for n in M_SIZES:
            for nug in NUGGETS:
                print(f"real (Trevor's function)  {name}  n={n}  sigma^2={nug:g}")
                for trial in range(TRIALS):
                    random.seed(SEED * 100003 + n * 101 + trial)
                    K = np.asarray(download_and_mat(name, n, theta=theta), dtype=float)
                    A = (K + K.T) / 2 + nug * np.eye(n)
                    rng = np.random.default_rng([SEED, n, trial])
                    b = rng.standard_normal(n)
                    rows += run_matrix(A, b, dict(
                        source="real", setting=f"{name}, sigma^2 = {nug:g}",
                        trial=trial, theta1=theta[1], nugget=nug))


def run_real(rows):
    for name in DATASETS:
        X_all, y_all = load_dataset(name)
        for n in M_SIZES:
            for nug in NUGGETS:
                print(f"real  {name}  n={n}  sigma^2={nug:g}")
                for trial in range(TRIALS):
                    rng = np.random.default_rng([SEED, n, trial])
                    idx = rng.choice(len(X_all), size=n, replace=False)
                    X, y = X_all[idx], y_all[idx]
                    if STANDARDIZE:
                        sd = X.std(axis=0)
                        sd[sd == 0] = 1.0
                        X = (X - X.mean(axis=0)) / sd
                    K, th1 = rbf_kernel(X, THETA0, THETA1)
                    A = K + nug * np.eye(n)
                    b = y - y.mean()
                    if np.linalg.norm(b) == 0:
                        b = np.ones(n)
                    b = b / np.linalg.norm(b)
                    rows += run_matrix(A, b, dict(
                        source="real", setting=f"{name}, sigma^2 = {nug:g}",
                        trial=trial, theta1=th1, nugget=nug))


def summarize(df):
    keys = ["source", "setting", "n", "guess", "pipeline", "k_order"]
    df = df.copy()
    df["k_order"] = np.where(df.pipeline == "NS alone", -1, df.k)

    passed = df[df.ns_criterion]
    stats = passed.groupby(keys).agg(
        mean_time=("time", "mean"), std_time=("time", "std"),
        mean_cg_iters=("cg_iters", "mean"), std_cg_iters=("cg_iters", "std"),
        mean_ns_iters=("k", "mean"), mean_eps_ns=("eps_ns", "mean"),
        median_sol_err=("sol_err", "median"), matrices=("time", "size"))

    conv = df.groupby(keys + ["ns_criterion"]).converged.mean().unstack()
    conv = conv.reindex(columns=[True, False])
    conv.columns = ["conv_rate_pass", "conv_rate_fail"]

    out = stats.join(conv, how="outer").reset_index()
    return out.sort_values(["source", "setting", "n", "guess", "k_order"])


def screening(df):
    one = df[df.pipeline == "NS alone"]
    return one.groupby(["source", "setting", "n", "guess"]).agg(
        matrices=("ns_criterion", "size"),
        frac_pass=("ns_criterion", "mean"),
        median_resid0=("resid0", "median"),
        median_kappa=("kappa", "median"),
        median_theta1=("theta1", "median")).reset_index()


def fmt(v, digits=6):
    return "--" if pd.isna(v) else f"{v:.{digits}f}"


def pct(v):
    return "--" if pd.isna(v) else f"{100 * v:.0f}\\%"


def latex_tables(summary, screen):
    lines = ["% Generated by tests/run_kernel_tests.py",
             "% Timing and iteration columns use only matrices that pass",
             "% ||I - G_0 A||_2 < 1. Converged columns are split by that test.", ""]
    wanted = ["NS alone"] + [f"NS({k})+CG" for k in TABLE_STEPS]
    for (src, setting, n, guess), grp in summary.groupby(["source", "setting", "n", "guess"], sort=False):
        scr = screen[(screen.source == src) & (screen.setting == setting)
                     & (screen.n == n) & (screen.guess == guess)].iloc[0]
        guess_tex = "Jacobi" if guess == "jacobi" else "scaled Jacobi"
        label = "Synthetic" if src == "synthetic" else "Real data"
        setting_tex = setting.replace("kappa", "$\\kappa$").replace("sigma^2", "$\\sigma^2$")
        grp = grp.set_index("pipeline")
        lines += [
            "\\begin{table}[h]", "\\centering",
            f"\\caption{{{label}: {setting_tex}, $n = {n}$, {guess_tex} initial guess. "
            f"{int(scr.matrices)} matrices, {100 * scr.frac_pass:.0f}\\% pass the NS criterion, "
            f"median $\\kappa = {scr.median_kappa:.3g}$.}}",
            "\\begin{tabular}{lrrrrr}", "\\hline",
            "Pipeline & Mean Time (s) & Std Dev (s) & CG Iters & Conv. (pass) & Conv. (fail) \\\\",
            "\\hline"]
        for p in wanted:
            if p not in grp.index:
                continue
            r = grp.loc[p]
            its = "--" if p == "NS alone" else fmt(r.mean_cg_iters, 1)
            lines.append(f"{p} & {fmt(r.mean_time)} & {fmt(r.std_time)} & {its} & "
                         f"{pct(r.conv_rate_pass)} & {pct(r.conv_rate_fail)} \\\\")
        lines += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def sweep_plots(df, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    sweep = df[(df.pipeline != "NS alone") & df.ns_criterion]
    for (src, n, guess), grp in sweep.groupby(["source", "n", "guess"]):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for setting, g in grp.groupby("setting"):
            m = g.groupby("k").agg(it=("cg_iters", "mean"), t=("time", "mean"))
            axes[0].plot(m.index, m.it, marker="o", label=setting)
            axes[1].plot(m.index, m.t * 1e3, marker="o", label=setting)
        axes[0].set(xlabel="NS warm up steps k", ylabel="mean CG iterations",
                    title="CG iterations to convergence")
        axes[1].set(xlabel="NS warm up steps k", ylabel="mean total time (ms)",
                    title="Total time, NS(k) + CG")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"{src} matrices, n = {n}, {guess} initial guess "
                     "(only matrices passing the NS criterion)")
        fig.tight_layout()
        fig.savefig(fig_dir / f"sweep_{src}_n{n}_{guess}.png", dpi=150)
        plt.close(fig)


def main():
    global TRIALS, M_SIZES, NS_SWEEP
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="3 trials, n = 100, k in {0, 3, 5, 10}")
    parser.add_argument("--only", choices=["real", "synthetic"])
    parser.add_argument("--own-loader", action="store_true",
                        help="build kernels with load_dataset/rbf_kernel instead of download_and_mat")
    args = parser.parse_args()
    if args.quick:
        TRIALS, M_SIZES, NS_SWEEP = 3, [100], [0, 3, 5, 10]

    rows = []
    if args.only != "real":
        run_synthetic(rows)
    if args.only != "synthetic":
        if args.own_loader:
            run_real(rows)
        else:
            run_real_trevor(rows)

    OUT_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    summary = summarize(df)
    screen = screening(df)
    df.to_csv(OUT_DIR / "raw_runs.csv", index=False)
    summary.drop(columns="k_order").to_csv(OUT_DIR / "summary.csv", index=False)
    screen.to_csv(OUT_DIR / "screening.csv", index=False)
    (OUT_DIR / "tables.tex").write_text(latex_tables(summary, screen))
    sweep_plots(df, OUT_DIR / "figures")

    print("\nScreening (fraction passing ||I - G0 A||_2 < 1):")
    print(screen.to_string(index=False))
    print(f"\nDone. Results are in {OUT_DIR}")


if __name__ == "__main__":
    main()
