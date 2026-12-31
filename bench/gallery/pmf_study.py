"""Compare longer NUTS chains and blocked conditionals on the pinned PMF model.

Run in a fresh, isolated gallery process after gallery-fetch. This executes
the upstream model setup through cell 36. It never runs the MAP or prediction
cells and never changes the notebook's data split.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pmf
import pmf_block
import pmf_mixing


def split_digest(test):
    """Identify the held-out cells and ratings in row-major order."""
    mask = np.isfinite(test)
    rows, cols = np.where(mask)
    entries = np.column_stack((rows, cols, test[mask])).astype("<f8")
    return hashlib.sha256(entries.tobytes()).hexdigest()


def setup(path):
    import matplotlib
    matplotlib.use("Agg")
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    nb = pmf.harness.read_notebook(path)
    with contextlib.chdir(path.parent):
        for cell in nb.cells[:37]:
            if cell.cell_type == "code":
                shell.run_cell(cell.source, store_history=True).raise_error()
    example = shell.user_ns["pmf"]
    train, test = shell.user_ns["train"], shell.user_ns["test"]
    if (example.dim != pmf_block.K or train.shape != (943, 1682) or test.shape != train.shape
            or np.isfinite(train).sum() != 90_000 or np.isfinite(test).sum() != 10_000
            or np.any(np.isfinite(train) & np.isfinite(test))):
        raise ValueError("unexpected MovieLens dimensions or split")
    return example, train, test


def run(args):
    from pytensor_mojo.sample import sample

    example, train, test = setup(pmf.notebook(pmf.harness.EXAMPLES))
    model, info = pmf.checked_model(example.model)
    settings = {"seed": args.seed, "chains": 4, "draws": args.draws, "tune": args.tune}
    record = {"notebook": pmf.NAME, "examples_revision": pmf.notebooks.PINNED_SHA,
              "environment": pmf.intercept.fingerprint(), "kernel": info, "sampler": args.sampler,
              "held_out_sha256": split_digest(test), **settings}
    print(f"Checked pinned model. Starting {args.sampler} with {args.draws} draws per chain.", flush=True)
    if args.sampler == "nuts":
        trace = sample(model, chains=4, cores=4, tune=args.tune, draws=args.draws, random_seed=args.seed,
                       compute_convergence_checks=False, progressbar=False, name=info["symbol"])
        u, v = (trace.posterior[name].values for name in ("U", "V"))
        record.update(divergences=int(trace.sample_stats["diverging"].sum().item()),
                      max_depth_hits=int(trace.sample_stats["reached_max_treedepth"].sum().item()))
    else:
        precisions = {"alpha_u": example.alpha_u, "alpha_v": example.alpha_v, "alpha": example.alpha}
        check = pmf_block.check_conditionals(model, train, **precisions)
        record.update(conditional_check=check, precisions=precisions, rho=args.rho, sweeps=args.sweeps)
        u, v = pmf_block.sample(train, **precisions, **settings, rho=args.rho, sweeps=args.sweeps)
    if u.shape != (4, args.draws, 943, 10) or v.shape != (4, args.draws, 1682, 10):
        raise ValueError("unexpected retained PMF shape")
    print("Sampling completed. Checking convergence.", flush=True)
    if args.all_factors:
        raw = pmf_mixing.summarize_blocks(
            x[:, :, start:start + 32] for x in (u, v) for start in range(0, x.shape[2], 32)
        )
        record["mixing"] = {"raw_coordinates": raw, **pmf_mixing.mixing(u, v, test)}
    else:
        record["mixing"] = pmf_mixing.held_out(u, v, test)
    return record


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampler", choices=("nuts", "blocked"), required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--draws", type=int, default=2000, help="retained draws per chain")
    parser.add_argument("--tune", type=int, default=500, help="warmup steps or discarded block sweeps")
    parser.add_argument("--rho", type=float, help="within-block correlation, 0 for ordinary Gibbs")
    parser.add_argument("--sweeps", type=int, help="post-warmup block sweeps per retained draw")
    parser.add_argument("--all-factors", action="store_true", help="also check raw and aligned factors and row norms")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a fresh --out file for each run")
    if args.draws < 4 or args.tune < 1 or args.seed < 0:
        parser.error("expected at least four draws, positive warmup and a nonnegative seed")
    if args.sampler == "nuts":
        if args.rho is not None or args.sweeps is not None:
            parser.error("--rho and --sweeps require --sampler blocked")
    elif args.rho is None or not -1 < args.rho < 1 or args.sweeps is None or args.sweeps < 1:
        parser.error("specify -1 < --rho < 1 and positive --sweeps for blocked sampling")
    return args


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(run(args), allow_nan=False, indent=2)
    with args.out.open("x") as f:
        print(result, file=f)


if __name__ == "__main__":
    main()
