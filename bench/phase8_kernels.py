"""Phase 8: generated logp+grad kernel time for every posteriordb model that compiles, plus HLR.

Times each kernel from Rust (mojo-nuts --bench-evals), min of 5 runs. Used to compare the
fusion planner before and after (run once on each tree) and to check for regressions.

Usage: python bench/phase8_kernels.py --out bench/phase8_kernels_after.json
Needs posteriordb data (POSTERIORDB_PATH or .cache/posteriordb, see bench/posteriordb/sweep.py).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "posteriordb")]


def kernel_us(so, sym, data, reps=5):
    binp = ROOT / "sampler" / "target" / "release" / "mojo-nuts"
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "d.f64"
        data.astype("<f8").tofile(p)
        ts = []
        for _ in range(reps):
            out = subprocess.run([str(binp), "--lib", str(so), "--model", sym, "--data", str(p),
                                  "--bench-evals", "20000"], capture_output=True, text=True, check=True).stdout
            ts.append(json.loads(out)["ns_per_eval"] / 1e3)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import models as M
    from sweep import symbol

    from pytensor_mojo import hlr_ref
    from pytensor_mojo.ndlinker import compile_model_capi
    builders = {"hlr (N=10k)": lambda: hlr_ref.build_model(hlr_ref.make_data())}
    for k, port in M.MODELS.items():
        if M.available(k):
            builders[k] = (lambda k=k, port=port: port.build(M.load_data(k)))
    res = {}
    for name, b in builders.items():
        if a.only and a.only not in name:
            continue
        try:
            sym = "k8_hlr" if name.startswith("hlr") else "k8_" + symbol(name)
            so, data, _dim, _ = compile_model_capi(b(), sym)
            res[name] = kernel_us(so, sym, data)
            print(f"{name}: {res[name]:.3f} us", flush=True)
        except Exception as e:  # noqa: BLE001  (models with unsupported ops)
            print(f"{name}: skipped ({type(e).__name__}: {str(e)[:80]})", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
