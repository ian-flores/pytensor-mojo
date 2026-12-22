"""gpu/generated_check.py's issue #56 helpers that need no GPU: the crossover rule, resuming
from a record file, and the five benchmark models' sizes against the GPU loop threshold."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu"), str(ROOT)]
import generated_check as gcheck  # noqa: E402


def _rows(pairs):
    return [{"n": n, "gpu_us_min": g, "cpu1_us_min": c} for n, g, c in pairs]


def test_crossover_interpolates_in_log_rows():
    # CPU/GPU = 0.5 at 10k and 2 at 1M: log ratio crosses zero halfway in log(rows), at 100k
    c = gcheck.crossover(_rows([(10_000, 2.0, 1.0), (1_000_000, 1.0, 2.0)]))
    assert c == {"n": 100_000, "between": [10_000, 1_000_000]}


def test_crossover_uses_last_losing_point():
    # the GPU wins at 20k by noise, loses again at 50k: the crossover is after 50k
    c = gcheck.crossover(_rows([(10_000, 2, 1), (20_000, 1, 1.1), (50_000, 2, 1), (100_000, 1, 4)]))
    assert c["between"] == [50_000, 100_000]


def test_crossover_outside_the_measured_range():
    assert gcheck.crossover(_rows([(10_000, 1, 2), (20_000, 1, 3)])) == {"below": 10_000}
    assert gcheck.crossover(_rows([(10_000, 2, 1), (20_000, 2, 1)])) == {"above": 20_000}
    assert gcheck.crossover([]) is None


def test_records_resume(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"key": "sweep|hlr|10000|float32"}) + "\n")
    r = gcheck.Records(p)
    assert r.has("sweep|hlr|10000|float32") and not r.has("sweep|hlr|20000|float32")


def test_five_models_sizes():
    from pytensor_mojo.gpucodegen import MIN_ROWS
    assert set(gcheck.FIVE) == {"hlr", "poisson_glm", "robust_studentt", "beta_binomial", "eight_schools"}
    for k in gcheck.LARGE_DATA:
        assert gcheck.FIVE[k][2] >= MIN_ROWS, k        # --match size qualifies for the GPU loop
    assert gcheck.FIVE["eight_schools"][2] < MIN_ROWS
