import math

import pandas as pd
import pytest

from src.scoring import compute_score_absolute, score_band_5
from src import scoring_sofa


def test_formula_matches_documented_definition():
    # score = Σ(w × min(x / benchmark, 1)) / Σw × 1000
    df = pd.DataFrame({"a": [0.5, 2.0, 0.0], "b": [1.0, 1.0, 0.25]})
    out = compute_score_absolute(df, {"a": 3, "b": 1}, {"a": 1.0, "b": 1.0}, "S")
    expected = [(3 * 0.5 + 1 * 1.0) / 4 * 1000, (3 * 1 + 1) / 4 * 1000, (0 + 0.25) / 4 * 1000]
    assert out["S"].tolist() == pytest.approx(expected)


def test_scores_are_capped_at_1000():
    df = pd.DataFrame({"a": [100.0]})
    out = compute_score_absolute(df, {"a": 1}, {"a": 1.0}, "S")
    assert out["S"].iloc[0] == pytest.approx(1000)


@pytest.mark.parametrize("score,band", [
    (1000, "Exceptional"), (900, "Exceptional"), (899.9, "World Class"), (750, "World Class"),
    (749, "Top Starter"), (400, "Top Starter"), (399, "Solid Squad Player"),
    (200, "Solid Squad Player"), (199.9, "Below Big-5 Level"), (0, "Below Big-5 Level"),
])
def test_bands(score, band):
    assert score_band_5(score) == band


def test_production_weights_are_positive_and_benchmarked():
    s = scoring_sofa
    bm = s.load_benchmarks()
    blocks = [
        (s.OFF_WEIGHTS_V2, "OFF"), (s.OFF_WEIGHTS_LIGHT, "OFF"),
        (s.MID_WEIGHTS_V2, "MID"), (s.MID_WEIGHTS_LIGHT, "MID"),
        (s.DEF_WEIGHTS_V2, "DEF"), (s.INTENSITY_WEIGHTS_V2, "INTENSITY"),
        (s.GK_WEIGHTS, "GK"), (s.GK_WEIGHTS_LIGHT, "GK"),
    ]
    for weights_by_pos, key in blocks:
        for pos, weights in weights_by_pos.items():
            assert weights, f"empty weights for {key}/{pos}"
            for feat, w in weights.items():
                assert w > 0, f"{key}/{pos}.{feat} has weight {w}"
                assert feat in bm[key], f"no {key} benchmark for {feat}"
                assert bm[key][feat] > 0 and math.isfinite(bm[key][feat])
