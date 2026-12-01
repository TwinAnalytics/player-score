import pandas as pd

from validate_outputs import validate


def _rows(season, comp, n, score=500.0):
    return pd.DataFrame({
        "Player": [f"P{i}" for i in range(n)], "Squad": "X", "Comp": comp, "Pos": "MF",
        "Age": 25.0, "Min": 900, "Season": season, "MidScore_abs": score,
    })


def _table(cur_a=100, cur_b=100, old=200):
    return pd.concat([_rows("2025-2026", "A", old), _rows("2026-2027", "A", cur_a),
                      _rows("2026-2027", "B", cur_b)], ignore_index=True)


def test_ok_when_unchanged():
    t = _table()
    assert validate(t, t).ok


def test_blocks_scores_outside_range():
    t = _table()
    t.loc[0, "MidScore_abs"] = 1200
    assert not validate(t, _table()).ok


def test_blocks_when_league_disappears():
    cur = _table(cur_b=0)
    res = validate(cur, _table())
    assert any("disappeared" in e for e in res.errors)


def test_blocks_when_frozen_season_changes():
    res = validate(_table(old=150), _table())
    assert any("frozen" in e for e in res.errors)


def test_new_season_is_allowed():
    prev = _rows("2025-2026", "A", 200)
    assert validate(_table(), prev).ok


def test_missing_columns_block():
    assert not validate(pd.DataFrame({"Player": ["x"]}), None).ok


def test_duplicates_only_warn():
    t = pd.concat([_table(), _rows("2026-2027", "A", 1)], ignore_index=True)
    res = validate(t, _table())
    assert res.ok and res.warnings
