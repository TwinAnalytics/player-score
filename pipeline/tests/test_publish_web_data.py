import pandas as pd

from publish_web_data import publish


def test_publish_rounds_and_splits(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    long = pd.DataFrame({"Player": ["A"], "Season": ["2026-2027"], "MidScore_abs": [512.3456789]})
    for name in ["player_scores_all_seasons_long.csv", "player_scores_agg_by_player.csv",
                 "squad_scores_all_seasons.csv"]:
        long.to_csv(src / name, index=False)
    pd.DataFrame({"Player": ["A", "B"], "Season": ["2025-2026", "2026-2027"], "x": [0.123456, 1.0]}) \
        .to_csv(src / "player_sofa_metrics.csv", index=False)
    (src / "_last_update.txt").write_text("2026-12-01")
    (dest).mkdir()
    (dest / "player_sofa_metrics.csv").write_text("old")

    written = publish(dest, src)

    assert pd.read_csv(dest / "player_scores_all_seasons_long.csv")["MidScore_abs"][0] == 512.35
    assert (dest / "player_sofa_metrics-2025-2026.csv").exists()
    assert pd.read_csv(dest / "player_sofa_metrics-2026-2027.csv")["Player"].tolist() == ["B"]
    assert not (dest / "player_sofa_metrics.csv").exists()
    assert "_last_update.txt" in written
