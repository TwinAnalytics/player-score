import re

import dotenv
import pytest

from src import db_sync
from src.db_sync import SyncError, scan_all, scan_csv, snake_case


@pytest.mark.parametrize("raw, expected", [
    ("player_scores-2026-2027", "player_scores_2026_2027"),
    ("OffScore_abs", "off_score_abs"),
    ("GKScore_abs", "gk_score_abs"),
    ("PlayerId", "player_id"),
    ("xGTotal", "xg_total"),
    ("xGD/90", "xgd_per_90"),
    ("Cmp%", "cmp_pct"),
    ("90s", "n_90s"),
    ("sofa_accurateChippedPasses", "sofa_accurate_chipped_passes"),
])
def test_snake_case(raw, expected):
    assert snake_case(raw) == expected


def test_scan_csv_types_and_rows(tmp_path):
    f = tmp_path / "player_x-2026.csv"
    f.write_text("Id,Big,Score,Flag,Code,Empty,Player\n"
                 "1,3000000000,5,True,007,,Müller\n"
                 ",1,5.5,False,1,,\"A, B\"\n", encoding="utf-8")
    t = scan_csv(f)
    assert (t.name, t.rows) == ("player_x_2026", 2)
    assert [k for _, k in t.columns] == [
        "integer", "bigint", "double precision", "boolean", "text", "text", "text"]


def test_bad_files_are_rejected(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("A,B\n1\n")
    with pytest.raises(SyncError, match="1 statt 2 Spalten"):
        scan_csv(f)
    f.write_text("PlayerId,player_id\n1,2\n")
    with pytest.raises(SyncError, match="doppelte Spalten"):
        scan_csv(f)
    f.write_text("")
    with pytest.raises(SyncError, match="leer"):
        scan_csv(f)


def test_duplicate_table_names_are_rejected(tmp_path):
    for name in ("a-1.csv", "a_1.csv"):
        (tmp_path / name).write_text("A\n1\n")
    with pytest.raises(SyncError, match="doppelt"):
        scan_all(tmp_path)


def test_missing_url_gives_clear_message(monkeypatch, capsys):
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    assert db_sync.main([]) == 1
    assert "SUPABASE_DB_URL fehlt" in capsys.readouterr().err


@pytest.mark.parametrize("url", [
    "postgresql://u:pass@geheim@host:5432/db",
    "postgresql://u:pass/geheim@host:5432/db",
    "postgresql://u:pass%geheim@host:5432/db",
])
def test_invalid_url_does_not_leak_password(url, monkeypatch, capsys):
    monkeypatch.setenv("SUPABASE_DB_URL", url)
    assert db_sync.main(["--export-tableau"]) == 1
    err = capsys.readouterr().err
    assert "kein gültiger Connection-String" in err and "geheim" not in err


def test_dry_run_needs_no_connection(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.csv").write_text("A\n1\n")
    monkeypatch.setattr(db_sync.scan_all, "__defaults__", (tmp_path,))
    monkeypatch.setattr(db_sync, "connect", lambda: pytest.fail("connected"))
    assert db_sync.main(["--dry-run"]) == 0
    assert "1 Tabellen, 1 Zeilen" in capsys.readouterr().out


def test_looker_sql_covers_the_same_tables():
    text = (db_sync.ROOT / "pipeline" / "sql" / "looker_readonly.sql").read_text(encoding="utf-8")
    array = text.split("ARRAY[")[1].split("]")[0]
    assert tuple(re.findall(r"'(\w+)'", array)) == db_sync.TABLEAU_TABLES
    assert f"CREATE ROLE {db_sync.READER_ROLE} " in text
    assert f"CREATE POLICY {db_sync.READER_POLICY} " in text


class FakeConn:
    def __init__(self, role_exists):
        self.role_exists = role_exists
        self.statements = []

    def execute(self, query, params=None):
        self.statements.append(query if isinstance(query, str) else query.as_string(None))
        return self

    def fetchone(self):
        return (1,) if self.role_exists else None


@pytest.mark.parametrize("table, role_exists, grants", [
    ("player_sofa_metrics", True, 1),
    ("player_sofa_metrics", False, 0),
    ("sync_log", True, 0),
])
def test_grant_reader(table, role_exists, grants):
    conn = FakeConn(role_exists)
    db_sync.grant_reader(conn, table)
    assert sum(s.startswith("GRANT SELECT") for s in conn.statements) == grants
    assert sum(s.startswith("CREATE POLICY") for s in conn.statements) == grants
