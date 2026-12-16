"""Load Data/Processed into the PlayerScore Postgres database (Supabase).

Every CSV becomes one table (file name and columns in snake_case). A table is
replaced in a single transaction together with its `sync_log` row, so readers
see either last week's data or the new data, never a half-loaded table.

Usage:
  python pipeline/src/db_sync.py                    # load all CSVs
  python pipeline/src/db_sync.py --dry-run          # schema and row counts, no connection
  python pipeline/src/db_sync.py --export-tableau   # selected tables -> CSV for Tableau

Environment (or .env in the repo root):
  SUPABASE_DB_URL     Postgres connection string (Supabase: Session pooler, port 5432)
  TABLEAU_EXPORT_DIR  optional target folder for --export-tableau
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "Data" / "Processed"
LOG_TABLE = "sync_log"
CLOUD_STORAGE = Path.home() / "Library" / "CloudStorage"
DRIVE_EXPORTS = "GoogleDrive-*/Meine Ablage/PlayerScore/02_Exports_Tableau"
TABLEAU_TABLES = (
    "player_scores_all_seasons_long",
    "player_scores_agg_by_player",
    "player_sofa_metrics",
    "player_market_values",
    "squad_scores_all_seasons",
    "big5_table_all_seasons",
)

# read-only login for Looker Studio, created once with pipeline/sql/looker_readonly.sql
READER_ROLE = "looker_readonly"
READER_POLICY = f"{READER_ROLE}_select"

INT_RE = re.compile(r"-?(0|[1-9]\d{0,17})")
FLOAT_RE = re.compile(r"-?\d+(\.\d*)?([eE][+-]?\d+)?|-?\.\d+([eE][+-]?\d+)?")
LEADING_ZERO_RE = re.compile(r"-?0\d")
INT4_MAX = 2**31 - 1
TYPE_BYTES = {"boolean": 1, "integer": 4, "bigint": 8, "double precision": 8}


class SyncError(Exception):
    """Expected failure with a message meant for the user."""


def snake_case(name: str) -> str:
    """'OffScore_abs' -> 'off_score_abs', 'Pts/MP' -> 'pts_per_mp', '90s' -> 'n_90s'."""
    s = name.strip().replace("%", " pct").replace("/", " per ").replace("SoT", "Sot")
    s = re.sub(r"\bx(GOT|AG|GA|GD|G|A)", lambda m: "X" + m.group(1).lower(), s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_").lower()
    if not s:
        raise SyncError(f"Name ohne verwertbare Zeichen: {name!r}")
    return f"n_{s}" if s[0].isdigit() else s


@dataclass
class Table:
    name: str
    path: Path
    columns: list[tuple[str, str]]  # (column, Postgres type)
    rows: int
    est_bytes: int


def _narrow(kind: str, value: str) -> str:
    """Widen the column type `kind` just enough to hold `value`."""
    if kind == "text":
        return kind
    if value in ("True", "False"):
        return "boolean" if kind in ("", "boolean") else "text"
    if kind == "boolean":
        return "text"
    if INT_RE.fullmatch(value):
        fits = abs(int(value)) <= INT4_MAX
        if kind in ("", "integer"):
            return "integer" if fits else "bigint"
        return kind
    if FLOAT_RE.fullmatch(value) and not LEADING_ZERO_RE.match(value):
        return "double precision"
    return "text"


def scan_csv(path: Path) -> Table:
    """Read a CSV once: column types, row count, estimated table size."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise SyncError(f"{path.name} ist leer")
        names = [snake_case(h) for h in header]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise SyncError(f"{path.name}: doppelte Spalten nach Umbenennung: {dup}")
        kinds = [""] * len(names)
        filled = [0] * len(names)
        chars = [0] * len(names)
        rows = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(names):
                raise SyncError(f"{path.name}, Zeile {reader.line_num}: "
                                f"{len(row)} statt {len(names)} Spalten")
            rows += 1
            for i, value in enumerate(row):
                if value == "":
                    continue
                kinds[i] = _narrow(kinds[i], value)
                filled[i] += 1
                chars[i] += len(value.encode("utf-8")) + 1
    types = [k or "text" for k in kinds]
    data = sum(c if t == "text" else n * TYPE_BYTES[t] for t, n, c in zip(types, filled, chars))
    # 23-byte header plus null bitmap, aligned to 8, 4-byte line pointer, ~4 bytes padding
    overhead = -(-(23 + (len(names) + 7) // 8) // 8) * 8 + 8
    return Table(snake_case(path.stem), path, list(zip(names, types)), rows, data + rows * overhead)


def scan_all(folder: Path = PROCESSED) -> list[Table]:
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise SyncError(f"Keine CSV-Dateien in {folder}")
    tables = [scan_csv(p) for p in paths]
    seen = {LOG_TABLE: "das Protokoll"}
    for t in tables:
        if t.name in seen:
            raise SyncError(f"Tabellenname {t.name} doppelt: {t.path.name} und {seen[t.name]}")
        seen[t.name] = t.path.name
    return tables


def dry_run(tables: list[Table]) -> None:
    for t in tables:
        print(f"\n{t.name}  ({t.path.name}, {t.rows} Zeilen, ~{t.est_bytes / 1e6:.1f} MB)")
        print("  " + ", ".join(f"{c} {k}" for c, k in t.columns))
    print(f"\n{len(tables)} Tabellen, {sum(t.rows for t in tables)} Zeilen, "
          f"geschätzt {sum(t.est_bytes for t in tables) / 1e6:.0f} MB in Postgres (ohne Indizes)")


def database_url() -> str:
    url = os.environ.get("SUPABASE_DB_URL", "").strip()
    if not url:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        url = os.environ.get("SUPABASE_DB_URL", "").strip()
    if not url:
        raise SyncError(
            "SUPABASE_DB_URL fehlt. Trage den Connection-String aus Supabase "
            "(Connect -> Session pooler, Port 5432) in die .env im Projektordner ein."
        )
    return url


def connect():
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    url = database_url()
    try:
        params = conninfo_to_dict(url)
        # an unescaped @ or / in the password would end up in host, port or dbname,
        # which connection errors print
        if ("://" in url and url.count("@") != 1) or not params.get("user") \
                or not str(params.get("port", "5432")).isdigit():
            raise psycopg.ProgrammingError
    except psycopg.ProgrammingError:
        # the original message can quote parts of the URL, including the password
        raise SyncError("SUPABASE_DB_URL ist kein gültiger Connection-String. Sonderzeichen "
                        "im Passwort müssen URL-kodiert sein (z. B. @ als %40).") from None
    params.setdefault("sslmode", "require")
    params.setdefault("connect_timeout", "20")
    try:
        return psycopg.connect(**params, autocommit=True)
    except psycopg.OperationalError as exc:
        raise SyncError(f"Verbindung zur Datenbank fehlgeschlagen: {exc}") from None


def ensure_log_table(conn) -> None:
    with conn.transaction():
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS public.{LOG_TABLE} ("
            "id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
            "synced_at timestamptz NOT NULL DEFAULT now(), "
            "table_name text NOT NULL, row_count bigint NOT NULL)"
        )
        conn.execute(f"ALTER TABLE public.{LOG_TABLE} ENABLE ROW LEVEL SECURITY")


def grant_reader(conn, name: str) -> None:
    """Let the read-only role see a dashboard table; a re-created table has lost its grants."""
    from psycopg import sql

    if name not in TABLEAU_TABLES:
        return
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READER_ROLE,)).fetchone():
        return
    ids = {"t": sql.Identifier("public", name), "r": sql.Identifier(READER_ROLE),
           "p": sql.Identifier(READER_POLICY)}
    for stmt in (
        "GRANT SELECT ON {t} TO {r}",
        "DROP POLICY IF EXISTS {p} ON {t}",
        "CREATE POLICY {p} ON {t} FOR SELECT TO {r} USING (true)",
    ):
        conn.execute(sql.SQL(stmt).format(**ids))


def replace_table(conn, table: Table) -> None:
    """Replace one table and log it, all in one transaction."""
    from psycopg import sql

    target = sql.Identifier("public", table.name)
    with conn.transaction():
        conn.execute("SET LOCAL statement_timeout = 0")
        current = conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
            (table.name,),
        ).fetchall()
        if current == table.columns:
            # same schema: keep the table, so views, policies and grants survive
            conn.execute(sql.SQL("TRUNCATE {}").format(target))
        else:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(target))
            cols = sql.SQL(", ").join(
                sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(k)) for c, k in table.columns
            )
            conn.execute(sql.SQL("CREATE TABLE {} ({})").format(target, cols))
        # no policies for the public API keys; only the read-only role may get one
        conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(target))
        grant_reader(conn, table.name)
        names = sql.SQL(", ").join(sql.Identifier(c) for c, _ in table.columns)
        copy_sql = sql.SQL(
            "COPY {} ({}) FROM STDIN WITH (FORMAT csv, HEADER true, ENCODING 'UTF8', FORCE_NULL ({}))"
        ).format(target, names, names)
        with conn.cursor() as cur:
            with cur.copy(copy_sql) as copy, table.path.open("rb") as fh:
                while chunk := fh.read(1 << 16):
                    copy.write(chunk)
            if cur.rowcount != table.rows:
                raise SyncError(f"{table.name}: {cur.rowcount} statt {table.rows} Zeilen geladen")
        conn.execute(
            f"INSERT INTO public.{LOG_TABLE} (table_name, row_count) VALUES (%s, %s)",
            (table.name, table.rows),
        )


def sync(tables: list[Table]) -> None:
    with connect() as conn:
        ensure_log_table(conn)
        for t in tables:
            replace_table(conn, t)
            print(f"{t.name}: {t.rows} Zeilen")
        size = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
    print(f"{len(tables)} Tabellen geladen, Datenbank jetzt {size / 1e6:.0f} MB")


def default_export_dir() -> Path:
    """Tableau folder in Google Drive; the account name is not hard-coded."""
    found = sorted(CLOUD_STORAGE.glob(DRIVE_EXPORTS))
    if len(found) != 1:
        raise SyncError(f"{len(found)} passende Drive-Ordner gefunden ({DRIVE_EXPORTS}). "
                        "Läuft Google Drive? Sonst TABLEAU_EXPORT_DIR setzen.")
    return found[0] / "aus_datenbank"


def export_tableau(names: list[str]) -> None:
    from psycopg import sql

    override = os.environ.get("TABLEAU_EXPORT_DIR", "").strip()
    with connect() as conn:  # also loads .env, which may set TABLEAU_EXPORT_DIR
        override = override or os.environ.get("TABLEAU_EXPORT_DIR", "").strip()
        out = Path(override).expanduser() if override else default_export_dir()
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            tmp = out / f".{name}.csv.tmp"
            copy_sql = sql.SQL("COPY {} TO STDOUT WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')")
            try:
                with conn.cursor() as cur, tmp.open("wb") as fh:
                    with cur.copy(copy_sql.format(sql.Identifier("public", name))) as copy:
                        for chunk in copy:
                            fh.write(chunk)
                    rows = cur.rowcount
                tmp.replace(out / f"{name}.csv")
            finally:
                tmp.unlink(missing_ok=True)
            print(f"{name}.csv: {rows} Zeilen")
    print(f"Exportiert nach {out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Data/Processed -> Supabase Postgres")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="nur Schema und Zeilen, keine Verbindung")
    mode.add_argument("--export-tableau", action="store_true", help="Tabellen als CSV exportieren")
    parser.add_argument("--tables", nargs="+", metavar="TABELLE", help="nur diese Tabellen")
    args = parser.parse_args(argv)
    try:
        if args.export_tableau:
            export_tableau(args.tables or list(TABLEAU_TABLES))
            return 0
        if not args.dry_run:
            database_url()  # fail before the scan
        tables = scan_all()
        if args.tables:
            unknown = set(args.tables) - {t.name for t in tables}
            if unknown:
                raise SyncError(f"Unbekannte Tabellen: {', '.join(sorted(unknown))}")
            tables = [t for t in tables if t.name in args.tables]
        dry_run(tables) if args.dry_run else sync(tables)
    except SyncError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
