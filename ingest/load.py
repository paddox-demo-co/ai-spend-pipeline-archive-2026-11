"""Load the landing files into the warehouse's raw tables.

The warehouse is rebuilt from the landing files on every run, so a reload is just a
run "through" a given day. A file whose cost column is named "cost" instead of "cost_usd" is still loaded
(Azure has renamed it before); a file missing a cost column entirely still stops
the load.
A day that has more than one landing file is only safe when every file for that day
is byte-identical (a resend); anything else stops the load so no one has to guess
which file is right.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ["usage_date", "api_key_id", "model", "tokens", "cost_usd"]


def check_columns(files: list[Path]) -> None:
    base_required = [c for c in REQUIRED if c != "cost_usd"]
    for path in files:
        with path.open() as f:
            header = next(csv.reader(f))
        missing = [c for c in base_required if c not in header]
        if "cost_usd" not in header and "cost" not in header:
            missing.append("cost_usd")
        if missing:
            raise SystemExit(f"{path.name}: missing column(s) {', '.join(missing)}; found {', '.join(header)}")


def dedupe_same_day_files(files: list[Path]) -> list[Path]:
    """Collapse multiple files landed for the same day into one.

    Files for a day are grouped by the date prefix of their name. If every file for
    a day hashes the same (a resend of the same data), only one is kept. If they
    differ, the load stops: no one has to guess which file is right.
    """
    by_date: dict[str, list[Path]] = {}
    for f in files:
        by_date.setdefault(f.name[:10], []).append(f)

    kept = []
    for date, day_files in sorted(by_date.items()):
        if len(day_files) == 1:
            kept.append(day_files[0])
            continue
        hashes = {hashlib.sha256(f.read_bytes()).hexdigest() for f in day_files}
        names = ", ".join(f.name for f in sorted(day_files))
        if len(hashes) > 1:
            raise SystemExit(f"{date}: {len(day_files)} landing files disagree ({names}); load stopped")
        kept.append(sorted(day_files)[0])
    return kept


def _file_header(path: Path) -> list[str]:
    with path.open() as f:
        return next(csv.reader(f))


def load(db: str, landing: Path, reference: Path, through: str | None = None) -> int:
    files = sorted(landing.glob("*.csv"))
    if through:
        files = [f for f in files if f.name[:10] <= through]
    if not files:
        raise SystemExit("no landing files to load")
    check_columns(files)
    files = dedupe_same_day_files(files)

    cost_cols_present = {c for f in files for c in _file_header(f) if c in ("cost_usd", "cost")}
    if cost_cols_present == {"cost_usd", "cost"}:
        cost_expr = "coalesce(try_cast(cost_usd as decimal(12, 2)), try_cast(cost as decimal(12, 2)))"
    elif cost_cols_present == {"cost"}:
        cost_expr = "try_cast(cost as decimal(12, 2))"
    else:
        cost_expr = "try_cast(cost_usd as decimal(12, 2))"

    con = duckdb.connect(db)
    con.execute("create schema if not exists raw")
    con.execute("create schema if not exists finance")
    file_list = ", ".join(f"'{f}'" for f in files)
    con.execute(f"""
        create or replace table raw.azure_openai_usage as
        select usage_date::date as usage_date, api_key_id, model, tokens::bigint as tokens,
               {cost_expr} as cost_usd,
               regexp_extract(filename, '([^/]+)\\.csv$', 1) as _load_id
        from read_csv([{file_list}], filename = true, header = true, all_varchar = true, union_by_name = true)
    """)
    for table, file in [
        ("raw.api_keys", "api_keys.csv"),
        ("raw.m365_copilot_seats", "m365_copilot_seats.csv"),
        ("raw.github_copilot_seats", "github_copilot_seats.csv"),
        ("finance.vendor_invoices", "vendor_invoices.csv"),
    ]:
        con.execute(f"create or replace table {table} as select * from read_csv_auto('{reference / file}')")
    count = con.execute("select count(*) from raw.azure_openai_usage").fetchone()[0]
    con.close()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", help="load days up to and including this date (YYYY-MM-DD)")
    parser.add_argument("--db", default=str(ROOT / "warehouse.duckdb"))
    args = parser.parse_args()
    rows = load(args.db, ROOT / "data" / "landing" / "azure_openai_usage", ROOT / "data" / "reference", args.through)
    print(f"loaded {rows} Azure OpenAI rows" + (f" through {args.through}" if args.through else ""))


if __name__ == "__main__":
    sys.exit(main())
