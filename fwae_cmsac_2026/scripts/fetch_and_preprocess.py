"""Regenerates data/parquet/events_{league}.parquet from StatsBomb's public open-data
repo (no auth required) for the 2015-16 Big 5 European leagues, applying
feature_engineering.sql to produce the carrier-level analytical schema
FWAE_Reproduction_Notebook.ipynb expects.

The repo ships code + paper + trained model, not the ~300MB of parquet caches --
run this script once (~10-15 min, mostly StatsBomb API fetch time) to regenerate
them locally before running the notebook.
"""
import os
import warnings

import duckdb
import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data", "parquet")
SQL_PATH = os.path.join(BASE_DIR, "scripts", "feature_engineering.sql")

LEAGUES = {
    "epl": {"competition_id": 2, "season_id": 27, "file_name": "events_epl.parquet"},
    "la_liga": {"competition_id": 11, "season_id": 27, "file_name": "events_la_liga.parquet"},
    "serie_a": {"competition_id": 12, "season_id": 27, "file_name": "events_serie_a.parquet"},
    "ligue_1": {"competition_id": 7, "season_id": 27, "file_name": "events_ligue_1.parquet"},
    "bundesliga": {"competition_id": 9, "season_id": 27, "file_name": "events_bundesliga.parquet"},
}


# statsbombpy's sb.events() returns underscore-joined column names; feature_engineering.sql
# expects the dotted names below (same mapping used by Swish/scripts/pull_events_cross_league.py,
# the script that originally built this repo's parquet caches).
RENAME_DICT = {
    "type": "type.name",
    "play_pattern": "play_pattern.name",
    "player": "player.name",
    "team": "team.name",
    "possession_team": "possession_team.name",
    "duel_outcome": "duel.outcome.name",
    "carry_end_location": "carry.end_location",
    "position": "position.name",
}


def fetch_league_events(competition_id, season_id):
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    match_ids = matches["match_id"].tolist()
    print(f"  {len(match_ids)} matches")

    all_events = []
    for i, mid in enumerate(match_ids):
        ev = sb.events(match_id=mid)
        ev["match_id"] = mid
        all_events.append(ev)
        if (i + 1) % 50 == 0:
            print(f"    [{i + 1}/{len(match_ids)}] fetched...")

    df = pd.concat(all_events, ignore_index=True)
    df = df.rename(columns={k: v for k, v in RENAME_DICT.items() if k in df.columns})
    # location columns are native lists post-fetch; the SQL macro parses them as
    # bracketed strings ("[x, y]"), so stringify before handing off to DuckDB.
    for col in ["location", "carry.end_location"]:
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SQL_PATH) as f:
        sql_macro = f.read()

    for name, info in LEAGUES.items():
        out_path = os.path.join(OUT_DIR, info["file_name"])
        if os.path.exists(out_path):
            print(f"{name}: already exists at {out_path}, skipping")
            continue

        print(f"\n{name}: fetching raw events from StatsBomb open-data...")
        matches = sb.matches(competition_id=info["competition_id"], season_id=info["season_id"])
        matches_df = pd.DataFrame({
            "match_id": matches["match_id"],
            "home_team_name": matches["home_team"],
            "away_team_name": matches["away_team"],
            "home_score": matches["home_score"],
            "away_score": matches["away_score"],
        })
        raw = fetch_league_events(info["competition_id"], info["season_id"])

        con = duckdb.connect(":memory:")
        con.register("raw_events", raw)
        con.register("matches_meta", matches_df)
        con.execute(sql_macro.format(table_name="raw_events", matches_table_name="matches_meta"))
        model_data = con.execute("SELECT * FROM model_data").df()
        con.close()

        model_data.to_parquet(out_path, index=False)
        print(f"  wrote {out_path} ({len(model_data):,} rows)")

    print("\nDone. Run FWAE_Reproduction_Notebook.ipynb next.")


if __name__ == "__main__":
    main()
