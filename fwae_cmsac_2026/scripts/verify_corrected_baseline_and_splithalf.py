"""Reruns two FWAE_CMSAC_v7.md claims that FWAE_Reproduction_Notebook.ipynb's own
code doesn't actually reproduce correctly (found 2026-08-17 while checking the paper
for redraft):

1. "Spatial baseline" (Table 2 / Section 6.1): the notebook's SPATIAL_FEATURES list
   includes under_pressure_flag, score_differential, and game_time_seconds -- none of
   which are spatial. That's why its baseline AUC (0.679) is far above the paper's
   claimed 0.5798 ("near chance"). This script uses a truly spatial-only feature set
   (coordinates, distance, is_wide, zone) against the exact same train/test split and
   exact same production Phase-2-calibrated model, to see what the paper's headline
   lift number actually is today.

2. Split-half team adjustment (Table 7 / Section 7.2): the notebook does
   `qualified.groupby('league')` where the paper's methodology (and the variable name
   "team_means") calls for grouping by team. Subtracting a league-wide constant from
   every player in that league cannot change a within-league Pearson correlation --
   mathematically explains why the notebook's per-league Delta values are all ~0.0000.
   This script groups by team instead.

Reuses the exact same parquet cache, model artifact, RANDOM_SEED, and
GroupShuffleSplit as the notebook -- same test set, only the two disputed
computations are corrected.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from scipy import stats

RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH_DATA = os.path.join(BASE_DIR, "data", "parquet")

LEAGUES = {
    'Premier League': {'competition_id': 2, 'season_id': 27, 'file_name': 'events_epl.parquet'},
    'La Liga': {'competition_id': 11, 'season_id': 27, 'file_name': 'events_la_liga.parquet'},
    'Serie A': {'competition_id': 12, 'season_id': 27, 'file_name': 'events_serie_a.parquet'},
    'Ligue 1': {'competition_id': 7, 'season_id': 27, 'file_name': 'events_ligue_1.parquet'},
    'Bundesliga': {'competition_id': 9, 'season_id': 27, 'file_name': 'events_bundesliga.parquet'},
}

BASE_COLS = [
    'location_x', 'location_y', 'distance_to_goal', 'is_wide',
    'under_pressure_flag', 'is_counterpress_flag',
    'possession_event_depth', 'time_since_possession_start',
    'is_recovery', 'score_differential', 'game_time_seconds',
    'goal_distance_delta', 'possession_delta_x', 'possession_delta_y', 'possession_launch_angle',
    'arrival_vector_distance', 'arrival_vector_angle',
    'play_pattern.name', 'zone', 'duel_type', 'arrival_source_context',
    'player.name', 'team.name', 'match_id', 'possession', 'position.name', 'is_foul_won', 'is_carrier',
]


def load_big5():
    con = duckdb.connect(':memory:')
    dfs = []
    for league_name, info in LEAGUES.items():
        parquet_path = os.path.join(PATH_DATA, info['file_name'])
        con.execute(f"CREATE OR REPLACE VIEW temp_league AS SELECT * FROM read_parquet('{parquet_path}')")
        existing = [c[0] for c in con.execute("DESCRIBE temp_league").fetchall()]
        cols = [f'"{c}"' for c in BASE_COLS if c in existing]
        q = f"SELECT {', '.join(cols)}, '{league_name}' as league FROM temp_league WHERE \"position.name\" != 'Goalkeeper' AND is_carrier = 1"
        df_l = con.execute(q).df()
        for col in df_l.select_dtypes(include=['float64']).columns:
            df_l[col] = df_l[col].astype('float32')
        for col in df_l.select_dtypes(include=['int64']).columns:
            df_l[col] = df_l[col].astype('int32')
        df_l['player.name'] = df_l['player.name'].replace('Neymar da Silva Santos Junior', 'Neymar')
        dfs.append(df_l)
        print(f"  {league_name}: {len(df_l):,} carrier events")
    return pd.concat(dfs, ignore_index=True)


def main():
    print("Loading Big 5 carrier events...")
    analytical_big5 = load_big5()

    df_model = analytical_big5[analytical_big5['position.name'] != 'Goalkeeper'].copy()
    df_model['league_name'] = df_model['league']
    df_model = pd.get_dummies(df_model, columns=['league_name'], prefix='league', dtype=np.int8)
    for col in ['play_pattern.name', 'zone', 'duel_type', 'arrival_source_context']:
        if col in df_model.columns:
            df_model = pd.get_dummies(df_model, columns=[col], prefix=col, dtype=np.int8)
    df_model.columns = df_model.columns.str.replace(' ', '_')

    ref_model = joblib.load(os.path.join(BASE_DIR, "..", "exports", "swish_xf_model_b5_tuned.joblib"))
    FEATURE_SET_PHASE2 = list(ref_model.feature_names_in_)
    for col in FEATURE_SET_PHASE2:
        if col not in df_model.columns:
            df_model[col] = np.int8(0)

    X_b5 = df_model[FEATURE_SET_PHASE2].fillna(0)
    y_b5 = df_model['is_foul_won']

    league_name_col = df_model[[c for c in df_model.columns if c.startswith('league_')]].idxmax(axis=1)
    groups_b5 = league_name_col + '_' + df_model['match_id'].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(X_b5, y_b5, groups=groups_b5))
    X_train, X_test = X_b5.iloc[train_idx], X_b5.iloc[test_idx]
    y_train, y_test = y_b5.iloc[train_idx], y_b5.iloc[test_idx]

    # --- Check 1: TRUE spatial-only baseline ---
    TRUE_SPATIAL_FEATURES = [
        c for c in FEATURE_SET_PHASE2
        if c in ['location_x', 'location_y', 'distance_to_goal', 'is_wide']
        or c.startswith('zone_')
    ]
    print(f"\nTrue spatial-only feature set ({len(TRUE_SPATIAL_FEATURES)} features): {TRUE_SPATIAL_FEATURES}")

    pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    true_baseline = lgb.LGBMClassifier(objective='binary', scale_pos_weight=pos_weight, random_state=RANDOM_SEED, verbose=-1)
    true_baseline.fit(X_train[TRUE_SPATIAL_FEATURES], y_train)
    y_pred_true_baseline = true_baseline.predict_proba(X_test[TRUE_SPATIAL_FEATURES])[:, 1]

    phase2_calibrated = ref_model
    y_pred_cal = phase2_calibrated.predict_proba(X_test)[:, 1]

    auc_baseline = roc_auc_score(y_test, y_pred_true_baseline)
    auc_phase2 = roc_auc_score(y_test, y_pred_cal)
    brier_baseline = brier_score_loss(y_test, y_pred_true_baseline)
    logloss_baseline = log_loss(y_test, y_pred_true_baseline)
    print(f"\n=== CORRECTED Table 2 ===")
    print(f"  True spatial-only baseline AUC: {auc_baseline:.4f}  (paper claims 0.5798)")
    print(f"  True spatial-only baseline Brier: {brier_baseline:.4f}")
    print(f"  True spatial-only baseline LogLoss: {logloss_baseline:.4f}")
    print(f"  Phase 2 (calibrated, production) AUC: {auc_phase2:.4f}  (paper claims 0.7816)")
    print(f"  Lift: {auc_phase2 - auc_baseline:.4f}  (paper claims +0.2018)")

    # --- Check 2: split-half with CORRECT team-level (not league-level) adjustment ---
    print("\nLoading match dates for split-half...")
    match_metadata_list = []
    for league_name, info in LEAGUES.items():
        con_l = duckdb.connect(':memory:')
        con_l.execute(f"CREATE TABLE temp_events AS SELECT * FROM read_parquet('{os.path.join(PATH_DATA, info['file_name'])}')")
        con_l.execute("CREATE TABLE temp_matches AS SELECT DISTINCT match_id, home_team_name, away_team_name FROM temp_events")
        matches = con_l.execute("SELECT * FROM temp_matches").df()
        override_path = os.path.join(BASE_DIR, "..", "raw", "historical_overrides", f"{league_name.lower().replace(' ', '_')}_15_16.json")
        if os.path.exists(override_path):
            with open(override_path) as f:
                matches_meta = pd.DataFrame(json.load(f))
        else:
            from statsbombpy import sb
            matches_meta = sb.matches(competition_id=info['competition_id'], season_id=info['season_id'])
        matches = matches.merge(matches_meta[['match_id', 'match_date']], on='match_id', how='left')
        matches = matches.sort_values(by=['match_date', 'match_id']).reset_index(drop=True)
        mid_idx = len(matches) // 2
        matches['half'] = ['H1' if idx < mid_idx else 'H2' for idx in range(len(matches))]
        match_metadata_list.append(matches[['match_id', 'half']])
    match_halves = pd.concat(match_metadata_list, ignore_index=True)

    df_model['xf'] = phase2_calibrated.predict_proba(df_model[FEATURE_SET_PHASE2].fillna(0))[:, 1]
    df_model_halves = df_model.merge(match_halves, on='match_id', how='left')

    player_match_half = df_model_halves.groupby(['player.name', 'team.name', 'league', 'match_id', 'half']).agg(
        actual=('is_foul_won', 'sum'), expected=('xf', 'sum'), match_seconds=('game_time_seconds', 'max')
    ).reset_index()
    half_stats = player_match_half.groupby(['player.name', 'team.name', 'league', 'half']).agg(
        actual=('actual', 'sum'), expected=('expected', 'sum'), total_seconds=('match_seconds', 'sum')
    ).reset_index()
    half_stats['minutes'] = half_stats['total_seconds'] / 60
    half_stats['fwae_per90'] = (half_stats['actual'] - half_stats['expected']) / half_stats['minutes'] * 90
    half_stats['raw_per90'] = half_stats['actual'] / half_stats['minutes'] * 90

    pivot = half_stats.pivot_table(index=['player.name', 'team.name', 'league'], columns='half', values=['fwae_per90', 'raw_per90', 'minutes'])
    pivot.columns = [f"{col}_{half}" for col, half in pivot.columns]
    pivot = pivot.reset_index()
    qualified = pivot[(pivot['minutes_H1'] >= 400) & (pivot['minutes_H2'] >= 400)].copy()

    # CORRECTED: group by team, not league
    for h in ['H1', 'H2']:
        team_means = qualified.groupby(['league', 'team.name'])[f'fwae_per90_{h}'].transform('mean')
        qualified[f'fwae_adj_{h}'] = qualified[f'fwae_per90_{h}'] - team_means

    print("\n=== CORRECTED Table 7 (team-level adjustment) ===")
    for league_name in ['Overall'] + list(qualified['league'].unique()):
        subset = qualified if league_name == 'Overall' else qualified[qualified['league'] == league_name]
        raw_r = stats.pearsonr(subset['raw_per90_H1'], subset['raw_per90_H2'])[0]
        fwae_r = stats.pearsonr(subset['fwae_per90_H1'], subset['fwae_per90_H2'])[0]
        adj_r = stats.pearsonr(subset['fwae_adj_H1'], subset['fwae_adj_H2'])[0]
        print(f"  {league_name:<16} N={len(subset):<6} Raw r={raw_r:.4f}  FWAE r={fwae_r:.4f}  "
              f"Team-Adj r={adj_r:.4f}  Delta={adj_r - fwae_r:+.4f}  (paper: overall delta -0.013)")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    overall_raw_r = stats.pearsonr(qualified['raw_per90_H1'], qualified['raw_per90_H2'])[0]
    overall_fwae_r = stats.pearsonr(qualified['fwae_per90_H1'], qualified['fwae_per90_H2'])[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.scatter(qualified['raw_per90_H1'], qualified['raw_per90_H2'], alpha=0.3, s=8, color='#1a2f4a')
    ax1.set_xlabel('H1 Raw Fouls/90')
    ax1.set_ylabel('H2 Raw Fouls/90')
    ax1.set_title(f"Raw Foul Rate Consistency (r = {overall_raw_r:.3f})")
    ax2.scatter(qualified['fwae_per90_H1'], qualified['fwae_per90_H2'], alpha=0.3, s=8, color='#1D9E75')
    ax2.axhline(0, color='grey', linewidth=0.5, linestyle='--')
    ax2.axvline(0, color='grey', linewidth=0.5, linestyle='--')
    ax2.set_xlabel('H1 FWAE/90')
    ax2.set_ylabel('H2 FWAE/90')
    ax2.set_title(f"FWAE/90 Skill Consistency (r = {overall_fwae_r:.3f})")
    plt.tight_layout()
    fig_path = os.path.join(BASE_DIR, "outputs", "figures", "figure5_split_half_scatter.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path, dpi=200)
    print(f"\nSaved {fig_path}")


if __name__ == "__main__":
    main()
