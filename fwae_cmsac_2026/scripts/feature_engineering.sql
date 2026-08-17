CREATE OR REPLACE TEMP TABLE events_parsed AS
SELECT *,
    -- 1. Spatial Parsing
    TRY_CAST(trim(split_part(trim(location, '[]'), ',', 1)) AS DOUBLE) as location_x,
    TRY_CAST(trim(split_part(trim(location, '[]'), ',', 2)) AS DOUBLE) as location_y,
    TRY_CAST(trim(split_part(trim("carry.end_location", '[]'), ',', 1)) AS DOUBLE) as carry_end_x,
    TRY_CAST(trim(split_part(trim("carry.end_location", '[]'), ',', 2)) AS DOUBLE) as carry_end_y,
    
    -- Possession Context Features
    ROW_NUMBER() OVER (PARTITION BY match_id, possession ORDER BY timestamp) as possession_event_depth,
    date_diff('millisecond', FIRST_VALUE(CAST(timestamp AS TIME)) OVER (PARTITION BY match_id, possession ORDER BY timestamp), CAST(timestamp AS TIME)) / 1000.0 as time_since_possession_start,
    
    -- Macro Layer: Capture the true origin event of this possession string
    FIRST_VALUE(TRY_CAST(trim(split_part(trim(location, '[]'), ',', 1)) AS DOUBLE)) OVER(PARTITION BY match_id, possession ORDER BY index) AS pos_start_x,
    FIRST_VALUE(TRY_CAST(trim(split_part(trim(location, '[]'), ',', 2)) AS DOUBLE)) OVER(PARTITION BY match_id, possession ORDER BY index) AS pos_start_y,
    FIRST_VALUE(COALESCE(SQRT(POWER(120 - TRY_CAST(trim(split_part(trim(location, '[]'), ',', 1)) AS DOUBLE), 2) + POWER(40 - TRY_CAST(trim(split_part(trim(location, '[]'), ',', 2)) AS DOUBLE), 2)), 60.0)) OVER(PARTITION BY match_id, possession ORDER BY index) AS pos_start_dist_to_goal,

    -- Micro Layer: Look backward exactly 1 row in the chronological match timeline
    LAG(TRY_CAST(trim(split_part(trim(location, '[]'), ',', 1)) AS DOUBLE), 1) OVER(PARTITION BY match_id ORDER BY index) AS prev_event_x,
    LAG(TRY_CAST(trim(split_part(trim(location, '[]'), ',', 2)) AS DOUBLE), 1) OVER(PARTITION BY match_id ORDER BY index) AS prev_event_y,
    LAG("type.name", 1) OVER(PARTITION BY match_id ORDER BY index) AS prev_event_type,

    -- Carrier Flag
    CASE WHEN "type.name" IN ('Ball Receipt*', 'Ball Recovery')
         AND NOT (
             "type.name" = 'Ball Recovery'
             AND COALESCE("ball_recovery_recovery_failure", FALSE) = TRUE
         )
         THEN 1 ELSE 0 END as is_carrier,
    "type.name" as carrier_type
FROM {table_name};

CREATE OR REPLACE TEMP TABLE model_data AS
WITH receipts AS (
    SELECT * FROM events_parsed WHERE is_carrier = 1
),
terminals AS (
    SELECT * FROM events_parsed 
    WHERE "type.name" IN ('Pass', 'Shot', 'Foul Won', 'Dispossessed', 'Miscontrol', 'Clearance')
),
joined AS (
    SELECT r.*,
           t."type.name" as terminal_type,
           t.location_x as terminal_x,
           t.location_y as terminal_y,
           ROW_NUMBER() OVER (PARTITION BY r.id ORDER BY t.index) as rn
    FROM receipts r
    LEFT JOIN terminals t
      ON r.match_id = t.match_id
     AND r.possession = t.possession
     AND r."player.name" = t."player.name"
     AND t.index > r.index
)
SELECT 
    e.*,
    -- Target
    CASE WHEN terminal_type = 'Foul Won' THEN 1 ELSE 0 END as is_foul_won,
    
    -- Engineered Features
    CASE WHEN carrier_type = 'Ball Recovery' THEN 1 ELSE 0 END as is_recovery,
    COALESCE(SQRT(POWER(120 - location_x, 2) + POWER(40 - location_y, 2)), 60.0) as distance_to_goal,
    CASE 
        WHEN location_x < 40 THEN 'defensive'
        WHEN location_x < 80 THEN 'middle'
        ELSE 'attacking'
    END as zone,
    CASE WHEN location_y < 20 OR location_y > 60 THEN 1 ELSE 0 END as is_wide,
    
    COALESCE(TRY_CAST(under_pressure AS INTEGER), 0) as under_pressure_flag,
    COALESCE(TRY_CAST(counterpress AS INTEGER), 0) as is_counterpress_flag,
    COALESCE(SQRT(POWER(terminal_x - location_x, 2) + POWER(terminal_y - location_y, 2)), 0.0) as carry_distance,
    
    (TRY_CAST(minute AS INTEGER) * 60) + TRY_CAST(second AS INTEGER) as game_time_seconds,
    CASE WHEN "type.name" = 'Dribble' THEN 1 ELSE 0 END as is_dribble_attempt,
    COALESCE(CAST("duel.outcome.name" AS VARCHAR), 'None') as duel_type,
    
    m.home_team_name,
    m.away_team_name,
    m.home_score,
    m.away_score,
    CASE 
        WHEN e."team.name" = m.home_team_name THEN m.home_score - m.away_score
        ELSE m.away_score - m.home_score
    END as score_differential,

    -- Calculate Macro Trajectory Features
    (pos_start_dist_to_goal - COALESCE(SQRT(POWER(120 - location_x, 2) + POWER(40 - location_y, 2)), 60.0)) AS goal_distance_delta,
    (location_x - pos_start_x) AS possession_delta_x,
    (location_y - pos_start_y) AS possession_delta_y,
    atan2(location_y - pos_start_y, location_x - pos_start_x) AS possession_launch_angle,
    
    -- Calculate Micro Arrival/Chaos Features
    sqrt(power(location_x - prev_event_x, 2) + power(location_y - prev_event_y, 2)) AS arrival_vector_distance,
    atan2(location_y - prev_event_y, location_x - prev_event_x) AS arrival_vector_angle,
    prev_event_type AS arrival_source_context
FROM joined e
LEFT JOIN {matches_table_name} m ON e.match_id = m.match_id
WHERE e.rn = 1 OR e.rn IS NULL;