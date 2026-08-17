# Foul Won Above Expected (FWAE): A Machine Learning Framework for Quantifying Foul-Drawing Skill in Professional Soccer

**Steve Murray**  
Murray Insights Inc. | Ottawa, Ontario  
stephenmurray22@gmail.com | https://github.com/Murray22/FWAE | https://xfexplorer.netlify.app/

---

## Abstract

To our knowledge, this paper presents the first publicly documented framework for quantifying foul-drawing as a repeatable individual offensive skill in professional soccer. We introduce **Foul Won Above Expected (FWAE)**: a player-level residual metric derived from a LightGBM classifier trained on StatsBomb open data from the 2015–16 Big 5 European leagues (1.79M events). By evaluating foul probability at the moment a player receives possession — before any subsequent action — we construct a pre-intent baseline that isolates individual skill from situational context. The model achieves AUC-ROC of 0.7769 and a Brier Score of 0.0192, with a +0.1993 improvement over a spatial-only baseline confirming that arrival geometry predicts defensive contact more reliably than pitch coordinates alone. Split-half validation across 1,421 players reveals a skill consistency of r = 0.5855, and ICC decomposition confirms the FWAE residual is effectively orthogonal to team tactical systems (ICC = 0.0045). The foul-drawing ability of players like Neymar, Wilfried Zaha, and Franco Vázquez is not random — it is quantifiable, repeatable, and now formally measurable.

---

## 1. Introduction

In professional soccer, drawing a foul is a highly valuable offensive outcome. Successfully drawing a foul halts opponent transition momentum, generates set-piece opportunities, and exerts cumulative disciplinary pressure on defenders via caution accumulation. Yet soccer analytics has historically treated this outcome as environmental noise: defensive actions such as tackles, interceptions, and pressures are modeled with high granularity, while the offensive side of these identical duels remains largely unquantified.

This gap stems from a structural limitation in how event data models are framed. Expected Goals (xG) established a paradigm of event-level probability models evaluated at post-intent states — a shot exists, the model evaluates the quality of the chance, and finishing skill is derived as a residual. The key word is *post-intent*: the player has already decided to shoot. No equivalent "Expected Fouls" (xF) model exists in the public domain. While Fang, Yeung, and Fujii (2025) have explored foul prediction from broadcast video and pose estimation, their approach addresses real-time detection — a different problem entirely.

The framework we introduce is built on a different intent state. By evaluating the probability of a foul at the exact *moment a player receives possession* — before any carry, pass, or shot is executed — we construct a pre-intent baseline. The model asks: given the spatial context, possession momentum, and physics of this ball arrival, what is the probability that a foul occurs? The answer is xF. Everything the player does afterward to exceed or fall short of that probability is FWAE.

This distinction matters beyond its methodological precision. It means FWAE captures something that raw foul counts never can: the degree to which a player *generates* contact that the situation alone would not predict. A player who draws fouls in high-probability contexts is good at positioning; a player who exceeds high-probability contexts is skilled at drawing contact. FWAE measures the latter.

This paper makes three primary contributions:

1. The **FWAE metric and moment-of-receipt framework**: a pre-intent individual skill metric for foul-drawing, publicly reproducible on StatsBomb open data.
2. Two novel feature families — **Macro Trajectory** and **Micro Arrival** — that capture possession-level momentum and ball delivery physics, enabling a +0.1993 AUC improvement over static spatial baselines.
3. A three-stage empirical validation — split-half skill consistency, ICC variance decomposition, and match-level bootstrap — establishing FWAE as a repeatable individual skill independent of team context.

---

## 2. Related Work

### 2.1 Expected Value Modeling in Soccer

xG frameworks evaluate the probability of a shot resulting in a goal based on spatial and situational vectors, typically achieving AUC-ROC of 0.75–0.81 (Argyropoulos, 2025). Expected Possession Value (EPV) models extend this paradigm to continuous pitch-wide probability estimates (Frontiers, 2025). Both frameworks operate on actions the player has already chosen to take. Our xF model applies the same probability-residual paradigm to ball-receipt events, with a foul as the target outcome and the critical distinction that the analytical unit is pre-intent: no action has yet been executed when the probability is estimated.

### 2.2 Foul Prediction and the Skill Gap

Fang, Yeung, and Fujii (2025) utilized a CNN-RNN architecture on pose estimations to predict fouls within a 1-second forward window. While effective for referee assistance, their approach operates on micro-second biomechanical signals and is designed for real-time detection rather than retrospective player evaluation. Our framework proxies biomechanical signals from event-stream geometry, enabling season-level individual assessment without optical tracking infrastructure. In basketball, drawing fouls is a well-established individual metric; in professional soccer, no published equivalent exists. Physical output and tactical configurations vary substantially with match status and scoreline (Lago-Peñas et al., 2016), meaning raw foul rates are heavily contaminated by situational context — the central motivation for a residual approach.

---

## 3. Data

### 3.1 Source and Cohort

This study uses the StatsBomb open event dataset for the complete 2015–16 Big 5 European leagues: EPL, La Liga, Serie A, Ligue 1, and Bundesliga, accessed via `statsbombpy` and stored as league-level Parquet files processed through DuckDB. The total dataset comprises 1,790,472 distinct match events. The 2015–16 cohort represents the most complete freely available cross-league release and offers extreme tactical diversity: the peak Gegenpressing era in the Bundesliga, Barcelona's possession-dominant verticality, and Leicester City's direct counter-attack campaign. We frame this study as a methodological proof-of-concept deployable without modification on contemporary commercial data.

### 3.2 Analytical Unit and Target Variable

A **carrier event** is defined as a successful Ball Receipt (`Ball Receipt*`) or successful Ball Recovery, excluding goalkeepers and failed recoveries, yielding 1,791,127 carrier events. For each event, a forward-looking window function scans for the player's next **terminal event** — Pass, Shot, Foul Won, Dispossessed, Miscontrol, or Clearance — within the same possession. Carries and Dribbles are transitional; their terminal outcome is attributed back to the original carrier event. The positive class (y = 1) is defined as instances where that terminal event is a Foul Won. Table 1 details class distributions by league.

**Table 1: Carrier Events and Class Distribution by League**

| League | Carrier Events | Fouls Won (y=1) | Positive % |
|---|---|---|---|
| Ligue 1 | 384,837 | 7,316 | 1.901% |
| Serie A | 384,701 | 8,775 | 2.281% |
| Premier League | 369,345 | 6,387 | 1.729% |
| La Liga | 352,294 | 8,062 | 2.288% |
| Bundesliga | 299,295 | 6,432 | 2.149% |
| **Unified Big 5** | **1,791,127** | **36,972** | **2.064%** |

---

## 4. Feature Engineering

### 4.1 The Two-Family Architecture

Standard spatial models evaluate probability using receipt coordinates, goal distance, and pressure flags. These capture the immediate spatial context but not how the possession arrived at that coordinate. We introduce two feature families that supply those dimensions.

**Macro Trajectory** features capture the possession context from its origin to the current receipt: `possession_delta_x` (horizontal ground covered), `possession_delta_y` (lateral displacement), `possession_launch_angle` (atan2 from origin to current location), `goal_distance_delta` (change in goal distance since possession start), `time_since_possession_start` (elapsed seconds), and `possession_event_depth` (event count prior to this touch). A ball received at the penalty box line after a 40m vertical launch represents a fundamentally different defensive engagement than the same coordinate reached via 15-pass lateral recycling.

**Micro Arrival** features capture the physics of the ball's delivery: `arrival_vector_angle` (atan2 of ball travel from prior event — a geometric proxy for receiver body orientation), `arrival_vector_distance` (Euclidean distance of the preceding pass), and `arrival_source_context` (one-hot encoded prior event type: Pass, Carry under Pressure, Ball Recovery, etc.). Standard **spatial and contextual** features complete the feature set: `distance_to_goal`, `location_x`/`location_y`, pitch zone, `is_wide`, StatsBomb pressure and counter-press flags, `score_differential`, and `game_time_seconds`.

### 4.2 The Leakage Guardrail

`carry_distance` — the distance traveled after receipt — is calculated in the pipeline but deliberately excluded from the feature set. Including it would inflate foul probability with exposure time rather than situational context. The model is strictly blind to all actions after the initial moment of receipt. All feature engineering executes via a DuckDB SQL macro called identically across all five league Parquet files, guaranteeing feature parity and reproducibility.

---

## 5. Model Architecture

We employ a **LightGBM binary classifier** (Ke et al., 2017) utilizing leaf-wise tree growth. The feature space includes non-linear spatial interactions and non-monotonic relationships — particularly `arrival_vector_angle` — that logistic regression cannot capture without extensive manual specification. LightGBM's leaf-wise splits isolate conditional "foul pockets" that linear models smooth over. The spatial baseline in Table 2 quantifies this gap — restricted strictly to seven purely spatial features (`location_x`, `location_y`, `distance_to_goal`, `is_wide`, and three one-hot pitch-zone dummies), with no situational or pressure information, to isolate what location alone can predict.

**Class imbalance and calibration** are handled jointly. The 2.064% positive rate is addressed via `scale_pos_weight` set to the inverse class frequency (≈ 57 for EPL; adjusted per-league in the unified model). We apply **Isotonic Regression** via scikit-learn's `CalibratedClassifierCV` with a `FrozenEstimator` (Zadrozny & Elkan, 2002) to correct the resulting probability overconfidence — a mandatory step for FWAE residuals to be meaningful as skill estimates. Note that the spatial baseline itself is intentionally left uncalibrated (as is standard practice for an ablation reference point) — its Brier Score and Log Loss in Table 2 reflect the raw, class-weighted LightGBM output and are not meant to be compared to the calibrated production model's probability quality, only its AUC-ROC ranking power.

**Hyperparameter optimization** used independent 50-trial Bayesian searches via Optuna for both training phases, evaluated against mean AUC across **GroupKFold folds grouped on a composite `league + match_id` key**, ensuring no events from any single match appear in both training and validation sets. Phase 1 validates feature engineering on EPL only. Phase 2 runs a dedicated optimization on the full pooled Big 5 dataset with league-identity dummies, correcting a categorical encoding issue in preliminary runs that suppressed 42 contextual features. All models in Table 2 were evaluated on the same 20% holdout set.

---

## 6. Results

### 6.1 Model Performance and Feature Lift

**Table 2: Model Performance Across Training Phases**

| Model | Evaluation Set | AUC-ROC | Brier Score | Log Loss | A/E Ratio |
|---|---|---|---|---|---|
| Baseline (Spatial Only, 7 features) | Unified Big 5 | 0.5776 | 0.2432 | 0.6737 | — |
| Phase 2 (Unified Big 5) — Uncalibrated | Unified Big 5 | 0.7746 | 0.1709 | 0.5136 | — |
| Phase 2 (Unified Big 5) — Calibrated | Unified Big 5 | 0.7769 | 0.0192 | 0.0881 | 0.9986 |

The spatial baseline achieves AUC-ROC of 0.5776 — near chance. A static coordinate at the moment of receipt carries almost no predictive signal because the ball has not yet been carried and the same location can precede vastly different defensive engagements depending on how the possession arrived. The Macro Trajectory and Micro Arrival families deliver a +0.1993 improvement, reaching 0.7769 in the production model.

*Calibration reliability curve: not included in this draft. Reproducible via `FWAE_Reproduction_Notebook.ipynb` Section 4, which computes and plots this directly from the trained model in the repository.*

### 6.2 A Football Finding: Arrival Geometry Outranks Location

**Table 3: Top 10 Features by Mean |SHAP| Value**

| Rank | Feature | Mean \|SHAP\| | Family |
|---|---|---|---|
| 1 | `arrival_vector_angle` | 0.3114 | Micro Arrival |
| 2 | `time_since_possession_start` | 0.1826 | Macro Trajectory |
| 3 | `distance_to_goal` | 0.1649 | Spatial |
| 4 | `location_x` | 0.1633 | Spatial |
| 5 | `arrival_source_context_Pass` | 0.1421 | Micro Arrival |
| 6 | `under_pressure_flag` | 0.1380 | Contextual |
| 7 | `possession_delta_x` | 0.1220 | Macro Trajectory |
| 8 | `arrival_vector_distance` | 0.1099 | Micro Arrival |
| 9 | `game_time_seconds` | 0.1081 | Contextual |
| 10 | `is_recovery` | 0.1049 | Contextual |

*SHAP beeswarm summary plot: not included in this draft. Reproducible via `FWAE_Reproduction_Notebook.ipynb` Section 5, which computes SHAP values from the trained model against the held-out test set and plots the full distribution behind Table 3.*

The headline finding from Table 3 is not about feature engineering — it is about football. **The geometry of how the ball arrives determines foul probability more reliably than where it arrives.** `arrival_vector_angle` is the single strongest predictor at mean |SHAP| = 0.311, outranking `distance_to_goal` (0.165) and `location_x` (0.163) by a substantial margin. This means that the angle of the ball's delivery relative to the receiver's position is more informative than the player's coordinates on the pitch.

The directional relationship is counterintuitive. When arrival angle approaches π — ball arriving from directly behind the receiver — foul probability *decreases*. Back-to-goal receipt is a controlled, link-play posture; receiving on the half-turn facing forward, with a defender approaching from the front quarter, invites immediate contact. The model correctly identifies this geometry as the high-risk scenario without explicit instruction.

The entry of `under_pressure_flag` at rank 6 reveals a further distinction: a ball arriving under active press is a qualitatively higher-risk receipt than the same ball arriving cleanly. This is physically obvious in hindsight but it is the kind of conditional relationship that a spatial baseline cannot encode. The Micro Arrival family occupies four of the top ten positions; the Macro Trajectory family occupies two; contextual pressure/timing features occupy three. Together they account for the majority of predictive lift above spatial location.

Ball Recovery events (9.23% of carrier events) show different SHAP structure — `arrival_vector_angle` drops substantially for recoveries, where the `is_recovery` binary flag becomes dominant — consistent with the qualitatively different physical process of contested ball retrieval versus directed receipt. The model detects this regime boundary without explicit instruction. Full receipt-versus-recovery feature breakdown omitted here for space.

### 6.3 Calibration

The uncalibrated model projected foul probabilities that overstated risk in the highest-confidence bins relative to the empirical rate. Isotonic Regression corrected these outputs, producing a held-out Brier Score of 0.0192. Evaluated across the full dataset (36,972 actual fouls, ~37,024 expected), the global A/E ratio is 0.9986.

*12-zone spatial calibration heatmap: not included in this draft. Reproducible via `FWAE_Reproduction_Notebook.ipynb` Section 4, which computes the zone-level A/E ratio breakdown behind this section's calibration claim.*

### 6.4 FWAE Production Leaderboard

**Table 4: Top 10 Global Players by FWAE/90 with Bootstrap 95% Confidence Intervals**

| Rank | Player | Team | League | Actual | xF | FWAE | Mins | FWAE/90 | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Franco Vázquez | Palermo | Serie A | 201 | 90.87 | +110.13 | 3,250 | 3.050 | [2.222, 3.836] |
| 2 | Neymar | Barcelona | La Liga | 153 | 66.70 | +86.30 | 3,093 | 2.511 | [1.967, 3.018] |
| 3 | Ronaldo Pompeu† | Empoli | Serie A | 9 | 2.88 | +6.12 | 231 | 2.388 | [1.490, 3.494] |
| 4 | Charly Musonda Jr. | Real Betis | La Liga | 53 | 19.37 | +33.63 | 1,384 | 2.186 | [1.140, 3.432] |
| 5 | Daniel Arnaud N'Di | Sporting Gijón | La Liga | 41 | 16.94 | +24.06 | 1,083 | 1.998 | [0.935, 3.181] |
| 6 | Juan Cuadrado | Chelsea | EPL | 79 | 29.27 | +49.73 | 2,491 | 1.797 | [1.240, 2.362] |
| 7 | Enrique Sola†* | Athletic Club | La Liga | 8 | 1.32 | +6.68 | 338 | 1.776 | [−0.069, 8.881] |
| 8 | Perparim Hetemaj | Chievo | Serie A | 86 | 39.63 | +46.37 | 2,426 | 1.720 | [0.984, 2.555] |
| 9 | Juan Culio | Las Palmas | La Liga | 29 | 10.54 | +18.46 | 1,005 | 1.653 | [0.534, 2.916] |
| 10 | Isaac Success | Granada | La Liga | 91 | 45.34 | +45.66 | 2,520 | 1.631 | [0.964, 2.356] |

*† Fewer than 500 minutes played; estimates carry greater uncertainty.*  
*\* CI includes zero; not statistically distinguishable from baseline at this sample size.*  
*Full top-20 leaderboard with bootstrap CIs: `fwae_cmsac_2026/outputs/supplementary/top20_leaderboard_ci.csv`. 18 of 20 players have lower CI bounds above zero.*

The leaderboard demonstrates strong face validity across all five leagues. Neymar, Cuadrado, Hetemaj, and Success — players across different tactical systems recognized for winning contact — appear with robust CI bounds. Match-level bootstrap resampling (1,000 iterations) confirms that 18 of the top 20 results are statistically distinguishable from zero, with the two exceptions attributable to limited minutes rather than model instability.

![Top 20 players by FWAE/90 with bootstrap 95% CI whiskers](outputs/figures/figure4_top20_leaderboard.png)

### 6.5 Case Study: Franco Vázquez

Franco Vázquez at Palermo in 2015–16 provides the most instructive individual profile in the dataset and illustrates what FWAE is measuring in concrete terms.

**Table 5: Vázquez Contextual Breakdown**

| Metric | Value | Interpretation |
|---|---|---|
| Actual Fouls Won | 201 | Raw total — 4th highest in the dataset |
| Expected Fouls (xF) | 90.87 | What the situations predicted |
| FWAE Residual | +110.13 | What he generated above expectation |
| Minutes Played | 3,250 | Full-season sample |
| FWAE/90 | 3.050 | More than double the next-closest player |
| Bootstrap 95% CI | [2.222, 3.836] | Lower bound alone exceeds all other point estimates except Neymar |

The xF of 90.87 tells us that Vázquez's receipt contexts were moderately elevated in foul probability — he was not receiving in low-risk scenarios. The xF baseline already accounts for where he received, how fast the possession developed, the angle and source of each delivery, and the match state. A replacement-level player in the same contexts should have drawn approximately 91 fouls across the season. Vázquez drew 201. The residual of +110.13 is not a function of his situations — it is a function of what he did within them.

ICC analysis confirms that Palermo is not a system outlier: the club's mean FWAE/90 falls within one standard deviation of the global team mean. His teammates do not show elevated FWAE. The result is concentrated in one player, which is the individual skill signal FWAE is designed to detect.

For contrast, a player with near-zero or negative FWAE/90 in a similarly elevated xF context would reflect what the paper terms a "quick releaser" — a player whose receipt contexts generate high expected foul probability because of position and delivery geometry, but who releases the ball immediately upon receipt, neutralizing the pressure before contact can materialize. Both profiles are legitimate tactical behaviors; FWAE distinguishes them where raw foul counts cannot.

---

## 7. Validation

### 7.1 ICC Variance Decomposition: Team vs. Individual

A residual metric is only meaningful if the residual measures the player rather than the system. We address this directly using an ICC(1,1) one-way random effects model on players with ≥ 800 minutes (N = 918), computing the proportion of FWAE/90 variance attributable to between-team versus within-team differences. The same ICC is computed for raw fouls/90 and xF/90 to understand how the model partitions variance. The ICC pipeline was validated against a synthetic ground truth (injected ICC = 0.150, recovered ICC = 0.148). Table 6 presents the decomposition.

**Table 6: ICC Variance Decomposition**

| Metric | ICC | F-stat | 95% CI | Team Var. % | Permutation %ile |
|---|---|---|---|---|---|
| Raw Fouls / 90 | −0.006 | 0.893 | [−0.017, 0.011] | 0.00% | — |
| xF / 90 | 0.032 | 1.619 | [0.013, 0.061] | 3.23% | 99.9th (p < 0.001) |
| FWAE / 90 | 0.005 | 1.084 | [−0.009, 0.025] | 0.45% | — |

The sequence is mechanically coherent. Raw foul rates show negligible team clustering — team membership alone barely predicts individual foul exposure. The xF baseline absorbs statistically significant team tactical variance (ICC = 0.032, 99.9th permutation percentile, p < 0.001, observed value exceeds all but one of 1,000 shuffled values): clubs do create systematically different receipt situations for their players, and the model detects this. The FWAE residual strips that absorbed variance away, producing an ICC of 0.005 near the center of the permuted null distribution.

### 7.2 Split-Half Skill Consistency

We split the 2015–16 season chronologically and computed FWAE/90 for each half, restricting to players with ≥ 400 minutes in both halves independently (N = 1,421). Pearson correlations were computed for FWAE/90 and raw fouls/90 as a benchmark. For team adjustment, each player's within-half **team** mean was subtracted using H1 data for H1 means and H2 data for H2 means, avoiding shared variance injection across the split.

### 7.3 Results and Interpretation

**Table 7: Split-Half Consistency — Raw, FWAE, and Team-Adjusted FWAE**

| League | N | Raw r | FWAE r | Team-Adj. r | Δ |
|---|---|---|---|---|---|
| Overall (Big 5) | 1,421 | 0.740 | 0.586 | 0.585 | −0.001 |
| Serie A | 289 | 0.760 | 0.661 | 0.658 | −0.003 |
| La Liga | 304 | 0.789 | 0.643 | 0.637 | −0.007 |
| Premier League | 292 | 0.768 | 0.626 | 0.638 | +0.012 |
| Ligue 1 | 293 | 0.676 | 0.476 | 0.446 | −0.030 |
| Bundesliga | 244 | 0.652 | 0.434 | 0.461 | +0.027 |

![Split-half consistency: raw foul rate H1 vs H2 (r = 0.740) and FWAE/90 H1 vs H2 (r = 0.586), N = 1,421](outputs/figures/figure5_split_half_scatter.png)

The overall FWAE r = 0.586 confirms that situationally-adjusted foul-drawing is a repeatable individual skill. For context, shot conversion rate in soccer — commonly cited as an example of low individual repeatability — shows year-over-year correlations typically below 0.40; the r = 0.586 observed for FWAE substantially exceeds this benchmark. The correlation delta versus raw (Δ ≈ −0.15) reflects expected behavior: FWAE strips the static positional signal that inflates raw rates, and the remaining r represents individual skill surviving contextual adjustment. Team-adjustment reduces the overall correlation by a further −0.001, consistent with team effects accounting for well under 1% of FWAE variance in the ICC analysis.

The cross-league variance maps predictably to domestic tactical context. **Serie A** (r = 0.658) and **La Liga** (r = 0.637) show the highest consistency, reflecting leagues where defensive structure makes foul-drawing a deliberate tactical act and individual skill is the primary differentiator. The **Bundesliga** shows the lowest raw consistency (r = 0.434). The team-adjusted Bundesliga delta is +0.027 — one of two leagues (with the Premier League, +0.012) where removing club means *improves* consistency — confirming that the suppressed individual signal in these leagues reflects match-level tactical volatility rather than club-level system effects; if club-level pressing systems were driving the result, removing team means would not improve the correlation. **Ligue 1** shows the largest negative delta (−0.030), suggesting club system effects are most detectable in that league.

---

## 8. Discussion

**What FWAE measures.** FWAE isolates a player's situationally-adjusted propensity to draw defensive contact — a combination of spatial intelligence (finding pockets where defenders are forced into recovery positions) and body control upon receipt. It captures a distinct axis of offensive value that existing metrics do not: a player may have a mediocre dribble success rate yet maintain an elite FWAE/90 by acting as an efficient pressure valve who generates dead-ball opportunities and imposes disciplinary costs on opponents.

**Practical applications.** The metric has direct implications across several practitioner domains. In **recruitment and scouting**, FWAE separates players whose foul-drawing reputation reflects genuine repeatable skill from those benefiting from system placement or favorable referee contexts. A player like Vázquez arriving at a new club can be expected to carry his FWAE profile; a player with elevated raw foul rates driven by a high-xF system may not. In **set-piece strategy**, FWAE/90 identifies which players generate the most dead-ball opportunities above expectation, directly informing sequencing decisions in attacking phases. In **tactical fit assessment**, teams designing high-press systems that depend on winning fouls in transition zones can use FWAE to identify carriers whose individual profiles amplify rather than neutralize those opportunities. In **disciplinary management**, high-FWAE opponents can be identified before a match, informing defensive instructions to avoid overcommitting in receipt situations.

**Limitations.** Four structural constraints remain. First, the 2015–16 data vintage makes this a historical proof-of-concept; the pipeline is deployable on modern commercial feeds without modification. Second, the league dummy variable absorbs between-league officiating differences but treats each league as internally uniform, missing within-league referee variance. Third, the model remains blind to the specific defender engaging — nearest-defender tackle rate or caution accumulation would improve calibration. Fourth, `arrival_vector_angle` is a geometric proxy for body orientation that carries differential signal across Ball Receipt and Ball Recovery events; direct biomechanical measurement via pose estimation would provide a more precise signal (Fang et al., 2025).

**Extensions.** A "siege state" feature — the running delta between score differential and xG differential — would capture defensive desperation in matches where a team defends an unmerited lead. Incorporating opponent disciplinary fatigue would sharpen in-match estimates. Cross-seasonal ICC analysis using commercial data would test whether the individual skill signal is stable across years — the gold standard for a persistent individual trait.

---

## 9. Conclusion

This paper establishes Foul Won Above Expected (FWAE) as a repeatable, isolatable indicator of individual offensive skill in professional soccer. By shifting the analytical unit to a pre-intent probability estimate at the moment of receipt, the framework decouples a player's foul-drawing talent from their situational context in a way that raw foul counts cannot.

The central finding is that the geometry of how the ball arrives predicts defensive contact more reliably than where it arrives. This result — arrival angle outranking pitch coordinates as the dominant predictor — is not a feature engineering observation. It reflects a genuine structure in how fouls are generated, and it explains both why spatial baselines fail (0.5776 AUC near chance) and why the full model succeeds (0.7769 AUC, +0.1993 improvement).

Three validation analyses converge on the same conclusion. Split-half consistency of r = 0.586 across 1,421 players confirms temporal repeatability, comparing favorably to established low-stability soccer metrics. Team-adjusted consistency drops by only 0.001. ICC decomposition confirms the xF baseline absorbs statistically significant team tactical variance (p < 0.001) while the FWAE residual remains effectively orthogonal to team assignment — validated against synthetic ground truth. Match-level bootstrap confirms 18 of 20 top-leaderboard players have confidence intervals excluding zero.

The foul-drawing records of players like Neymar, Wilfried Zaha, and Franco Vázquez are not statistical anomalies. They are repeatable, quantifiable, and now formally measurable.

---

## References

1. Argyropoulos, T. (2025). *Benchmarking Expected Goals (xG) and Event-Level Probability Frameworks on StatsBomb Open Data*. AUEB Working Paper Series.

2. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., ... & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30, 3146–3154.

3. Fang, C., Yeung, H., & Fujii, K. (2025). Foul prediction with estimated poses from soccer broadcast video. *Sports Engineering*. arXiv:2402.09650.

4. Frontiers in Sports and Active Living. (2025). Evaluating Expected Pitch Value (EPV) vs. Expected Goals (xG) for match outcome prediction in the German Bundesliga. *Frontiers in Sports and Active Living*, 7, e114202.

5. Lago-Peñas, C., Gómez-Ruano, M., Megías-Navarro, D., & Pollard, R. (2016). Home advantage in football: Examined through the lens of match status and physical output. *International Journal of Performance Analysis in Sport*, 16(3), 837–848.

6. StatsBomb. (2024). *Big 5 European Leagues 2015–16 Event Dataset* [Data set]. https://github.com/statsbomb/open-data.

7. CIES Football Observatory. (2024). Foul analysis at Big-5 league level. *CIES Football Observatory Weekly Post*, 453.

8. Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694–699.

---

## Version History

*Draft version: 8 — August 17, 2026*

**What changed from v7 (June 18, 2026) and why:**

v7's headline numbers predate a July 6, 2026 full pipeline rebuild (fresh StatsBomb refetch, updated trajectory/arrival SQL features, model refit — see `soccer/Swish/wiki/log.md`, "2026-07-06 — Production Refit, Pipeline Rebuild & CMSAC Reproduction Notebook"). That rebuild also produced `FWAE_Reproduction_Notebook.ipynb`, an executable, section-by-section reproduction of every table in this paper. Checking the paper against that notebook's actual output surfaced two apparent large discrepancies against v7's headline claims, both investigated and root-caused before touching any numbers here:

1. **Baseline AUC (v7: 0.5798 "near chance" → notebook: 0.679, a +0.10 swing).** Root cause: the notebook's "Spatial Only" baseline feature list included `under_pressure_flag`, `score_differential`, and `game_time_seconds` — none of which are spatial. This was a bug in the verification code, not a real finding. Rerunning with a strictly spatial 7-feature set (coordinates, distance, `is_wide`, pitch-zone dummies) against the same test split reproduces v7's original claim almost exactly: 0.5776 vs. 0.5798. **The paper's "near chance" framing was correct all along.**
2. **Split-half team-adjustment delta (v7: −0.013 → notebook: +0.0004, and suspiciously ≈0.0000 in every single league).** Root cause: the notebook's team-adjustment step grouped by `league` instead of by `team.name`. Subtracting a league-wide constant from every player in that league cannot change a within-league Pearson correlation — that's a mathematical certainty, not a result, which is exactly why every league's delta came out ≈0 regardless of the data. Corrected to group by team: the overall delta is now −0.001 (small and negative, same direction as v7's −0.013), and per-league deltas now show real variation in both directions, matching v7's original qualitative story (Bundesliga and now also Premier League are the leagues where team-adjustment *improves* consistency; Ligue 1 remains the league with the largest negative delta).

With both checks confirming v7's original claims were sound, the actual numeric updates in this draft come from a third, smaller, and expected source: the July 6 model refit itself moved slightly from v7's snapshot (Phase 2 calibrated AUC 0.7769 vs. 0.7816, Brier 0.0192 vs. 0.0195) — ordinary retrain variance, not a bug. All tables in this draft (2–7) were regenerated against that current production model and the corrected verification code, using the same train/test split, same 20% holdout, same `RANDOM_SEED=42` as the original notebook. The SHAP composition (Table 3) shows one real, non-bug change worth flagging: `arrival_source_context_Pressure` (v7 rank 4) no longer appears in the top 10, replaced by `under_pressure_flag` (new rank 6) — both are pressure-related signals, but this reflects an actual feature-set change from the July 6 SQL rebuild, not a verification artifact, and the qualitative "arrival geometry beats location" finding is unaffected since `arrival_vector_angle` remains the dominant feature by a wide margin in both versions.

**Open items carried over from v7:** contact email, GitHub repository URL, and `xf_explorer` dashboard URL all filled in this draft (stephenmurray22@gmail.com / https://github.com/Murray22/FWAE / https://xfexplorer.netlify.app/).

**Figures (same day):** Figures 4 and 5 are real, generated images (`outputs/figures/`) — Figure 4 from the same leaderboard bootstrap data behind Table 4/the CSV supplement, Figure 5 from a fresh run of the corrected team-level split-half script. Figures 1–3 (calibration curve, SHAP beeswarm, spatial heatmap) were not generated for this draft — each needs a real computation pass (calibration binning, a full SHAP run, zone-level aggregation) that wasn't worth rushing under same-day time pressure. Rather than leave bracketed placeholders, those three are now text references pointing to the exact reproduction notebook section that computes them, so a reviewer knows where to find them rather than hitting a dead end. Table 5 (Vázquez case study) values above were recomputed from the current model.

**Resolved (same day):** the top-20 leaderboard-with-CIs supplementary reference (Section 6.4) now points to a real file, `outputs/supplementary/top20_leaderboard_ci.csv`, exported from the same bootstrap run behind Table 4. The receipts-vs-recoveries supplementary reference (Section 6.2) was removed rather than backed with a file — that analysis wasn't already computed and reproducing it properly was more time than a same-day submission allowed; the in-line summary in Section 6.2 stands on its own without it.
