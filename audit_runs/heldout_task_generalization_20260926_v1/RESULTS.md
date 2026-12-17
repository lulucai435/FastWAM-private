# Held-out task generalization audit

**Task-general signal: PASS (descriptive, within these held-out suites).**

The fixed signal generalizes in direction to most held-out tasks, but is not uniformly strong. K4 rho attenuates from0.601 to0.487 (task-demeaned:0.538 to0.434); full16 remains 0.554 pooled and0.541 task-demeaned. K4 is positive in26/28 tasks (92.9%), with median0.380; full16 is positive in24/28 (85.7%). This supports cross-task association without feature reselection, not universal task-level reliability or a calibrated deployment threshold.

K4 exceptions: libero_10/task5 (−0.276) and libero_spatial/task9 (−0.233). Full16 is also negative for libero_goal/task4 (−0.136) and task6 (−0.110), in addition to those two tasks. Several positive effects are near zero; a positive sign is not a claim of statistical significance. PASS is a qualitative audit verdict, not a formal hypothesis-test result.

Fixed zero-based l19 / V / relative L2; positive distance means larger tail error. H32 / N10 / E16, unchanged checkpoint and preprocessing. Mean of four scalar distances (future-noise seeds71–74), current seed71. No reselection, sign flip, threshold tuning or classifier.

Held out from feature selection: 28 tasks (task3–9 per suite), 84 episodes, 772 transitions; 81 successful episodes. All failed episodes are retained. Initial states0/1/2 per task.

Reliable / stale transitions: 676 / 96; AUROC/AP are undefined when only one class is present.

## Development comparison

| Metric | Development: 12 tasks | Held-out: 28 tasks |
|---|---:|---:|
| rho_k4 | 0.600929 | 0.486619 |
| task_demeaned_rho_k4 | 0.537748 | 0.434170 |
| rho_full16 | 0.585253 | 0.554390 |
| task_demeaned_rho_full16 | 0.575856 | 0.540881 |
| reliable_auroc | 0.876791 | 0.861794 |
| reliable_ap | 0.964568 | 0.975189 |
| stale_ap | 0.589535 | 0.505343 |
| reliable_fraction | 0.801075 | 0.875648 |

## K4 task-level distribution

| Cohort | Positive / negative / zero / undefined | Positive / all | Positive / defined | Q1 | Median | Q3 |
|---|---:|---:|---:|---:|---:|---:|
| Development | 11 / 1 / 0 / 0 | 0.916667 | 0.916667 | 0.271234 | 0.415235 | 0.608762 |
| Held-out | 26 / 2 / 0 / 0 | 0.928571 | 0.928571 | 0.215016 | 0.379952 | 0.600042 |

## Full16 task-level distribution

| Cohort | Positive / negative / zero / undefined | Positive / all | Positive / defined | Q1 | Median | Q3 |
|---|---:|---:|---:|---:|---:|---:|
| Development | 11 / 1 / 0 / 0 | 0.916667 | 0.916667 | 0.334091 | 0.400549 | 0.531547 |
| Held-out | 24 / 4 / 0 / 0 | 0.857143 | 0.857143 | 0.213644 | 0.475994 | 0.644516 |

## All held-out tasks

| Task | Description | Episodes | Successes | Transitions | K4 rho | Full16 rho |
|---|---|---:|---:|---:|---:|---:|
| libero_10/task3 | KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it | 3 | 3 | 38 | 0.258343 | 0.155269 |
| libero_10/task4 | LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate | 3 | 3 | 39 | 0.505263 | 0.498988 |
| libero_10/task5 | STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy | 3 | 3 | 31 | -0.276210 | -0.058065 |
| libero_10/task6 | LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate | 3 | 2 | 71 | 0.678840 | 0.791315 |
| libero_10/task7 | LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket | 3 | 3 | 41 | 0.396690 | 0.521429 |
| libero_10/task8 | KITCHEN_SCENE8_put_both_moka_pots_on_the_stove | 3 | 3 | 63 | 0.093414 | 0.321189 |
| libero_10/task9 | KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it | 3 | 3 | 44 | 0.363214 | 0.465821 |
| libero_goal/task3 | open_the_top_drawer_and_put_the_bowl_inside | 3 | 2 | 44 | 0.698097 | 0.672727 |
| libero_goal/task4 | put_the_bowl_on_top_of_the_cabinet | 3 | 3 | 15 | 0.357143 | -0.135714 |
| libero_goal/task5 | push_the_plate_to_the_front_of_the_stove | 3 | 3 | 22 | 0.590062 | 0.646527 |
| libero_goal/task6 | put_the_cream_cheese_in_the_bowl | 3 | 3 | 17 | 0.031863 | -0.110294 |
| libero_goal/task7 | turn_on_the_stove | 3 | 2 | 32 | 0.820748 | 0.825147 |
| libero_goal/task8 | put_the_bowl_on_the_plate | 3 | 3 | 12 | 0.041958 | 0.391608 |
| libero_goal/task9 | put_the_wine_bottle_on_the_rack | 3 | 3 | 22 | 0.294184 | 0.380011 |
| libero_object/task3 | pick_up_the_bbq_sauce_and_place_it_in_the_basket | 3 | 3 | 22 | 0.350649 | 0.486166 |
| libero_object/task4 | pick_up_the_ketchup_and_place_it_in_the_basket | 3 | 3 | 23 | 0.626482 | 0.710474 |
| libero_object/task5 | pick_up_the_tomato_sauce_and_place_it_in_the_basket | 3 | 3 | 20 | 0.735338 | 0.619549 |
| libero_object/task6 | pick_up_the_butter_and_place_it_in_the_basket | 3 | 3 | 23 | 0.515810 | 0.216403 |
| libero_object/task7 | pick_up_the_milk_and_place_it_in_the_basket | 3 | 3 | 22 | 0.704122 | 0.740260 |
| libero_object/task8 | pick_up_the_chocolate_pudding_and_place_it_in_the_basket | 3 | 3 | 25 | 0.529231 | 0.643846 |
| libero_object/task9 | pick_up_the_orange_juice_and_place_it_in_the_basket | 3 | 3 | 18 | 0.653251 | 0.205366 |
| libero_spatial/task3 | pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate | 3 | 3 | 19 | 0.591228 | 0.787719 |
| libero_spatial/task4 | pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate | 3 | 3 | 21 | 0.342857 | 0.516883 |
| libero_spatial/task5 | pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate | 3 | 3 | 15 | 0.182143 | 0.017857 |
| libero_spatial/task6 | pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate | 3 | 3 | 18 | 0.502580 | 0.574819 |
| libero_spatial/task7 | pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate | 3 | 3 | 21 | 0.225974 | 0.298701 |
| libero_spatial/task8 | pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate | 3 | 3 | 15 | 0.139286 | 0.425000 |
| libero_spatial/task9 | pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate | 3 | 3 | 19 | -0.233333 | -0.207018 |

K4 = normalized-action RMSE(old[16:20], new[:4]); full16 uses old[16:32], new[:16]. Reliable remains strictly K4 < 0.1. Labels use original executed-policy plans, not replay actions. Task demeaning subtracts raw within-task means before ranking. Undefined correlations are retained; quartiles use defined tasks only, with linear interpolation.

These tasks are held out from signal selection, not necessarily policy training. Three episodes per task and dependent within-episode transitions limit precision. No population confidence interval, causality or online availability at t is claimed: the signal requires the realized current(t+16).

## Execution and verification

Job pt-kmntjzlr succeeded on September26, 2026 at22:38:35 +08:00, with zero retries; runtime62m50s on one NVIDIA H100 80GB HBM3 (torch2.7.1+cu128 / CUDA12.8). 3172 measured joint calls plus3 warmups completed31750 Action-DiT evaluations. No environment or training steps were run in this replay. The original84-episode collection was preserved after a standalone-config failure in v1; only the unused training-log output path was corrected. Original action labels were never replaced.

Post-run CPU review checked source/config/cohort and archive hashes, all84 initial-state identities, all772 original labels/pairings, all856 saved feature bundles, every seed distance, trace structure and noise identity, plus all pooled/per-task metrics against independent rank/AUC/AP formulas. Quartiles and CSV/Markdown tables were cross-checked. Within-state current-V seed differences: 0; measured compile-graph additions: 0. No collection-action or existing-state KV numerical replay gate was added.

Artifacts: `SUMMARY.json`, `per_task.csv`, `fixed_scores.npz`, `REVIEW_COMPLETE.json`, `COMPLETION_AUDIT.md`. Reliable AP should be read against the87.56% reliable prevalence; the reliable/stale AUROC is0.862, and stale AP0.505 against12.44% prevalence.
