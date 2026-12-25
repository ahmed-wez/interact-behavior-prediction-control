# Figure captions and exact inputs

All figures are empirical unless the caption describes an elementary conditional argument. Source data are included under `results/`. Reproduce them with `python analysis/plot_figures.py`. PNG files are rendered at 320 dpi. SVG text remains editable.

## Figure 1. Complete-answer prediction and cost

The preselected V105 cubic predictor matched 85/128 first tokens but only 5/128 entire sequences. Component copying and secondary methods did better on this dependent cohort. The cost panel shows incremental calls with shared caches, not standalone timings. The larger family remains unevaluable after a documented stopping deviation.

Files: `01_complete_answer_prediction.png`, `01_complete_answer_prediction.svg`. Data: `results/v105_complete_sequences.json`.

## Figure 2. Task binding, decoding and causal intervention

Moving the query before the facts reduced complete game accuracy from 64/64 to 32/64. Prespecified task-direction additions did not selectively repair it. The right panel is a separate retrospective supervised analysis. All four input bits were recoverable on a same-layout scene-transfer split even though the model answered only 32/64 cases correctly. Neither panel establishes a portable decoder or prevention during learning. All 17 conditions remain in the result table.

Files: `02_task_binding_and_interventions.png`, `02_task_binding_and_interventions.svg`. Data: `results/v110_interventions.json`, `results/v110_decoding.json`.

## Figure 3. A local limitation of score correction

For every plotted query-first conflict pair, the model's Open-minus-Closed margin is lower on the Open-target input than on its Closed-target counterpart. A shared order-preserving correction and threshold cannot make both answers correct. This is an elementary conditional ordering argument applied to eight observed pairs. It does not exclude marker-dependent or nonlinear internal repairs. Both panels share one checkpoint.

Files: `03_marker_ordering_limit.png`, `03_marker_ordering_limit.svg`. Data: `results/v110_marker_ordering.json`.

## Figure 4. Learning objectives and retained capability

Ordinary answer/EOS learning, same-label pairing and signed interaction learning used matched 96-update histories for seed 241201. All ended with the same 48/64 active named answers and identical 128 named responses. All failed their intended-rule acquisition witness. WORLD retention differed from old-game retention. These dependent treatments are not independent model replications.

Files: `04_matched_acquisition_and_retention.png`, `04_matched_acquisition_and_retention.svg`. Data: `results/citrine_acquisition.json`.

## Figure 5. Equal accuracy, different shortcuts

In the component-first curriculum, date accuracy was 6/8 at updates 56 and 96. The earlier state followed the card on all eight cases. The later state answered Open on all eight. Only the plotted checkpoints were observed, and dashed segments are guides. The final strict acquisition candidate failed. Its five WORLD regressions repeat one configuration across five layouts.

Files: `05_curriculum_shortcut_trajectory.png`, `05_curriculum_shortcut_trajectory.svg`. Data: `results/curriculum_acquisition.json`.

## Figure 6. Matched training order changes collateral damage

Curriculum and shuffled order used exactly the same weighted examples and produced the same 128 final named answers. Curriculum retained 35/40 WORLD and 40/40 old-game responses. Shuffled order retained 20/40 and 25/40. The resulting 5 versus 35 regressions repeat one versus seven configurations across five layouts. Neither arm learned the intended rule, and the frozen primary active-accuracy order-advantage requirement failed.

Files: `06_matched_training_order.png`, `06_matched_training_order.svg`. Data: `results/matched_training_order.json`.
