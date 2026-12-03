# Retsu phase-1 master checkpoint

2026-11-22. Dragon `queue_done` at 2026-11-21T13:13:44Z. The cited sweep is the one whose Flipout posterior is a Keras weight. All nine jobs stopped at early-stop wait 80/80 with learning rate 4.8e-7. MAE is the seasonal component in price units. Reloading each champion reproduces the 2024 MAE with difference 0.

Task 5 stays blocked. Tasks 1–4 are the follow-up this checkpoint authorizes: encoder panel and seed-7 control embeddings on Dragon CPU, coverage and the 2024 semester split on Dragon CPU at the same time, then the control head on the RTX 4090. Omega's GPU stays Musashi's.

## Results

| # | Result | Sign | Numbers |
|---|---|---|---|
| 1 | Identidad del encoder 61 | Positivo | Ventanas estrictas 2016–2024: 38782 filas, 28991 ids. 2020–2024: 19197, 14360. 2024–2025: 4912, 3627. Salida de 4 ventanas: [4, 208], finita. |
| 2 | Encoder CPU contra la 4090 | Positivo | Diferencia máxima absoluta 0.001052. El umbral de aborto era 0.01. Los embeddings guardados son los de CPU. |
| 3 | STL causal en train | Positivo | Periodo 48, seasonal 13, robust, historia 192. Fuerza en orígenes 0.3203 (mínimo 0.30). ACF del residual en orígenes −0.07455. ACF del residual en todo el train −0.09045 (tope 0.10). |
| 4 | Soporte de horizontes | Negativo de 72 h en adelante | Corto usable: 1–6 h. Pool 24896, monitor 1506, 2024: 3303. Largo usable: 24 y 48 h. Pool 8946, monitor 527, 2024: 1188. 72, 96, 120 y 144 h no dejan 1575 de train y 200 de monitor dentro del mismo segmento. |
| 5 | Barrido sin estandarizar la seasonal | Negativo, inválido | 2024 cerca de 2.74–2.77 en el corto y 2.34–2.44 en el largo, contra naive 0.001391 y 0.004382. La cabeza estaba en unidades de orden 1. No es el resultado. |
| 6 | short_1575 | Negativo contra la persistencia | Época 423, campeón 343, 4 reducciones. Train 0.003863, mejor val 0.002570, 2024: 0.002032. Naive 2024: 0.001295. Naive monitor: 0.001391. |
| 7 | short_3150 | Negativo | Época 440, campeón 360, 4 reducciones. Train 0.003315, mejor val 0.002403, 2024: 0.001902. Mismos naive. |
| 8 | short_6300 | Negativo | Época 281, campeón 201, 4 reducciones. Train 0.003190, mejor val 0.002316, 2024: 0.001885. |
| 9 | short_12600 | Negativo, el mejor corto | Época 183, campeón 103, 4 reducciones. Train 0.002963, mejor val 0.002274, 2024: 0.001842. Por horizonte en 2024: 0.001776, 0.001807, 0.001830, 0.001863, 0.001869, 0.001905 contra naive 0.000693, 0.001006, 0.001245, 0.001446, 0.001617, 0.001766. |
| 10 | short_24896 | Negativo | Época 182, campeón 56, 5 reducciones. Train 0.002894, mejor val 0.002291, 2024: 0.001845. Más datos después de 12600 no bajan el 2024. |
| 11 | long_1575 | Positivo contra la persistencia seasonal | Época 263, campeón 183, 4 reducciones. Train 0.004215, mejor val 0.002871, 2024: 0.002255. Naive 2024: 0.003124. Naive monitor: 0.004382. |
| 12 | long_3150 | Positivo | Época 203, campeón 123, 4 reducciones. Train 0.004086, mejor val 0.002767, 2024: 0.002270. |
| 13 | long_6300 | Positivo | Época 204, campeón 65, 5 reducciones. Train 0.003612, mejor val 0.002789, 2024: 0.002242. |
| 14 | long_8946 | Positivo, el mejor largo | Época 181, campeón 60, 5 reducciones. Train 0.003623, mejor val 0.002732, 2024: 0.002235. Horizonte 24: 0.002195 contra 0.003157, R² 0.095. Horizonte 48: 0.002274 contra 0.003090, R² 0.050. Desde 6300 el 2024 ya no baja. |
| 15 | Posterior Flipout entrenado | Positivo como peso, sin mejorar el error | `loc` std salió de 0.053 y quedó entre 0.094 y 0.216. Escala media salió de 0.99 y quedó entre 0.759 y 0.935. El 2024 quedó a menos de 0.00003 del barrido en que ese posterior estaba congelado. |
| 16 | Precio reconstruido, short_12600, 2024, 3303 filas | Negativo | Tendencia del origen más seasonal predicha contra el CLOSE futuro. Horizontes 1–6: 0.001873, 0.001962, 0.002050, 0.002154, 0.002241, 0.002351. Persistencia del CLOSE: 0.000552, 0.000780, 0.000971, 0.001124, 0.001272, 0.001415. |
| 17 | Precio reconstruido, long_8946, 2024, 1188 filas | Negativo | 24 h: reconstrucción 0.004071 contra persistencia del CLOSE 0.003370. 48 h: 0.004919 contra 0.004399. |
| 18 | Techo con la seasonal verdadera más la tendencia del origen | Mixto | short_12600, horizontes 1–6: 0.000523, 0.000654, 0.000786, 0.000912, 0.001031, 0.001142, por debajo de la persistencia del CLOSE. long_8946, 24 h: 0.002774 contra 0.003370. 48 h: 0.004967 contra 0.004399, por encima. |

The unscaled sweep in row 5 stays archived and is not cited. The strategy plugin did not receive these values.

## Pending work at the time of this checkpoint

| # | Task | What is measured | Machine and GPU | Parallel |
|---|---|---|---|---|
| 1 | Frozen encoder panel | L2 norm and activation range by group, 1×1 fusion, `fixed_fusion_offset`, `post_fusion` attention and the TCN core, on a fixed window panel | Dragon CPU. The 4090 is not required | Yes, with rows 2 and 3, and with a 4090 training job |
| 2 | Posterior coverage | Empirical versus nominal coverage, and interval width, by horizon, on H2 2023 and 2024. Uses the nine saved champions | Dragon CPU | Yes, with rows 1 and 3 |
| 3 | 2024 semester cut | MAE, naive and R² by horizon on 2024 H1 and H2 | Dragon CPU | Yes, with rows 1 and 2 |
| 4 | Control without pretrained weights | Same Bayesian head, same rows, same protocol. 2024 seasonal MAE against persistence, to see what the 61 encoder adds | Dragon RTX 4090. Omega's GPU stays Musashi's | Not with another training job on that 4090. Yes with rows 1–3 on CPU |
| 5 | Horizons 72, 96, 120 and 144 | Nothing under the current segment mask: there are not 1575 train rows and 200 monitor rows | None, until that rule changes | Not applicable |

## Follow-up already measured

Tasks 1–4 finished on 2026-11-22. The seed-7 control reached `queue_done` at 2026-11-22T18:27:08Z. Task 5 was not run.

| # | Task | Result |
|---|---|---|
| 1 | Encoder panel, 377 windows (256 train, 60 monitor, 61 holdout) | Frozen relative L2 is 0. The panel matches the saved CPU embeddings with max abs 2.38e-7. Parameter L2: branches 21.67, fusion 5.08, post_fusion 6.34, core 7.18. `fixed_fusion_offset` L2 3.04, absmax 0.729. Activation std: fusion 0.668, fusion plus offset 0.748, post_fusion 0.517, core and encoder output 0.353. All 22 branches and every activation are finite. |
| 2 | 90% predictive interval, 24 Flipout samples | short_12600 holdout coverage by horizon 0.739, 0.747, 0.741, 0.726, 0.726, 0.723. Mean width about 0.0055. long_8946 holdout coverage 0.757 at 24 h and 0.715 at 48 h. Width 0.00626 and 0.00660. Nominal is 0.90, so the intervals are short of calibrated. |
| 3 | 2024 semesters | short_12600 H1 MAE 0.001830 against naive 0.001237 (1684 rows). H2 MAE 0.001854 against naive 0.001356 (1619 rows). long_8946 H1 MAE 0.002170 against naive 0.003135 (600 rows). H2 MAE 0.002301 against naive 0.003113 (588 rows). The full-year sign holds in both halves. |
| 4 | Seed-7 encoder, model.pt not loaded | Embeddings differ from the pretrained encoder by max abs 11.41. All nine heads stopped at early-stop wait 80/80 and LR 4.8e-7. Every 2024 MAE is lower than the pretrained head. Best short is short_24896 at 0.001591 against pretrained 0.001845 and 2024 naive 0.001295. Best long is long_8946 at 0.002220 against pretrained 0.002235 and 2024 naive 0.003124. The pretrained recipe-61 weights do not improve this seasonal target. |
| 5 | Horizons 72–144 | Not run. The segment mask still does not admit them. |

2024 seasonal MAE of the seed-7 control minus the pretrained head. A negative delta means the control is lower. Monitor naive is 0.001391 short and 0.004382 long. 2024 naive is 0.001295 short and 0.003124 long.

| Job | Epoch | Champion | Train | Best val | Control 2024 | Pretrained 2024 | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| short_1575 | 475 | 395 | 0.004125 | 0.002269 | 0.001803 | 0.002032 | −0.000229 |
| short_3150 | 430 | 350 | 0.003330 | 0.002123 | 0.001633 | 0.001902 | −0.000269 |
| short_6300 | 267 | 187 | 0.003157 | 0.002090 | 0.001611 | 0.001885 | −0.000275 |
| short_12600 | 188 | 96 | 0.002885 | 0.002099 | 0.001603 | 0.001842 | −0.000239 |
| short_24896 | 182 | 49 | 0.002818 | 0.002100 | 0.001591 | 0.001845 | −0.000255 |
| long_1575 | 226 | 146 | 0.004423 | 0.002798 | 0.002213 | 0.002255 | −0.000042 |
| long_3150 | 188 | 108 | 0.004279 | 0.002759 | 0.002232 | 0.002270 | −0.000038 |
| long_6300 | 183 | 103 | 0.003651 | 0.002744 | 0.002229 | 0.002242 | −0.000013 |
| long_8946 | 182 | 70 | 0.003747 | 0.002739 | 0.002220 | 0.002235 | −0.000014 |

short_24896 by horizon in 2024: 0.001485, 0.001535, 0.001571, 0.001619, 0.001651, 0.001684 against naive 0.000693, 0.001006, 0.001245, 0.001446, 0.001617, 0.001766. Horizon 6 is the only short horizon under its own persistence. long_8946: 0.002148 at 24 h against 0.003157, and 0.002293 at 48 h against 0.003090.

## Layout

- Pretrained champions: `/var/tmp/retsu-phase1/jobs`.
- Untracked-Flipout archive: `/var/tmp/retsu-phase1/jobs_flipout_untracked_20261121`.
- Follow-up outputs: `/var/tmp/retsu-phase1/followup`.
- Seed-7 control queue: `/var/tmp/retsu-phase1-control`.
- Tools in this repo: `tools/retsu_phase1`.
- CLOSE queues: `/var/tmp/retsu-phase1-close-seed7` and `/var/tmp/retsu-phase1-close-pretrained`.
- CLOSE summary: `/var/tmp/retsu-phase1/followup/close_results.json`.

## CLOSE target, 2026-11-22

Both queues finished `queue_done`. Seed-7 at 2026-11-22T19:24:19Z. Pretrained at 2026-11-22T19:28 UTC, log exit 2026-11-22T14:28:47-05:00. Every job stopped at early-stop wait 80/80 and LR 4.8e-7. The target is future CLOSE on the seasonal masks. The naive is CLOSE at the origin. 2024 persistence is 0.000552, 0.000780, 0.000971, 0.001124, 0.001272, 0.001415 for 1–6 h, and 0.003370, 0.004399 for 24 h and 48 h.

No horizon beats that persistence. The gates were 0.001415 at 6 h and 0.003370 at 24 h. The lowest 6 h MAE is 0.028627 (pretrained short_3150). The lowest 24 h MAE is 0.018976 (seed-7 long_1575). `Prediction_h_*` and `Prediction_d_*` were not written.

Several champions are epoch 1: the validation loss never improved on the CLOSE level after the first epoch.

| Encoder | Job | Epoch | Champion | Train | Best val | 2024 | 6 h or 24 h |
|---|---|---:|---:|---:|---:|---:|---:|
| seed-7 | short_3150 | 367 | 1 | 0.022680 | 0.031427 | 0.029349 | 6 h 0.029118 |
| seed-7 | long_1575 | 181 | 1 | 0.031648 | 0.022098 | 0.018952 | 24 h 0.018976 |
| pretrained | short_3150 | 181 | 1 | 0.020605 | 0.031143 | 0.028897 | 6 h 0.028627 |
| pretrained | long_1575 | 181 | 1 | 0.030552 | 0.022929 | 0.019464 | 24 h 0.019107 |

The other seven jobs on each encoder are higher. Full rows are in `close_results.json`.

## CLOSE change, 2026-11-22

The level run predicted the train mean of CLOSE (about 1.111, train MAE stuck at the 0.0208 standard deviation) and never approached the origin price. The next measurement is the change: future CLOSE minus CLOSE at the origin. Zero change is CLOSE persistence, so the 2024 gates stay 0.001415 at 6 h and 0.003370 at 24 h. Masks, horizons 1–6, 24 and 48, champion protocol, and both frozen embeddings are unchanged. The encoder stays frozen.

`build_dclose_targets.py` refused to train unless the recomputed 2024 persistence matched `followup/close_persistence.json`. It matched. The 1 h change standard deviation on the short pool was 0.001147, against a CLOSE-level standard deviation of 0.0544. Both queues finished `queue_done` with early-stop wait 80/80, five LR reductions, and LR 4.8e-7. Seed-7 exited 2026-11-22T16:08:46-05:00. Pretrained exited 2026-11-22T16:12:49-05:00. `Prediction_h_*` and `Prediction_d_*` were not written.

No 6 h forecast beat 0.001415362. The closest is seed-7 `short_12600` at 0.001415892. Seven of the eight 24 h forecasts sit under 0.003369959, by 2.6e-6 to 1.95e-5. The largest gap is seed-7 `long_8946` at 0.003350437. Seed-7 `long_6300` at 24 h is 0.003381522 and misses. The train mean of the 24 h change is about 1e-4, larger than every one of those gaps, and several champions are epoch 1. Validation MAE sits on the zero-change naive. Full rows are in `followup/dclose_results.json`.

| Encoder | Job | Epoch | Champion | Train | Best val | 2024 | Gate horizon |
|---|---|---:|---:|---:|---:|---:|---|
| seed-7 | short_1575 | 223 | 4 | 0.002866 | 0.001240 | 0.001021 | 6 h 0.001417293 |
| seed-7 | short_3150 | 184 | 3 | 0.002547 | 0.001239 | 0.001020 | 6 h 0.001416696 |
| seed-7 | short_6300 | 184 | 8 | 0.002217 | 0.001239 | 0.001020 | 6 h 0.001416139 |
| seed-7 | short_12600 | 181 | 13 | 0.001941 | 0.001237 | 0.001019 | 6 h 0.001415892 |
| seed-7 | short_24896 | 182 | 10 | 0.001814 | 0.001236 | 0.001019 | 6 h 0.001415904 |
| seed-7 | long_1575 | 194 | 1 | 0.007797 | 0.004091 | 0.003890 | 24 h 0.003366316 |
| seed-7 | long_3150 | 181 | 64 | 0.007015 | 0.004093 | 0.003890 | 24 h 0.003358936 |
| seed-7 | long_6300 | 186 | 7 | 0.006336 | 0.004111 | 0.003889 | 24 h 0.003381522 |
| seed-7 | long_8946 | 192 | 35 | 0.006460 | 0.004061 | 0.003871 | 24 h 0.003350437 |
| pretrained | short_1575 | 181 | 7 | 0.002664 | 0.001242 | 0.001026 | 6 h 0.001426734 |
| pretrained | short_3150 | 181 | 26 | 0.002287 | 0.001238 | 0.001024 | 6 h 0.001423725 |
| pretrained | short_6300 | 181 | 17 | 0.002064 | 0.001239 | 0.001024 | 6 h 0.001420456 |
| pretrained | short_12600 | 181 | 14 | 0.001831 | 0.001235 | 0.001023 | 6 h 0.001422806 |
| pretrained | short_24896 | 181 | 10 | 0.001730 | 0.001235 | 0.001024 | 6 h 0.001421997 |
| pretrained | long_1575 | 181 | 9 | 0.007414 | 0.004163 | 0.003882 | 24 h 0.003359879 |
| pretrained | long_3150 | 193 | 13 | 0.006852 | 0.004170 | 0.003880 | 24 h 0.003358567 |
| pretrained | long_6300 | 186 | 1 | 0.006235 | 0.004146 | 0.003881 | 24 h 0.003367314 |
| pretrained | long_8946 | 258 | 5 | 0.006303 | 0.004138 | 0.003882 | 24 h 0.003362254 |

## Account, 2026-11-22

The handoff sends the forecast and the naive through the same long/short plugin after the error tables. The price column is origin CLOSE plus the predicted change. The naive column is the origin CLOSE. Champions are seed-7 and pretrained `short_24896` with `long_8946`. The second predict reproduced the saved 2024 MAE within 1e-5. The individual is the plugin default `(5, 0.9, 2.0, 0.5, 2.0, 24)`, not fit on 2024. The feed is the 1188 holdout hours that have both horizons. Open, high and low are the CLOSE, because the STL series has no range.

Persistence takes no trade: the predicted price is the current price, and the entry asks for 5 pips. The change champions do trade, and the account falls.

| Arm | Profit USD | Trades | Win % | Sharpe | Max trade DD, pips |
|---|---:|---:|---:|---:|---:|
| seed-7 model | -220.23 | 145 | 46.2 | -9.04 | 306 |
| seed-7 persistence | 0.00 | 0 |  |  |  |
| pretrained model | -365.57 | 109 | 40.4 | -14.82 | 322 |
| pretrained persistence | 0.00 | 0 |  |  |  |

Start balance is 10000. Full trades are in `followup/account/account_results.json`. `Prediction_h_*` and `Prediction_d_*` were not written into the predictor pipeline.

## Curves, 2026-11-22

The handoff asks for a TRAIN/VAL figure per run, with the learning rate and each reduction, plus the hash of the restored champion. `plot_curves.py` read the 54 `epochs.jsonl` files of the six cited queues and did not fit or predict. The figures and `champion_sha256` values are in `/var/tmp/retsu-phase1/followup/curves/`. Nine jobs in each of seasonal pretrained, seasonal seed-7, CLOSE seed-7, CLOSE pretrained, change seed-7, and change pretrained.

## Encoder fine-tune, 2026-11-22

The frozen linear head does not beat CLOSE persistence, and the true seasonal plus the origin trend does. This contrast keeps that seasonal target, the same masks, the full pools, and the same champion rule. The only change is whether the recipe-61 encoder receives gradients. A fresh torch linear head is used in both arms so the head class is not confounded with Flipout. `dump_windows.py` rebuilt the 32618 windows of shape [13, 61] and matched the saved CPU embedding with max abs 0. Both queues finished at 2026-11-22T17:37:42-05:00. Every job stopped at early-stop wait 80/80, four LR reductions, and LR 4.8e-7.

| Arm | Job | Epoch | Champion | Train | Best val | 2024 seasonal |
|---|---|---:|---:|---:|---:|---:|
| frozen | short | 419 | 339 | 0.002318 | 0.002229 | 0.001808 |
| frozen | long | 205 | 125 | 0.002762 | 0.002739 | 0.002229 |
| tuned | short | 179 | 7 | 0.001398 | 0.001578 | 0.001372 |
| tuned | long | 179 | 4 | 0.001896 | 0.002708 | 0.002217 |

Tuned short by horizon: 0.001181, 0.001258, 0.001346, 0.001423, 0.001482, 0.001542. The 2024 seasonal naive is 0.000693, 0.001006, 0.001245, 0.001446, 0.001617, 0.001766. Horizons 4, 5 and 6 beat that naive. Horizons 1, 2 and 3 do not. The mean 0.001372 stays above the naive mean 0.001295. Tuned long is 0.002198 at 24 h and 0.002236 at 48 h, against seasonal naive 0.003157 and 0.003090. The frozen long arm is 0.002183 and 0.002274. Fine-tuning moves the short seasonal error and leaves the long arm where the frozen head already was.

Price reconstruction is trend at the origin plus the seasonal forecast, against future CLOSE. No horizon beats CLOSE persistence. Tuned short, horizons 1–6: 0.001067, 0.001211, 0.001356, 0.001505, 0.001640, 0.001775 against 0.000552, 0.000780, 0.000971, 0.001124, 0.001272, 0.001415. Tuned long: 0.004162 against 0.003370 at 24 h, and 0.004988 against 0.004399 at 48 h. The gates 0.001415 and 0.003370 stay closed. `Prediction_h_*` and `Prediction_d_*` were not written. Rows are in `followup/unfreeze_results.json`.

## CLOSE-change fine-tune, 2026-11-22

The seasonal fine-tune lowered the short seasonal error and still lost the CLOSE reconstruction. This queue trains on the change, future CLOSE minus CLOSE at the origin, with the windows already checked. Frozen torch head first, then the recipe-61 encoder unfrozen. Full short and long pools. Both finished at 2026-11-22T19:33:53-05:00. Every job stopped at early-stop wait 80/80, four LR reductions, and LR 4.8e-7. Champions are epochs 13, 1, 3 and 2.

| Arm | Job | Epoch | Champion | Train | Best val | 2024 | Gate horizon |
|---|---|---:|---:|---:|---:|---:|---|
| frozen | short | 179 | 13 | 0.001321 | 0.001235 | 0.001022 | 6 h 0.00141910 |
| frozen | long | 179 | 1 | 0.004820 | 0.004130 | 0.003885 | 24 h 0.00336604 |
| tuned | short | 179 | 3 | 0.001117 | 0.001233 | 0.001022 | 6 h 0.00141894 |
| tuned | long | 179 | 2 | 0.002613 | 0.004143 | 0.003882 | 24 h 0.00337172 |

The 6 h gate is 0.00141536. Both short arms miss it. The 24 h gate is 0.00336996. The frozen long arm sits under it by 3.9e-6, with the champion at epoch 1. The tuned long arm misses it. Validation of every arm stays on the zero-change naive. Unfreezing the encoder does not move the CLOSE change off persistence. `Prediction_h_*` and `Prediction_d_*` were not written. Rows are in `followup/unfreeze_change_results.json`.

## Pending closed, 2026-11-23

The four unfreeze queues now have TRAIN/VAL figures. The manifest at `followup/curves/manifest.json` has 62 curves. The eight new ones are the frozen and tuned seasonal arms and the frozen and tuned CLOSE-change arms. Each champion file is hashed.

Horizons 72, 96, 120 and 144 were counted again under the same-segment rule. Each one has 0 train rows, 0 monitor rows and 0 holdout rows. The prefix of 24 h and 48 h is unchanged: 8946 train and 527 monitor. The rule was not relaxed and nothing was trained. The count is `followup/horizons_72.json`.

Price columns stay unwritten. No 2024 horizon beat CLOSE persistence by a usable margin, so `Prediction_h_*` and `Prediction_d_*` were not given to the plugin.

## Seasonal increment, 2026-11-23

The level head loses seasonal persistence at 1 h, 2 h and 3 h. This queue keeps the causal STL seasonal and predicts the increment, so the level is the origin seasonal plus that increment. Same 61 features, same windows, same masks. One short row and twelve long rows had no origin seasonal and were dropped. Frozen encoder first, then fine-tuned. Both finished at 2026-11-23T12:55:52-05:00. Every job stopped at early-stop wait 80/80, four LR reductions, and LR 4.8e-7.

Validation is H2 2023. The tuned champion beats seasonal persistence on every horizon there: 1 h 0.000720 against 0.000732, 2 h 0.001022 against 0.001059, 3 h 0.001238 against 0.001315, 4 h 0.001425 against 0.001545, 5 h 0.001573 against 0.001749, 6 h 0.001725 against 0.001947, 24 h 0.003079 against 0.003926, 48 h 0.003532 against 0.004839. The frozen champion also beats every horizon on that split.

2024, tuned: 0.000677, 0.000957, 0.001167, 0.001335, 0.001467, 0.001590, and 0.002621 at 24 h, 0.002416 at 48 h. All eight are under persistence. The 1 h gap is 0.000016. Rows are in `followup/sdelta_results.json`. Prediction columns were not written.

The measured quantity is the MAE of the causal STL seasonal level. The model emits the increment, and the level is the origin seasonal plus that increment. The naive is persistence of that level: the forecast is the seasonal at the origin, which is an increment of zero. It is not a trained model. Training is `available_at < 2023-07-01`. Validation is H2 2023 and selects the champion. Test is 2024 and does not select weights. The training log stores only the mean MAE across horizons. Per-horizon MAE is stored for validation and for the 2024 test.

| Split | Horizon | Rows | Naive MAE | Frozen model MAE | Frozen minus naive | Tuned model MAE | Tuned minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1 | 1506 | 0.000732 | 0.000722 | −0.000010 | 0.000720 | −0.000013 |
| Validation | 2 | 1506 | 0.001059 | 0.001029 | −0.000030 | 0.001022 | −0.000037 |
| Validation | 3 | 1506 | 0.001315 | 0.001260 | −0.000056 | 0.001238 | −0.000077 |
| Validation | 4 | 1506 | 0.001545 | 0.001448 | −0.000097 | 0.001425 | −0.000120 |
| Validation | 5 | 1506 | 0.001749 | 0.001616 | −0.000133 | 0.001573 | −0.000175 |
| Validation | 6 | 1506 | 0.001947 | 0.001777 | −0.000171 | 0.001725 | −0.000222 |
| Validation | 24 | 527 | 0.003926 | 0.003286 | −0.000639 | 0.003079 | −0.000847 |
| Validation | 48 | 527 | 0.004839 | 0.004129 | −0.000710 | 0.003532 | −0.001306 |
| Test 2024 | 1 | 3303 | 0.000693 | 0.000681 | −0.000012 | 0.000677 | −0.000016 |
| Test 2024 | 2 | 3303 | 0.001006 | 0.000972 | −0.000034 | 0.000957 | −0.000049 |
| Test 2024 | 3 | 3303 | 0.001245 | 0.001187 | −0.000058 | 0.001167 | −0.000078 |
| Test 2024 | 4 | 3303 | 0.001446 | 0.001369 | −0.000077 | 0.001335 | −0.000111 |
| Test 2024 | 5 | 3303 | 0.001617 | 0.001508 | −0.000108 | 0.001467 | −0.000149 |
| Test 2024 | 6 | 3303 | 0.001766 | 0.001641 | −0.000124 | 0.001590 | −0.000175 |
| Test 2024 | 24 | 1188 | 0.003157 | 0.002869 | −0.000288 | 0.002621 | −0.000536 |
| Test 2024 | 48 | 1188 | 0.003090 | 0.002687 | −0.000403 | 0.002416 | −0.000674 |

## Current seasonal channel, 2026-11-25

The table above is the 23 November 61-feature increment run. The operative channel is the past-only causal rerun and the closed phase-2 mini plan, `tools/retsu_phase1/MINI_WORK_PLAN.md`. Short champion `lr3e-06_full_encoder_linear`, epoch 123. Long champion `lr3e-05_full_encoder_linear`, epoch 40. Both use the full actor encoder and a linear head.

Validation is H2 2023. Mean MAE of the seasonal increment is 0.00128259 on 1506 short rows and 0.00315358 on 527 long rows. The single 2024 predict is 0.00121341 on 3303 short rows and 0.00251728 on 1188 long rows. Both families beat the zero-increment naive on every horizon of both splits. The earlier tuned causal run, with all columns, remains lower on 2024 at 1–6 h and at 48 h.

Satoshi owns the trading strategy. It already covers ideal predictions, a noise sweep, and this seasonal channel. Retsu does not design or retune that strategy in this plan. `Prediction_h_*` and `Prediction_d_*` stay unwritten.

## Next options, 2026-11-25

Option 1 and option 2 are finished. The option 3 ranking is finished, and the horizon-6 selection of USDCHF, USDJPY and NZDUSD is finished. The lock is `tools/retsu_phase1/OPTION3_SELECT_PLAN.md`. EURUSD stays the measured reference. Option 4 is finished. The lock is `tools/retsu_phase1/OPTION4_PLAN.md`. The own-mask horizon test is finished. The lock is `tools/retsu_phase1/IMPROVE_OWNMASK_PLAN.md`. Horizon 2 was not opened. The same-segment rule stays: a horizon is admitted on its own mask only when the train pool has at least 1575 rows and H2 2023 has at least 200. A count on the saved causal seasonal, without training and without refitting STL, gives:

| Horizon | Train rows | H2 2023 rows | 2024 rows | Admitted alone |
|---:|---:|---:|---:|:---|
| 12 | 22647 | 1362 | 3009 | yes |
| 24 | 18074 | 1074 | 2397 | yes |
| 36 | 13514 | 794 | 1791 | yes |
| 48 | 8970 | 527 | 1194 | yes |

12 h and 36 h each kept their own mask. They were not reduced to the 527 rows of the 48 h joint head. The target stayed the seasonal increment. The strategy was not changed.



1. Predict 12 h and 36 h. Done. Locked in `tools/retsu_phase1/H12_H36_PLAN.md`. Each horizon kept its own mask. The model is the phase-2 DoubleTCN, seed 7, full actor encoder, linear head, 164 columns. Encoder learning rate 3e-6 at 12 h and 3e-5 at 36 h. Head learning rate 3e-4. Train rows are 20611 and 12270 after dropping the expanding-z warmup. H2 2023 kept 1362 and 794 rows. 2024 kept 3009 and 1791 rows. One predict per horizon after both champions were restored. The log has two `HOLDOUT_2024` lines and one `H12_H36_DONE`.

| Split | Horizon | Rows | Model MAE | Naive MAE | Model minus naive |
|---|---:|---:|---:|---:|---:|
| Validation H2 2023 | 12 | 1362 | 0.00237325 | 0.00290091 | −0.00052765 |
| Validation H2 2023 | 36 | 794 | 0.00287121 | 0.00496982 | −0.00209861 |
| Test 2024 | 12 | 3009 | 0.00213015 | 0.00251019 | −0.00038005 |
| Test 2024 | 36 | 1791 | 0.00229506 | 0.00334251 | −0.00104745 |

The 12 h champion is epoch 151, stopped at epoch 231, early-stopping wait 80/80, four learning-rate reductions, both rates at 4.8e-7. Train MAE 0.00247659. The 36 h champion is epoch 62, stopped at epoch 179, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00274291. Train MAE is the pooled z-space L1 times the mean target standard deviation. Validation and test MAE are the seasonal increment in price units. The naive is a zero increment. Both horizons beat that naive on both splits.

2. Search the modular encoder. Done. Locked in `tools/retsu_phase1/OPTION2_PLAN.md`. The live extractor builds `tcn` and `pointwise` only, so LSTM, TFT and transformer were not in this search. DEAP ran on horizon 6. Twenty trainings finished, under the cap of 24. Fitness was naive MAE minus model MAE on the inner cut `[2023-01-01, 2023-07-01)`, 1707 rows. H2 2023 and 2024 stayed out of that choice. The winner among every evaluated genome is genes `[0, 0, 0, 1, 1, 2, 1, 1]`: one pointwise core block, kernel forced to 1, dilation base 1, GELU, actor dropout 0.1, encoder learning rate 3e-5, and pointwise branches. Its inner-cut champion is epoch 46, MAE 0.00211578 against naive 0.00240421. That genome was refit on horizon 6 at encoder learning rate 3e-5 and transferred once to horizon 24 on the alone mask, with the encoder learning rate forced to 3e-5. The head stayed at 3e-4. The log has two `HOLDOUT_2024` lines and one `OPTION2_DONE`. The logged final learning rates are the reduced ones.

The inner row is the search score. The other rows are the refit. 2024 was predicted once per horizon after both refits existed.

| Split | Horizon | Rows | Model MAE | Naive MAE | Model minus naive |
|---|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 6 | 1707 | 0.00211578 | 0.00240421 | −0.00028844 |
| Validation H2 2023 | 6 | 1506 | 0.00170825 | 0.00194733 | −0.00023908 |
| Validation H2 2023 | 24 | 1074 | 0.00283684 | 0.00423919 | −0.00140235 |
| Test 2024 | 6 | 3303 | 0.00162058 | 0.00176566 | −0.00014508 |
| Test 2024 | 24 | 2397 | 0.00255174 | 0.00333405 | −0.00078231 |

The 6 h refit champion is epoch 12, stopped at epoch 179, early-stopping wait 80/80, four learning-rate reductions, both rates at 4.8e-7. Train MAE 0.00199191 on 22667 rows. The 24 h champion is epoch 35, stopped at epoch 179, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00279693 on 16434 rows. Both runs unfroze 24074 parameters. Train MAE is the pooled z-space L1 times the mean target standard deviation. Validation and test MAE are the seasonal increment in price units. The naive is a zero increment. Both horizons beat that naive on both splits. On 2024 the edges are about 1.45 pips at 6 h and 7.82 pips at 24 h, with 1 pip equal to 0.0001.

On the same 1506 rows, the phase-2 6 h champion was 0.00172839. This refit is lower. On the same 3303 rows of 2024, the phase-2 6 h predict was 0.00161767. This predict is 0.00162058. The 24 h rows here are the alone mask. The joint 24 h and 48 h head used 527 and 1188 rows.
3. Rank the G10 hourly portfolio. Done. Locked in `tools/retsu_phase1/OPTION3_PLAN.md` before the first score. The ten 1 h closes were cut to the EURUSD session and to bars before 2023-07-01. The STL is the frozen `stl.close` configuration, period 48, seasonal 13, robust false, history 384, sixteen train origins. Seasonal strength is `max(0, 1 − var(resid) / var(seasonal + resid))`. Trend strength uses the trend in that same ratio. Noise share is `var(resid) / var(seasonal + trend + resid)`. EURUSD is the reference. Another pair is admitted when its seasonal strength is at least 0.302546 and its noise share is at most 0.079733. H2 2023 and 2024 were not read. No model was trained.

| Asset | Train rows | Seasonal strength | Trend strength | Noise share | Role |
|---|---:|---:|---:|---:|---|
| USDCHF | 28043 | 0.338809 | 0.932106 | 0.064729 | admitted |
| USDJPY | 28047 | 0.315747 | 0.917194 | 0.078464 | admitted |
| NZDUSD | 28049 | 0.304852 | 0.950750 | 0.047751 | admitted |
| EURUSD | 28050 | 0.302546 | 0.916356 | 0.079733 | reference |
| GBPUSD | 28037 | 0.302460 | 0.887808 | 0.105165 | below the bar |
| GBPJPY | 28044 | 0.287197 | 0.911956 | 0.084248 | below the bar |
| AUDUSD | 28045 | 0.280427 | 0.932090 | 0.065042 | below the bar |
| EURGBP | 28048 | 0.266858 | 0.861401 | 0.130055 | below the bar |
| EURJPY | 28050 | 0.265141 | 0.918525 | 0.077423 | below the bar |
| USDCAD | 24263 | 0.260559 | 0.908191 | 0.086553 | below the bar |

USDCAD has fewer session rows than the other nine. The three admitted names then had their own feature selection. That run is finished. It was locked in `tools/retsu_phase1/OPTION3_SELECT_PLAN.md` before the first training step. EURUSD stays the measured reference. The columns are the seven shared families, 114 in all: technical, statistical, wavelet, emd, fracdiff, hilbert and multitaper. Learned and sota columns stayed out. The target is the 6 h seasonal increment of each pair's own close. The preparatory encoder stayed at seed 7 and the head was linear. `two_pass_greedy` zeroed whole families on that frozen model. The score was naive MAE minus model MAE on `[2023-01-01, 2023-07-01)`, 301 rows. The bound was 15 evaluations. USDCHF used 11, USDJPY 10 and NZDUSD 9. Each finished `TWO_PASSES_COMPLETE`.

USDCHF kept technical, statistical and fracdiff, 79 columns. USDJPY kept those three plus multitaper, 88 columns. NZDUSD kept technical, wavelet, emd, fracdiff and multitaper, 87 columns. Hilbert left all three. The refit unfroze the full actor encoder at learning rate 3e-6. The head stayed at 3e-4. Early stopping used H2 2023. The log has three `HOLDOUT_2024` lines and one `OPTION3_SELECT_DONE`. 2024 was predicted once per pair after the three refits existed. The logged final learning rates are the reduced ones. USDJPY stays in price units. One pip is 0.0001 for USDCHF and NZDUSD, and 0.01 for USDJPY.

The inner row is the frozen selection score. The other rows are the refit. The H2 2023 naive is the zero increment on those same 946 rows, taken from the labels.

| Asset | Split | Horizon | Rows | Model MAE | Naive MAE | Model minus naive |
|---|---|---:|---:|---:|---:|---:|
| USDCHF | Inner train [2023-01-01, 2023-07-01) | 6 | 301 | 0.00153049 | 0.00161566 | −0.00008517 |
| USDCHF | Validation H2 2023 | 6 | 946 | 0.00097756 | 0.00113555 | −0.00015799 |
| USDCHF | Test 2024 | 6 | 2167 | 0.00102016 | 0.00110822 | −0.00008806 |
| USDJPY | Inner train [2023-01-01, 2023-07-01) | 6 | 301 | 0.31761750 | 0.31978595 | −0.00216846 |
| USDJPY | Validation H2 2023 | 6 | 946 | 0.20526601 | 0.22485038 | −0.01958437 |
| USDJPY | Test 2024 | 6 | 2145 | 0.25482445 | 0.27700400 | −0.02217955 |
| NZDUSD | Inner train [2023-01-01, 2023-07-01) | 6 | 301 | 0.00159788 | 0.00169853 | −0.00010065 |
| NZDUSD | Validation H2 2023 | 6 | 946 | 0.00105060 | 0.00117674 | −0.00012614 |
| NZDUSD | Test 2024 | 6 | 2158 | 0.00089793 | 0.00098759 | −0.00008965 |

The USDCHF refit champion is epoch 1654, stopped at epoch 1734, early-stopping wait 80/80, four learning-rate reductions, both rates at 4.8e-7. Train MAE 0.00102971 on 14684 rows. It unfroze 7234 parameters. The USDJPY champion is epoch 107, stopped at epoch 187, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.14759650 on 14666 rows and 8242 unfrozen parameters. The NZDUSD champion is epoch 113, stopped at epoch 193, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00110052 on 14674 rows and 9170 unfrozen parameters. Train MAE is the pooled z-space L1 times the mean target standard deviation. Validation and test MAE are the seasonal increment in price units. The naive is a zero increment. All three beat that naive on the selection cut, on H2 2023, and on the single 2024 predict. On 2024 the edges are about 0.88 pips for USDCHF, 2.22 pips for USDJPY, and 0.90 pips for NZDUSD.

The preparatory heads were fit before 2022-07-01 and stopped at epochs 240, 179 and 227. Their champions are epochs 160, 14 and 147. Those weights served the mask. The refit is the model in the table above.

4. Predict the trend, add it to the predicted seasonal, and compare that sum with the naive of the denoised price, trend plus seasonal. Done. Locked in `tools/retsu_phase1/OPTION4_PLAN.md` before the first training step. Four EURUSD trend-increment jobs used the columns, horizons and encoder learning rates of the existing seasonal champions: short 1–6 h at 3e-6 on `recipe_c1c386eb49593197`, long 24 h and 48 h at 3e-5 on `recipe_b26b8532fd6e03c3`, 12 h at 3e-6 and 36 h at 3e-5 on `recipe_cb69e8f60044af7f`. The head stayed linear at 3e-4. Early stopping used the H2 2023 trend-increment MAE. The sum was scored once after those four champions existed, on H2 2023 and once on 2024. The 2024 seasonal component matched the stored seasonal holdout. The log has 20 `SCORE` lines, four `JOB_DONE` lines and one `OPTION4_DONE`. The logged final learning rates are the reduced ones. USDCHF, USDJPY and NZDUSD were not retrained. The strategy was not changed.

The trend row is the increment `trend(t+h) − trend(t)`. Its naive is a zero trend increment. The sum row is the predicted trend increment plus the predicted seasonal increment. Its naive is a zero increment of `trend + seasonal`. Both MAEs are in EURUSD price units. One pip is 0.0001.

| Split | Horizon | Rows | Trend model MAE | Trend naive MAE | Trend minus naive | Sum model MAE | Sum naive MAE | Sum minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation H2 2023 | 1 | 1506 | 0.00012086 | 0.00019238 | −0.00007153 | 0.00070831 | 0.00070563 | +0.00000268 |
| Validation H2 2023 | 2 | 1506 | 0.00021677 | 0.00036721 | −0.00015044 | 0.00101646 | 0.00101330 | +0.00000316 |
| Validation H2 2023 | 3 | 1506 | 0.00030587 | 0.00053543 | −0.00022955 | 0.00124329 | 0.00123559 | +0.00000769 |
| Validation H2 2023 | 4 | 1506 | 0.00039285 | 0.00069787 | −0.00030502 | 0.00143600 | 0.00142973 | +0.00000627 |
| Validation H2 2023 | 5 | 1506 | 0.00047803 | 0.00085828 | −0.00038025 | 0.00160903 | 0.00160415 | +0.00000487 |
| Validation H2 2023 | 6 | 1506 | 0.00056272 | 0.00101774 | −0.00045502 | 0.00178138 | 0.00177998 | +0.00000140 |
| Validation H2 2023 | 12 | 1362 | 0.00105884 | 0.00190259 | −0.00084375 | 0.00270348 | 0.00260934 | +0.00009414 |
| Validation H2 2023 | 24 | 527 | 0.00206802 | 0.00351572 | −0.00144770 | 0.00370286 | 0.00353777 | +0.00016508 |
| Validation H2 2023 | 36 | 794 | 0.00322621 | 0.00480497 | −0.00157876 | 0.00453486 | 0.00445262 | +0.00008223 |
| Validation H2 2023 | 48 | 527 | 0.00419912 | 0.00572407 | −0.00152495 | 0.00484129 | 0.00488834 | −0.00004706 |
| Test 2024 | 1 | 3303 | 0.00011414 | 0.00016776 | −0.00005362 | 0.00066911 | 0.00066602 | +0.00000310 |
| Test 2024 | 2 | 3303 | 0.00020782 | 0.00031768 | −0.00010986 | 0.00095393 | 0.00094386 | +0.00001006 |
| Test 2024 | 3 | 3303 | 0.00029416 | 0.00046507 | −0.00017091 | 0.00116462 | 0.00115218 | +0.00001243 |
| Test 2024 | 4 | 3303 | 0.00037697 | 0.00060899 | −0.00023202 | 0.00134015 | 0.00132822 | +0.00001193 |
| Test 2024 | 5 | 3303 | 0.00045336 | 0.00074737 | −0.00029401 | 0.00149614 | 0.00147538 | +0.00002076 |
| Test 2024 | 6 | 3303 | 0.00052444 | 0.00088330 | −0.00035886 | 0.00162696 | 0.00160449 | +0.00002248 |
| Test 2024 | 12 | 3009 | 0.00088672 | 0.00164400 | −0.00075728 | 0.00234704 | 0.00228517 | +0.00006187 |
| Test 2024 | 24 | 1188 | 0.00189474 | 0.00271213 | −0.00081739 | 0.00360514 | 0.00354039 | +0.00006475 |
| Test 2024 | 36 | 1791 | 0.00306477 | 0.00415974 | −0.00109497 | 0.00426297 | 0.00412951 | +0.00013347 |
| Test 2024 | 48 | 1188 | 0.00451175 | 0.00515190 | −0.00064015 | 0.00474278 | 0.00472483 | +0.00001795 |

The trend increment beats its zero-increment naive on every horizon of both splits. The sum beats the denoised naive only at 48 h on H2 2023, by 0.00004706 on 527 rows. On 2024 the sum is above that naive on every horizon. The gaps are about 0.03, 0.10, 0.12, 0.12, 0.21, 0.22, 0.62, 0.65, 1.33 and 0.18 pips at 1 h, 2 h, 3 h, 4 h, 5 h, 6 h, 12 h, 24 h, 36 h and 48 h. The origin trend plus the forecast seasonal already lost to CLOSE persistence on every 2024 horizon. That result stays as recorded. The 1 h and 2 h seasonal edges are about 0.15 and 0.39 pips, so those two sit near the spread. The existing strategy consumes the seasonal channel. `Prediction_h_*` and `Prediction_d_*` stay unwritten.

The short trend champion is epoch 259, stopped at epoch 339, early-stopping wait 80/80, four learning-rate reductions, both rates at 4.8e-7. Train MAE 0.00039473 on 22667 rows. It unfroze 48642 parameters. The long champion is epoch 17, stopped at epoch 179, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00346285 on 8122 rows and 52850 unfrozen parameters. The 12 h champion is epoch 375, stopped at epoch 455, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00105201 on 20611 rows and 76154 unfrozen parameters. The 36 h champion is epoch 36, stopped at epoch 179, wait 80/80, four reductions, both rates at 4.8e-7. Train MAE 0.00331885 on 12270 rows and 76154 unfrozen parameters. Train MAE is the pooled z-space L1 times the mean target standard deviation. The recorded reduce-on-plateau waits at the stop are 0, 80, 0 and 63. Patience is 20.

5. Improve the seasonal channel one change at a time. Done for this step. Locked in `tools/retsu_phase1/IMPROVE_OWNMASK_PLAN.md` before the training. Horizon 1 was trained on its own same-segment mask, 24417 fit rows, which covers the joint champion's 22667. The columns stayed `recipe_c1c386eb49593197`, 118 columns. The encoder was the full actor encoder at 3e-6 and the head was linear at 3e-4. The champion is epoch 127, stopped at epoch 207, early-stopping wait 80/80, four learning-rate reductions, both rates at 4.8e-7, reduce-on-plateau wait 0/20. Train MAE 0.00084099 on 24417 rows. Own-mask validation MAE 0.00070780 on 1628 H2 2023 rows. It unfroze 48642 parameters. The gate uses the joint champion's rows. The required margin was 0.00001. Horizon 1 missed it on both splits, so horizon 2 was not trained. The log has one `JOB_DONE`, one `SCORE`, two `GATE_STOP` lines and one `IMPROVE_OWNMASK_DONE`.

| Split | Horizon | Rows | Model MAE | Naive MAE | Model minus naive | Joint champion MAE | Model minus champion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation H2 2023 | 1 | 1506 | 0.00071696 | 0.00073220 | −0.00001524 | 0.00071702 | −0.00000006 |
| Test 2024 | 1 | 3303 | 0.00067750 | 0.00069289 | −0.00001539 | 0.00067746 | +0.00000004 |

The H2 difference against the joint champion is −5.7e-8. The 2024 difference is +4.6e-8. Both are far inside 0.00001. The operative 1 h forecast stays the joint short champion. Horizons 3–6, a new topology, and the other pairs stay unopened.

6. One forward of the existing short champion on the H2 2023 rows, by clock hour. No training and no 2024. The champion is `lr3e-06_full_encoder_linear`. The target is the seasonal increment. The naive is a zero increment. The forward reproduced the stored H2 MAEs on the same 1506 rows. One pip is 0.0001.

| Split | Horizon | Rows | Model MAE | Naive MAE | Model minus naive | Win rate |
|---|---:|---:|---:|---:|---:|---:|
| Validation H2 2023 | 1 | 1506 | 0.00071702 | 0.00073220 | −0.00001518 | 0.5398 |
| Validation H2 2023 | 2 | 1506 | 0.00101893 | 0.00105915 | −0.00004022 | 0.5445 |
| Validation H2 2023 | 3 | 1506 | 0.00124004 | 0.00131514 | −0.00007509 | 0.5671 |
| Validation H2 2023 | 4 | 1506 | 0.00141696 | 0.00154497 | −0.00012800 | 0.5843 |
| Validation H2 2023 | 5 | 1506 | 0.00157423 | 0.00174869 | −0.00017447 | 0.5777 |
| Validation H2 2023 | 6 | 1506 | 0.00172839 | 0.00194733 | −0.00021894 | 0.5717 |

At 1 h the model MAE by hour runs from 0.00027186 at hour 03, 49 rows, to 0.00162759 at hour 13, 68 rows. The model stays next to the naive at both hours, so that span is the size of the seasonal move. The 1 h model loses to the naive at hours 01, 03, 06, 07, 08, 09, 16 and 18. Replacing the model with the naive on the losing hours of this same cut lowers the 1506-row MAE by 0.00000434 at 1 h, 0.00000580 at 2 h and 0.00000460 at 3 h. From 4 h through 6 h every hour already beats the naive, so the replacement adds nothing. The hours were chosen on the early-stopping cut, and the bound is optimistic. It sits inside 0.00001. An hour model, a calendar retrain and an hour-gated naive stay unopened.

The weekday edges at 1 h, with Monday as 0, are +0.00000403 on Tuesday (340 rows), +0.00001493 on Wednesday (542), +0.00002294 on Thursday (552) and +0.00001035 on Friday (72). Friday's naive MAE is 0.00040682. The weekday is not a training target.

The parent manifest has 9 `cal` columns and 6 `cdl` columns. The sealed 118 dropped both. Learned and sota columns are absent from the 164. The stored CNN and LSTM embeddings were scaled and fit on every timestamp before 2024-01-01, and their training windows are spread across that span, so the inner cut sits inside the fit. The HMM was fit on a stride of the full series, including 2024. The pair-spread hedge beta was fit on every timestamp before 2024-01-01. Those inputs stay out. The intrabar family is the 5-minute path of an hour that has already closed. That probe is locked in `tools/retsu_phase1/INTRABAR_PROBE_PLAN.md` before its score.

The probe finished without a MAE. The lock is commit `7d51eccf` and the path fix is `cc93d97a`. Fit rows before 2023-01-01 are 22580, and every one has an intrabar value at `ts − 1 h`. That set contains the joint 20960. The inner score set is 1837 rows and contains the joint 1707. Of those 1837, 393 have no parquet row at `ts − 1 h`. The 5-minute source has 2445 hours in the first half of 2023 and 3102 in the first half of 2022. Every present hour has at least 8 bars, so the holes are missing hours. 343 of the 393 have a parquet timestamp equal to `ts`. That row is the hour opening at the decision, and it was not used. No ridge was fit. `passed` is false. The log line is `COVERAGE_GAP missing 393`. The family stays out. The operative forecast stays the joint short champion.

7. The next measurement extends the causal window. The operative slots are the 13 row offsets −24, −22, …, 0. The STL period is 48, so the probe asks whether offsets −48, −46, …, 0, on the same 118 columns, lower the 1 h seasonal-increment MAE. It is locked in `tools/retsu_phase1/WINDOW48_PROBE_PLAN.md` before its score. The score cut is the inner train `[2023-01-01, 2023-07-01)`. H2 2023 and 2024 are not scored. There is no encoder training. A joint fit row may be absent only when a new slot is still inside the expanding-z warmup or falls before the first row. The score cut may not lose an own-mask row.

The probe finished without a MAE. The lock is commit `334047b7`. Own-mask fit rows before 2023-01-01 are 22580 and the inner score set is 1837. The long window keeps all 1837 score rows and 22526 of the 22580 fit rows. The score cut lost 0 own-mask rows. The joint fit lost 51 rows. 24 of those sit on 2016-09-07 and are still inside the expanding-z warmup of `stl.kf.lc.innovation_std`. That column is one NaN run from 2016-01-03 22:00 through 2016-05-11 19:00, 2231 bars, and the lock allows those 24. The other 27 are holes: 1 in 2018, 12 in 2019, 12 in 2020 and 2 in 2021. They are `px.er_2`. That column is NaN on seven bars of the 55770-row parquet: 2016-01-03 22:00, 2016-01-03 23:00, 2018-03-16 08:00, 2019-10-29 23:00, 2020-11-02 23:00, 2021-08-25 20:00 and 2024-08-07 18:00. The two 2016 bars sit inside the warmup run. The 2024 bar is outside the fit and the score. The four bars inside the fit history are reached by the new offsets −48, −46, …, −26. Those 27 decision rows are finite on the operative 13-slot window. The producer fills only `px.er_1` with 1 on a flat bar. `px.er_2` is not filled. No ridge was fit. The rebuild against `windows.npz` was not reached. `passed` is false. The log line is `COVERAGE_GAP lost_score 0 lost_joint_fit 51 holes 27`. The 48-row window stays unanswered. The operative forecast stays the joint short champion `lr3e-06_full_encoder_linear`.

8. The paired measurement asks the same window question without filling `px.er_2`. In `tools/timing_price_pool.py`, `px.er_k` is `|log(C_t / C_{t-k})|` divided by the sum of the absolute one-bar log returns, and a zero path is NaN. At `k = 1` every defined value is 1, and only that column is filled with 1. At `k = 2` the bars 2018-03-16 08:00, 2019-10-29 23:00, 2020-11-02 23:00 and 2021-08-25 20:00 have both one-bar log returns equal to 0, so the ratio is 0/0. The limit is not unique. Filling with 0 or with 1 would be a different column. The probe is locked in `tools/retsu_phase1/WINDOW48_PAIRED_PLAN.md` before its score. Both comparison ridges use the own-mask rows before 2023-01-01 whose 25-slot window is finite. A third short ridge uses every own-mask fit row. The score cut is the inner train `[2023-01-01, 2023-07-01)`, and it keeps every own-mask row. The long window passes only if it beats the paired short ridge and the zero-increment naive by more than 0.00001, and the two short MAEs differ by at most 0.00001. The locked anatomy is long fit 22526, long score 1837, joint fit lost 51, holes 27 and score lost 0. Any other anatomy stops with no MAE. H2 2023 and 2024 are not scored. There is no encoder training.

The probe finished. The lock is commit `decab4cd`. The rebuilt 13-slot window matched `windows.npz` with maximum absolute difference 0. The anatomy matched: long fit 22526, score 1837, joint fit lost 51, holes 27, score lost 0, and 54 own-mask fit rows outside the long window. `px.er_2` was not filled. The target is the 1 h seasonal increment. The naive is a zero increment. The short full ridge was fit on 22580 rows. The paired ridges were fit on 22526 rows. All three are scored on the same 1837 inner-train rows.

| Split | Horizon | Rows | Short full MAE | Short paired MAE | Long MAE | Naive MAE | Long minus short paired | Long minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 1 | 1837 | 0.00094035 | 0.00094066 | 0.00100574 | 0.00090058 | +0.00006508 | +0.00010516 |

The two short MAEs differ by 3.11e-7, inside 0.00001, so the dropped fit rows are not material. The long window sits above the paired short ridge by 0.00006508 and above the naive by 0.00010516. One pip is 0.0001, so those gaps are about 0.65 and 1.05 pips. `passed` is false. The reason is `NO_MARGIN`. The log line is `PROBE_STOP`. The 48-row window does not lower the 1 h seasonal-increment MAE. The operative forecast stays the joint short champion `lr3e-06_full_encoder_linear`.

9. The next measurement is an additive hour median, not another window. On H2 2023 a switch that replaces the losing hours with the zero-increment naive moves the 1 h MAE by 0.00000434, inside 0.00001. That bound is the switch. It is not the ceiling of a signed hour correction. The probe is locked in `tools/retsu_phase1/HOUR_MEDIAN_PLAN.md` before its score. The residual is the 1 h seasonal increment minus the forecast of `lr3e-06_full_encoder_linear`. The median of that residual is taken by UTC hour of `available_at`, only on the 20960 `ok_short` rows before 2023-01-01, and added to the forecast on the 1707 `ok_short` rows of `[2023-01-01, 2023-07-01)`. A score hour with fewer than 30 fit rows stops the probe with no MAE. The champion weights include the score rows. The hour table does not. H2 2023 and 2024 are not scored. There is no training. The correction passes only if it beats the uncorrected forecast and the zero-increment naive by more than 0.00001. A pass does not train an hour model.

The probe finished. The lock is commit `24ad4bf7` and the import path fix is `a507e131`. The fit table uses 20960 `ok_short` rows before 2023-01-01. The score is the 1707 `ok_short` rows of the inner train. Every one of the 24 score hours has at least 635 fit rows, so the floor of 30 did not stop the probe. The target is the 1 h seasonal increment. The naive is a zero increment. The champion weights include the 1707 score rows. The hour table does not.

| Split | Horizon | Fit rows | Score rows | Champion MAE | Hour-median MAE | Naive MAE | Champion minus hour-median | Naive minus hour-median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 1 | 20960 | 1707 | 0.00089400 | 0.00089410 | 0.00092300 | -0.00000010 | +0.00002890 |

The champion-minus-corrected edge is exact -9.926e-8. That is inside 0.00001 and on the worse side of the uncorrected forecast. The naive-minus-corrected edge is +0.00002890. Both edges had to clear 0.00001. `passed` is false. The reason is `NO_MARGIN`. The log line is `PROBE_STOP`. The 24 fit medians run from -0.00007735 at hour 20 to +0.00010285 at hour 07 and are stored in `probe.json`. They do not lower the 1 h MAE. This miss does not train an hour model and does not open horizon 2. The operative forecast stays `lr3e-06_full_encoder_linear`.

10. The next measurement is persistence of the 1 h seasonal increment, not another clock table and not another window. The zero-increment naive is persistence of the seasonal level. The rule is parameter-free. On each of the 1707 `ok_short` rows of `[2023-01-01, 2023-07-01)`, the forecast is the horizon-1 label at `available_at` minus 1 hour when that row exists, is `ok_short`, and is finite. Otherwise the forecast is zero. The causal count, taken before the score, is 1681 lags and 26 fallbacks. Any other count stops the probe with no MAE. No score row is dropped. The champion MAE is the stored inner-cut value 0.0008940028938785372. There is no second forward. The recomputed naive must match 0.0009230030051098853. The rule passes only if it beats that champion and the zero-increment naive by more than 0.00001. The probe is locked in `tools/retsu_phase1/LAG_INCREMENT_PLAN.md` before its score. H2 2023 and 2024 are not scored. There is no training. A pass does not replace the champion.

The probe finished. The lock is commit `a11d57be`. The anatomy matched: 1681 lags and 26 fallbacks on 1707 rows. The target is the 1 h seasonal increment. The naive is a zero increment. The rule has no fitted parameter. The 26 rows without a prior admitted hour keep a zero forecast and stay in the score. The champion figure is the stored inner-cut MAE. There was no second forward.

| Split | Horizon | Rows | Lag rows | Fallback | Rule MAE | Champion MAE | Naive MAE | Rule minus champion | Rule minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 1 | 1707 | 1681 | 26 | 0.00133873 | 0.00089400 | 0.00092300 | +0.00044472 | +0.00041572 |

The rule sits above the zero-increment naive by 0.00041572 and above the stored champion by 0.00044472. One pip is 0.0001, so those gaps are about 4.16 and 4.45 pips. The log edges are -0.00041572 and -0.00044472. `passed` is false. The reason is `NO_MARGIN`. The log line is `PROBE_STOP`. The last admitted increment is a worse 1 h forecast than a zero increment. The naive stays the zero increment. This miss does not replace the champion and does not open horizon 2. The operative forecast stays `lr3e-06_full_encoder_linear`.

11. The next measurement is one MAE coefficient on that lag, not the fixed coefficient 1. The fixed rule sits 0.00041572 above the zero-increment naive. The coefficient is the weighted median of `y/x` with weights `|x|`, fit only on the 20636 `ok_short` rows before 2023-01-01 that have a prior admitted hour. There is no intercept. Score rows do not enter the coefficient. On the 1707 inner-train rows the forecast is that coefficient times the prior increment, or zero when the prior hour is absent. The locked anatomy is fit lag 20636, fit fallback 324, score lag 1681 and score fallback 26. None of those lags is an increment of exactly zero. Any other count stops the probe with no MAE. The champion MAE stays the stored 0.0008940028938785372. There is no second forward. The recomputed naive must match 0.0009230030051098853. The coefficient passes only if it beats that champion and the zero-increment naive by more than 0.00001. The probe is locked in `tools/retsu_phase1/LAG_SCALE_PLAN.md` before its score. H2 2023 and 2024 are not scored. There is no training. A pass does not replace the champion.

The probe finished. The lock is commit `1873d969`. The anatomy matched: fit lag 20636, fit fallback 324, score lag 1681, score fallback 26. The coefficient is -0.02168731. The target is the 1 h seasonal increment. The naive is a zero increment. There was no second forward.

| Split | Horizon | Fit lag rows | Score rows | Lag rows | Fallback | Coefficient | Rule MAE | Champion MAE | Naive MAE | Rule minus champion | Rule minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 1 | 20636 | 1707 | 1681 | 26 | -0.02168731 | 0.00092402 | 0.00089400 | 0.00092300 | +0.00003001 | +0.00000101 |

The edge versus the zero-increment naive is exact -1.0137e-6. That is inside 0.00001 and on the worse side of a zero forecast. The edge versus the stored champion is -0.00003001, about 0.30 pip. One pip is 0.0001. `passed` is false. The reason is `NO_MARGIN`. The log line is `PROBE_STOP`. A fitted scale of the last increment does not lower the 1 h MAE. The naive stays the zero increment. This miss does not replace the champion and does not open horizon 2. The operative forecast stays `lr3e-06_full_encoder_linear`.

12. The next measurement is one MAE coefficient on the champion residual, not on the raw increment. That raw coefficient is -0.02168731 and misses the zero-increment naive by 1.0137e-6. The residual is the 1 h seasonal increment minus the forecast of `lr3e-06_full_encoder_linear`. The coefficient is the weighted median of `e_t / e_{t-1h}` with weights `|e_{t-1h}|`, fit only on the `ok_short` rows before 2023-01-01 whose prior admitted hour has a nonzero residual. There is no intercept. Score rows do not enter the coefficient. On the 1707 inner-train rows the forecast is the champion plus that coefficient times the prior residual, or the uncorrected champion when the prior hour is absent. The locked join is fit lag 20636, fit fallback 324, score lag 1681 and score fallback 26. Any other join stops the probe with no MAE. Fewer than 30 identifying fit residuals stops with no MAE. The forward must reproduce the stored champion MAE 0.0008940028938785372 within 0.000001, and the recomputed naive must match 0.0009230030051098853. The correction passes only if it beats the same-forward champion and the zero-increment naive by more than 0.00001. The champion weights include the score rows. The coefficient does not. The probe is locked in `tools/retsu_phase1/RESID_SCALE_PLAN.md` before its score. H2 2023 and 2024 are not scored. There is no training. A pass does not replace the champion.

The probe finished. The lock is commit `803b00d6`. The join matched: fit lag 20636, fit fallback 324, score lag 1681, score fallback 26. All 20636 fit residuals were nonzero. The coefficient is -0.02253940. The same forward reproduced the stored champion MAE with difference 0. The target is the 1 h seasonal increment. The naive is a zero increment.

| Split | Horizon | Fit residuals | Score rows | Lag rows | Fallback | Coefficient | Corrected MAE | Champion MAE | Naive MAE | Corrected minus champion | Corrected minus naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inner train [2023-01-01, 2023-07-01) | 1 | 20636 | 1707 | 1681 | 26 | -0.02253940 | 0.00089467 | 0.00089400 | 0.00092300 | +0.00000067 | -0.00002833 |

The edge versus the champion is exact -6.718e-7. That is inside 0.00001 and on the worse side of the uncorrected forecast. The edge versus the zero-increment naive is +0.00002833, which is the champion's existing edge reduced by that 6.718e-7. One pip is 0.0001. `passed` is false. The reason is `NO_MARGIN`. The log line is `PROBE_STOP`. A fitted scale of the lagged residual does not lower the 1 h MAE. This miss does not train an error model and does not open horizon 2. The operative forecast stays `lr3e-06_full_encoder_linear`.

The 2026-12-03 checkpoint is `docs/handoffs/RETSU_PHASE1_MASTER_CHECKPOINT_2026_12_03.md`. The tables above stay as measured.
