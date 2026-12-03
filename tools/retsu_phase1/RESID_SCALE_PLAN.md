# Sonda de un coeficiente sobre el residuo del campeón — EURUSD, 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se rellenan huecos. No se borran las sondas anteriores ni sus marcas de terminada. No se mira H2 2023 ni 2024.

El coeficiente sobre el incremento crudo es −0.02168731 y no baja el MAE. Esta sonda no lo repite. El cambio es otro. El residuo es el incremento estacional de 1 h menos el pronóstico de `lr3e-06_full_encoder_linear`. Se estima un solo número, el que minimiza el MAE de `residuo_t − b · residuo_{t−1h}`, solo en las filas `ok_short` anteriores a 2023-01-01 cuyo rezago tiene residuo distinto de cero. No hay intercepto. El corte de puntuación no entra en `b`.

`b` es la mediana ponderada de los cocientes `e_t / e_{t−1h}`, con peso `|e_{t−1h}|`. Se ordenan los cocientes de menor a mayor. Si el peso acumulado cae exactamente en la mitad del peso total, `b` es el promedio de ese cociente y el siguiente. Si no, `b` es el cociente en el que el peso acumulado alcanza la mitad por primera vez.

En las 1707 filas el pronóstico es el del campeón más `b` por el residuo de la hora anterior, si esa fila existe y es `ok_short`. Si no, el pronóstico es el del campeón sin corrección. Las 26 filas sin rezago se quedan en la puntuación. El empalme causal, medido antes de esta puntuación, es 20636 rezagos de ajuste y 324 sin rezago, y 1681 rezagos de puntuación y 26 sin rezago. Otro empalme detiene la sonda sin MAE. Menos de 30 residuos de ajuste distintos de cero detiene la sonda sin MAE.

Hay un solo avance, el de esas filas de ajuste y de puntuación. El MAE del campeón en este avance tiene que quedar a lo sumo a 0.000001 del valor guardado 0.0008940028938785372. El naive se recalcula y tiene que coincidir con 0.0009230030051098853. Pasa solo si la corrección baja el campeón de este mismo avance en más de 0.00001 y también baja el naive de incremento cero en más de 0.00001. Los pesos del campeón incluyen el corte. La tabla de `b` no. Pasar no sustituye al campeón y no entrena un modelo del error.

```resid-scale
{
  "schema": "retsu_resid_scale.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. one MAE coefficient on the lag-1 residual of lr3e-06_full_encoder_linear, the weighted median of e_t/e_lag with weights abs(e_lag). fit on ok_short rows before 2023-01-01. no intercept. score ok_short rows on [2023-01-01, 2023-07-01). a row with no prior admitted hour keeps the uncorrected forecast and stays in the score. pass only if the correction beats the same-forward champion and the zero-increment naive by more than 1e-5. H2 2023 and 2024 are not scored. no training.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "min_identifying": 30,
  "champion_mae_tol": 1e-6,
  "model": "resid_scale",
  "hour_ns": 3600000000000,
  "champion": "lr3e-06_full_encoder_linear",
  "champion_path": "/var/tmp/retsu-phase1-causal-p2/step4/short/lr3e-06_full_encoder_linear/champion.pt",
  "champion_best_epoch": 123,
  "champion_unfrozen": 48642,
  "champion_head": "linear",
  "champion_scope": "full_encoder",
  "champion_declared_encoder_lr": 3e-06,
  "champion_mae_locked": 0.0008940028938785372,
  "naive_mae_locked": 0.0009230030051098853,
  "recipe_identity": "recipe_c1c386eb49593197",
  "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
  "model_config": "/var/tmp/sac399-series/model/61/bundle/MODEL_CONFIG.json",
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "out_dir": "/var/tmp/retsu-phase1-resid-scale",
  "batch": 256,
  "finished_dirs": [
    "/var/tmp/retsu-phase1",
    "/var/tmp/retsu-phase1-causal",
    "/var/tmp/retsu-phase1-causal-p2",
    "/var/tmp/retsu-phase1-h12-h36",
    "/var/tmp/retsu-phase1-option2",
    "/var/tmp/retsu-phase1-option3",
    "/var/tmp/retsu-phase1-option4",
    "/var/tmp/retsu-phase1-improve-ownmask",
    "/var/tmp/retsu-phase1-intrabar-probe",
    "/var/tmp/retsu-phase1-window48-probe",
    "/var/tmp/retsu-phase1-window48-paired",
    "/var/tmp/retsu-phase1-hour-median",
    "/var/tmp/retsu-phase1-lag-increment",
    "/var/tmp/retsu-phase1-lag-scale"
  ],
  "expected_fit": 20960,
  "expected_fit_lag": 20636,
  "expected_fit_fallback": 324,
  "expected_score": 1707,
  "expected_refit": 22667,
  "expected_lag": 1681,
  "expected_fallback": 26,
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
