# Sonda de un coeficiente sobre el incremento anterior — EURUSD, 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No hay segundo avance del campeón. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se rellenan huecos. No se borran las sondas anteriores ni sus marcas de terminada.

El incremento anterior con coeficiente 1 sube el MAE. Esta sonda no repite ese coeficiente. El cambio es uno. Estima el número que minimiza el MAE del pronóstico `b` por el incremento de la hora anterior, solo en las filas `ok_short` anteriores a 2023-01-01 que tienen ese rezago. No hay intercepto. El corte de puntuación no entra en `b`.

`b` es la mediana ponderada de los cocientes `y/x`, con peso `|x|`. Se ordenan los cocientes de menor a mayor. Se recorre el peso acumulado. Si ese peso cae exactamente en la mitad del peso total, `b` es el promedio de ese cociente y el siguiente. Si no, `b` es el cociente en el que el peso acumulado alcanza la mitad por primera vez. Un cero en un rezago, o un conteo distinto del candado, detiene la sonda sin MAE.

En las 1707 filas `ok_short` de `[2023-01-01, 2023-07-01)` el pronóstico es `b` por la etiqueta de horizonte 1 de la hora anterior, si esa fila existe, es `ok_short` y es finita. Si no, el pronóstico es cero. Esas 26 filas se quedan en la puntuación. El conteo causal, medido antes de esta puntuación, es 20636 rezagos de ajuste y 324 sin rezago, y 1681 rezagos de puntuación y 26 sin rezago. Ninguno de esos rezagos es un incremento exactamente cero.

El MAE del campeón es el ya guardado, 0.0008940028938785372, sobre estas mismas 1707 filas. Esos pesos vieron el corte. No se repite el avance. El naive se recalcula y tiene que coincidir con 0.0009230030051098853. Pasa solo si `b` baja ese campeón en más de 0.00001 y también baja el naive de incremento cero en más de 0.00001. Pasar no sustituye al campeón. H2 2023 y 2024 no se puntúan.

```lag-scale
{
  "schema": "retsu_lag_scale.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. one MAE coefficient on the lag-1 seasonal increment, the weighted median of y/x with weights abs(x), fit on ok_short rows before 2023-01-01. no intercept. score ok_short rows on [2023-01-01, 2023-07-01). a row with no prior admitted hour keeps a zero forecast and stays in the score. pass only if the rule beats the stored champion and the zero-increment naive by more than 1e-5. H2 2023 and 2024 are not scored. no training and no second champion forward.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "model": "lag_scale",
  "hour_ns": 3600000000000,
  "champion": "lr3e-06_full_encoder_linear",
  "champion_mae_locked": 0.0008940028938785372,
  "naive_mae_locked": 0.0009230030051098853,
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "out_dir": "/var/tmp/retsu-phase1-lag-scale",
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
    "/var/tmp/retsu-phase1-lag-increment"
  ],
  "expected_fit": 20960,
  "expected_fit_lag": 20636,
  "expected_fit_fallback": 324,
  "expected_score": 1707,
  "expected_refit": 22667,
  "expected_lag": 1681,
  "expected_fallback": 26,
  "expected_identifying": 20636,
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
