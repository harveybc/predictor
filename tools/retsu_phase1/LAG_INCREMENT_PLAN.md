# Sonda del incremento de la hora anterior — EURUSD, 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No hay segundo avance del campeón. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se rellenan huecos. No se borran las sondas anteriores ni sus marcas de terminada.

La mediana aditiva por hora no baja el MAE. La ventana de 48 filas tampoco. El naive vigente es incremento cero: persistencia del nivel estacional. Esta sonda cambia una sola cosa. Pregunta si el incremento estacional ya realizado en la hora anterior pronostica el incremento de 1 h mejor que ese naive y mejor que el campeón.

La regla no tiene parámetros. En cada fila `ok_short` de `[2023-01-01, 2023-07-01)` el pronóstico es la etiqueta de horizonte 1 de la fila cuyo `available_at` es exactamente una hora menor, si esa fila existe, es `ok_short` y su etiqueta es finita. Si no, el pronóstico es cero. Las 1707 filas se puntúan. Las 26 sin ese rezago no salen del corte. El conteo causal, medido antes de esta puntuación, es 1681 con rezago y 26 sin él. Otro conteo detiene la sonda sin MAE.

El MAE del campeón es el ya guardado en la sonda de la mediana, 0.0008940028938785372, sobre estas mismas 1707 filas. Esos pesos vieron el corte. No se repite el avance. El naive se recalcula y tiene que coincidir con 0.0009230030051098853. Pasa solo si la regla baja ese campeón en más de 0.00001 y también baja el naive de incremento cero en más de 0.00001. Pasar no sustituye al campeón. H2 2023 y 2024 no se puntúan.

```lag-increment
{
  "schema": "retsu_lag_increment.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. parameter-free lag-1 seasonal increment versus the zero-increment naive and the stored inner-cut champion MAE. score ok_short rows on [2023-01-01, 2023-07-01). a row with no ok_short bar exactly 1 hour earlier keeps a zero forecast and stays in the score. H2 2023 and 2024 are not scored. no training and no second champion forward.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "model": "lag_increment",
  "hour_ns": 3600000000000,
  "champion": "lr3e-06_full_encoder_linear",
  "champion_mae_locked": 0.0008940028938785372,
  "naive_mae_locked": 0.0009230030051098853,
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "out_dir": "/var/tmp/retsu-phase1-lag-increment",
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
    "/var/tmp/retsu-phase1-hour-median"
  ],
  "expected_fit": 20960,
  "expected_score": 1707,
  "expected_refit": 22667,
  "expected_lag": 1681,
  "expected_fallback": 26,
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
