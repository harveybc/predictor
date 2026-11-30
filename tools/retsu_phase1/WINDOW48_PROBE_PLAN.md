# Sonda de ventana a 48 filas — EURUSD, incremento estacional de 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se reentrenan los campeones. No se mira H2 2023 ni 2024.

La intradía se quedó fuera: 393 de las 1837 filas del corte interno no tienen la hora cerrada. Learned, el HMM y el beta del spread siguen fuera porque su ajuste incluye ese corte.

La ventana que usa el campeón son 13 filas con saltos `[-24, -22, …, 0]` sobre el z expansivo ya guardado. El periodo del STL es 48. Esta sonda pregunta una cosa: alargar esos saltos a `[-48, -46, …, 0]`, 25 filas, con las mismas 118 columnas, baja el MAE del incremento estacional de 1 h.

El z se reconstruye de `causal_features_raw.parquet` con la misma regla: cada fila usa solo filas finitas estrictamente anteriores, varianza con divisor `n`, desviación 0 pasa a 1, y un conteo anterior menor que 2000 queda en NaN. Antes de puntuar, las 13 filas reconstruidas tienen que coincidir con `windows.npz` en las filas que entran a la ridge, con diferencia absoluta máxima de 0.0001. Si no coinciden, la sonda para sin MAE y sin marca de terminada: el rebuild está mal y no es un resultado.

Las dos ridge usan las mismas filas. El ajuste es todo lo admisible anterior a 2023-01-01 cuya ventana de 25 filas es finita. La puntuación es `[2023-01-01, 2023-07-01)`. La base aplana las 13 filas. La candidata aplana las 25. Lambda es 1. Hay que bajar la base en más de 0.00001 y también bajar el naive de incremento cero en más de 0.00001.

El corte de puntuación no puede perder ninguna fila de la máscara propia de 1 h. En el ajuste, una fila del conjunto puede faltar solo si algún salto nuevo cae antes del inicio o si su conteo expansivo todavía no llega a 2000. Cualquier otro hueco para la sonda sin MAE. No se muestrea.

```window48-probe
{
  "schema": "retsu_window48_probe.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. ridge on the sealed 118 columns at row offsets -24,-22,...,0 versus the same columns at -48,-46,...,0. fit before 2023-01-01. score on [2023-01-01, 2023-07-01). H2 2023 and 2024 are not scored. no encoder training.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "model": "ridge",
  "ridge_lambda": 1.0,
  "match_abs_max": 0.0001,
  "min_count": 2000,
  "standardize": "fit mean and population std. std below 1e-12 becomes 1. intercept unpenalized.",
  "recipe_identity": "recipe_c1c386eb49593197",
  "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
  "sealed_columns": 118,
  "parent_columns": 164,
  "short_offsets": [-24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0],
  "long_offsets": [-48, -46, -44, -42, -40, -38, -36, -34, -32, -30, -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0],
  "parquet": "/var/tmp/retsu-phase1-causal-p2/causal_features_raw.parquet",
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "stl_series": "/var/tmp/retsu-phase1/stl_series.npz",
  "base_dataset": "/var/tmp/retsu-phase1/dataset.npz",
  "out_dir": "/var/tmp/retsu-phase1-window48-probe",
  "finished_dirs": [
    "/var/tmp/retsu-phase1",
    "/var/tmp/retsu-phase1-causal",
    "/var/tmp/retsu-phase1-causal-p2",
    "/var/tmp/retsu-phase1-h12-h36",
    "/var/tmp/retsu-phase1-option2",
    "/var/tmp/retsu-phase1-option3",
    "/var/tmp/retsu-phase1-option4",
    "/var/tmp/retsu-phase1-improve-ownmask",
    "/var/tmp/retsu-phase1-intrabar-probe"
  ],
  "expected_joint": {"fit": 20960, "score": 1707},
  "expected_own": {"fit": 22580, "score": 1837},
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
