# Sonda del camino intradía — EURUSD, incremento estacional de 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No se elige lambda ni horizonte con el resultado. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se reentrenan los campeones ya medidos. No se mira H2 2023 ni 2024.

La pasada por hora del campeón corto ya cerró un modelo por hora, un reentrenamiento de calendario y un naive con compuerta horaria. El tope, cambiando el modelo por el naive en las horas perdedoras del mismo corte de early stopping, queda en 0.00000434 a 1 h, dentro de 0.00001.

Learned CNN, learned LSTM, el HMM y el beta del spread de pares no entran. El escalador y el autoencoder de los embeddings se ajustaron con todo timestamp anterior a 2024-01-01, y las ventanas de entrenamiento se reparten sobre ese tramo, así que el corte interno cae dentro del ajuste. El HMM se ajustó sobre un muestreo de la serie completa, 2024 incluido. El beta del spread se ajustó con todo timestamp anterior a 2024-01-01. Esas familias se quedan fuera.

El único cambio es la familia intradía ya cerrada de la hora. Sale de los retornos de 5 minutos con la etiqueta a la izquierda, que es el inicio de la barra. El timestamp del dataset es `available_at`, una hora después del inicio. La unión es `timestamp_del_parquet + 1 h == ts`. Unir por el mismo timestamp usaría la hora que todavía no cierra, y esta sonda lo rechaza.

Las dos ridge se ajustan solo con filas anteriores a 2023-01-01 y se puntúan solo en `[2023-01-01, 2023-07-01)`. La base aplana las 13 barras de las 118 columnas selladas. La candidata añade las 12 columnas intradía en el orden de abajo. La media y la desviación salen del ajuste, con divisor `n`, y una desviación bajo 1e-12 pasa a 1. El intercepto no lleva penalización. Lambda es 1 y no se busca. Hay que bajar el MAE de la base en más de 0.00001 y también bajar el naive de incremento cero en más de 0.00001, en esas mismas filas. Si falta la intradía en una fila admisible, no se tira la fila y no se puntúa un subconjunto.

```intrabar-probe
{
  "schema": "retsu_intrabar_probe.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. ridge of the sealed 118 columns versus the same ridge plus the 12 causal intrabar columns. fit before 2023-01-01. score on [2023-01-01, 2023-07-01). H2 2023 and 2024 are not scored. no encoder training.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "model": "ridge",
  "ridge_lambda": 1.0,
  "standardize": "fit mean and population std. std below 1e-12 becomes 1. intercept unpenalized.",
  "recipe_identity": "recipe_c1c386eb49593197",
  "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
  "sealed_columns": 118,
  "parent_columns": 164,
  "window_lags": 13,
  "parquet": "/var/tmp/retsu-phase1-intrabar-probe/sota_intrabar_realized.parquet",
  "parquet_source": "/home/harveybc/Documents/GitHub/financial-data/features/trading_asset_features/eurusd/1h/sota_intrabar_realized.parquet",
  "intrabar_columns": [
    "intrabar_count",
    "sota_realized_var",
    "sota_intrabar_mean",
    "sota_intrabar_std",
    "sota_intrabar_skew",
    "sota_intrabar_kurt",
    "sota_intrabar_min",
    "sota_intrabar_max",
    "sota_bipower_var",
    "sota_tripower_quarticity",
    "sota_realized_vol",
    "sota_jump_var_bpv"
  ],
  "alignment": "parquet timestamp is bar start. dataset ts is available_at. join parquet_ns + 3600e9 == ts.",
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "stl_series": "/var/tmp/retsu-phase1/stl_series.npz",
  "base_dataset": "/var/tmp/retsu-phase1/dataset.npz",
  "out_dir": "/var/tmp/retsu-phase1-intrabar-probe",
  "finished_dirs": [
    "/var/tmp/retsu-phase1",
    "/var/tmp/retsu-phase1-causal",
    "/var/tmp/retsu-phase1-causal-p2",
    "/var/tmp/retsu-phase1-h12-h36",
    "/var/tmp/retsu-phase1-option2",
    "/var/tmp/retsu-phase1-option3",
    "/var/tmp/retsu-phase1-option4",
    "/var/tmp/retsu-phase1-improve-ownmask"
  ],
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
