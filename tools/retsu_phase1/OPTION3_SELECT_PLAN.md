# Opción 3 — selección y entrenamiento de los tres admitidos

Este archivo manda. EURUSD no se reentrena. La opción 4 no se abre. No se diseña la estrategia. No entran columnas learned ni sota. 2024 no se usa para elegir columnas ni para el early stopping.

Los pares son USDCHF, USDJPY y NZDUSD. El target de cada uno es el incremento estacional de su propio cierre a 6 barras de sesión: `seasonal(t+6) − seasonal(t)`, con el STL congelado de `stl.close` (periodo 48, seasonal 13, robust false, historia 384) y el endpoint causal. La sesión es la de EURUSD: disponibilidad martes 09–23, miércoles 00–23, jueves 00–23, viernes 00–09 UTC. El salto de 6 h tiene que ser de reloj, no un cruce de fin de semana.

Las columnas son las siete familias comunes, en este orden: technical, statistical, wavelet, emd, fracdiff, hilbert, multitaper. Cada familia es un bloque. El z es expansivo, solo con el pasado, mínimo 2000 filas. La ventana es la de siempre: 13 observaciones, stride 2.

El entrenamiento preparatorio deja el encoder en la semilla 7, sin descongelar, y entrena solo la cabeza lineal. Ajuste anterior a 2022-07-01. Early stopping en `[2022-07-01, 2023-01-01)`. Esos pesos quedan congelados. `two_pass_greedy` pone en cero el bloque que prueba, sin recortar el tensor. El score es MAE naive menos MAE del modelo en `[2023-01-01, 2023-07-01)`. Mayor es mejor. Tolerancia 0. El empate exacto solo puede borrar. La reinserción tiene que mejorar. Como máximo `1 + 2×7` evaluaciones por par.

Después, un refit por par con las columnas que quedaron. Ahí sí se descongela el encoder actor completo, cabeza lineal, learning rate del encoder 3e-6 y de la cabeza 3e-4. Ajuste anterior a 2023-07-01. Early stopping en H2 2023. 2024 se predice una vez por par, cuando los tres refits existen.

```option3-select
{
  "schema": "retsu_option3_select.v1",
  "assets": ["usdchf", "usdjpy", "nzdusd"],
  "horizon": 6,
  "families": ["technical", "statistical", "wavelet", "emd", "fracdiff", "hilbert", "multitaper"],
  "lake_root": "/home/harveybc/Documents/GitHub/financial-data",
  "series_start": "2016-01-01T00:00:00Z",
  "series_end": "2025-01-01T00:00:00Z",
  "prep_fit_before": "2022-07-01T00:00:00Z",
  "prep_es_from": "2022-07-01T00:00:00Z",
  "prep_es_until": "2023-01-01T00:00:00Z",
  "score_from": "2023-01-01T00:00:00Z",
  "score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z",
  "monitor_until": "2024-01-01T00:00:00Z",
  "holdout_from": "2024-01-01T00:00:00Z",
  "stl": {"period": 48, "seasonal": 13, "robust": false, "history": 384},
  "expanding_z_min_count": 2000,
  "window_observations": 13,
  "window_stride": 2,
  "min_pool": 1575,
  "min_monitor": 200,
  "tolerance": 0.0,
  "remove_on_tie_deletion_only": true,
  "min_features": 1,
  "head_lr": 3e-4,
  "refit_encoder_lr": 3e-6,
  "weight_decay": 0.004,
  "reduce_lr_grace": 20,
  "reduce_lr_patience": 20,
  "reduce_lr_factor": 0.2,
  "lr_floor": 4.8e-7,
  "es_patience": 80,
  "es_start_epoch": 100,
  "min_delta": 1e-8,
  "max_epochs": 2000,
  "batch": 256,
  "seed": 7,
  "out_dir": "/var/tmp/retsu-phase1-option3",
  "finished_dirs": ["/var/tmp/retsu-phase1-causal", "/var/tmp/retsu-phase1-causal-p2", "/var/tmp/retsu-phase1", "/var/tmp/retsu-phase1-h12-h36", "/var/tmp/retsu-phase1-option2"]
}
```
