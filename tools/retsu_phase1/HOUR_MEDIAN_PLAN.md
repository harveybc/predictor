# Sonda de la mediana por hora — EURUSD, incremento estacional de 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se reentrena el campeón. No se mira H2 2023 ni 2024. No se rellenan huecos. No se borran las sondas anteriores ni sus marcas de terminada.

La ventana de 48 filas no baja el MAE. El cambio de esta sonda es otro. El campeón corto ya vio, en un avance sobre H2 2023, que reemplazar las horas perdedoras por el naive de incremento cero mueve el MAE en menos de 0.00001. Ese techo es el de un interruptor. Esta sonda pregunta el techo de una corrección aditiva: la mediana del residuo por hora del reloj.

El residuo es el incremento estacional de 1 h menos el pronóstico del campeón `lr3e-06_full_encoder_linear`, en unidades de precio. La mediana se estima solo en las filas `ok_short` anteriores a 2023-01-01. Se suma al pronóstico de las filas `ok_short` de `[2023-01-01, 2023-07-01)`. La hora es la hora UTC de `available_at`. La mediana es la de NumPy: con un número par de residuos, el promedio de los dos centrales. Una hora del corte de puntuación sin al menos 30 filas de ajuste detiene la sonda sin MAE.

Los pesos del campeón incluyen ese corte. La tabla de medianas no lo incluye. La comparación es el mismo pronóstico, con la tabla y sin ella, en las mismas 1707 filas. No es un MAE nuevo del campeón fuera de muestra. Pasa solo si la corrección baja ese pronóstico en más de 0.00001 y también baja el naive de incremento cero en más de 0.00001. Pasar no entrena un modelo por hora. Hay un solo avance, el de esas filas, y ningún paso de optimizador.

```hour-median
{
  "schema": "retsu_hour_median.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. additive UTC-hour median of the horizon-1 residual of lr3e-06_full_encoder_linear. medians fit on ok_short rows before 2023-01-01. score ok_short rows on [2023-01-01, 2023-07-01). pass only if the correction beats the uncorrected champion and the zero-increment naive by more than 1e-5. H2 2023 and 2024 are not scored. no training.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "min_hour_rows": 30,
  "model": "hour_median",
  "champion": "lr3e-06_full_encoder_linear",
  "champion_path": "/var/tmp/retsu-phase1-causal-p2/step4/short/lr3e-06_full_encoder_linear/champion.pt",
  "champion_best_epoch": 123,
  "champion_unfrozen": 48642,
  "champion_head": "linear",
  "champion_scope": "full_encoder",
  "champion_declared_encoder_lr": 3e-06,
  "recipe_identity": "recipe_c1c386eb49593197",
  "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
  "model_config": "/var/tmp/sac399-series/model/61/bundle/MODEL_CONFIG.json",
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "out_dir": "/var/tmp/retsu-phase1-hour-median",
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
    "/var/tmp/retsu-phase1-window48-paired"
  ],
  "expected_fit": 20960,
  "expected_score": 1707,
  "expected_refit": 22667,
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
