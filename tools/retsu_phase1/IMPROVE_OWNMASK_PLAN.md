# Mejora del canal estacional — máscara propia, 1 h y luego 2 h

Este archivo manda. Se escribe antes del primer entrenamiento y antes de la primera puntuación. No hay grilla. No hay búsqueda de arquitectura ni de columnas. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se reentrenan los campeones ya medidos.

El canal que sigue en pie es el incremento estacional. La cabeza conjunta de 1–6 h minimiza el promedio de los seis errores, y el error absoluto crece con el horizonte, así que 1 h y 2 h pesan menos en el ajuste. Esos dos bordes, unos 0.15 y 0.39 pips en 2024, quedan junto al spread de unos 0.3 pips. Esta corrida pregunta una cosa: un modelo de un solo horizonte, con las mismas columnas y el mismo encoder del campeón corto, entrenado con todas las filas admisibles de ese horizonte, baja el MAE de esas mismas filas.

Cada horizonte usa su propia máscara de la misma sesión. El ajuste incluye toda fila anterior a 2023-07-01 con etiqueta finita y ventana finita. Si esa máscara deja fuera una fila del campeón conjunto, la corrida para: nunca se entrena con menos datos. No se recorta ni se muestrea.

El orden es fijo. Horizonte 1 primero. El campeón se elige por early stopping en H2 2023 de su máscara propia. La puerta usa las mismas 1506 filas de H2 2023 y, si el campeón ya existe, las mismas 3303 de 2024 del campeón corto. Hay que bajar el MAE guardado en más de 0.00001, un décimo de pip. Si 1 h no pasa las dos puertas, 2 h no se entrena. 2024 de 1 h se predice una vez, después de elegir el campeón, y esa cifra solo decide si 2 h se abre. No se abren los horizontes 3–6, ni otra topología, ni otras columnas, ni los otros pares.

```improve-ownmask
{
  "schema": "retsu_improve_ownmask.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "selection": "one change. own-mask single horizon. horizon 1 then horizon 2 only if horizon 1 beats the stored short champion by more than keep_margin on the same H2 2023 rows and on the same 2024 rows. no architecture search and no column search.",
  "budget_trainings_max": 2,
  "horizons_in_order": [1, 2],
  "keep_margin": 1e-5,
  "head": "linear",
  "scope": "full_encoder",
  "encoder_lr": 3e-6,
  "head_lr": 3e-4,
  "weight_decay": 0.004,
  "seed": 7,
  "recipe_identity": "recipe_c1c386eb49593197",
  "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
  "columns": 118,
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "stl_series": "/var/tmp/retsu-phase1/stl_series.npz",
  "base_dataset": "/var/tmp/retsu-phase1/dataset.npz",
  "out_dir": "/var/tmp/retsu-phase1-improve-ownmask",
  "finished_dirs": [
    "/var/tmp/retsu-phase1",
    "/var/tmp/retsu-phase1-causal",
    "/var/tmp/retsu-phase1-causal-p2",
    "/var/tmp/retsu-phase1-h12-h36",
    "/var/tmp/retsu-phase1-option2",
    "/var/tmp/retsu-phase1-option3",
    "/var/tmp/retsu-phase1-option4"
  ],
  "frozen_fit_before": "2022-07-01T00:00:00Z",
  "frozen_es_from": "2022-07-01T00:00:00Z",
  "frozen_es_until": "2023-01-01T00:00:00Z",
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z",
  "monitor_until": "2024-01-01T00:00:00Z",
  "test_from": "2024-01-01T00:00:00Z",
  "joint_rows": {"fit": 22667, "monitor": 1506, "hold": 3303},
  "baselines": {
    "1": {
      "h2_2023": 0.0007170153744549471,
      "test_2024": 0.0006774586143904524
    },
    "2": {
      "h2_2023": 0.0010189258528602771,
      "test_2024": 0.0009671980664538567
    }
  },
  "reduce_lr_grace": 20,
  "reduce_lr_patience": 20,
  "reduce_lr_factor": 0.2,
  "lr_floor": 4.8e-7,
  "es_patience": 80,
  "es_start_epoch": 100,
  "min_delta": 1e-8,
  "max_epochs": 2000,
  "batch": 256
}
```
