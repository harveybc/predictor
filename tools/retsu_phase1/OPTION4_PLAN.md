# Opción 4 — tendencia más estacional, EURUSD

Este archivo manda. Se escribe antes del primer entrenamiento y antes de la primera puntuación de la suma. No hay búsqueda. No hay grilla de learning rate. No hay selección de columnas. EURUSD es el único activo. USDCHF, USDJPY y NZDUSD no se reentrenan. No se diseña la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL del target. No se vuelve a correr la reconstrucción de CLOSE.

El target de entrenamiento es el incremento de la tendencia ya guardada: `trend(t+h) − trend(t)`. El early stopping mira el MAE de ese incremento en H2 2023. La suma se puntúa una sola vez, cuando los cuatro campeones de tendencia ya existen: incremento de tendencia predicho más incremento estacional predicho, contra el incremento cero del precio denoised, `trend + seasonal`. Esa puntuación se hace en H2 2023 y una vez en 2024. El componente estacional de 2024 tiene que reproducir el holdout ya guardado dentro de la tolerancia. Si no lo reproduce, la corrida falla y no hay `OPTION4_DONE`.

Cada trabajo usa las columnas, los horizontes y el learning rate del encoder del campeón estacional al que se suma. La cabeza es lineal, 3e-4. El encoder actor va completo, semilla 7. Short y long salen de las máscaras `ok_short` y `ok_long` de la fase 2, con el mismo corte que el paso 4. 12 h y 36 h conservan su propia máscara de la misma sesión. Una fila admitida por el campeón estacional tiene que tener incremento de tendencia finito. No se tiran filas para encoger el corte.

```option4
{
  "schema": "retsu_option4.v1",
  "asset": "eurusd",
  "target": "trend_increment",
  "comparison": "predicted_trend_increment_plus_predicted_seasonal_increment_versus_zero_increment_of_trend_plus_seasonal",
  "selection": "no search and no column search and no learning-rate grid. four declared jobs. the champion epoch is the lowest H2 2023 MAE of the trend increment. the sum is scored once after all four champions exist. 2024 is predicted once in that final pass.",
  "budget_trainings": 4,
  "head": "linear",
  "scope": "full_encoder",
  "head_lr": 3e-4,
  "weight_decay": 0.004,
  "seed": 7,
  "seasonal_drift_abs": 1e-5,
  "phase2_dir": "/var/tmp/retsu-phase1-causal-p2",
  "h12_dir": "/var/tmp/retsu-phase1-h12-h36",
  "stl_series": "/var/tmp/retsu-phase1/stl_series.npz",
  "base_dataset": "/var/tmp/retsu-phase1/dataset.npz",
  "out_dir": "/var/tmp/retsu-phase1-option4",
  "finished_dirs": [
    "/var/tmp/retsu-phase1",
    "/var/tmp/retsu-phase1-causal",
    "/var/tmp/retsu-phase1-causal-p2",
    "/var/tmp/retsu-phase1-h12-h36",
    "/var/tmp/retsu-phase1-option2",
    "/var/tmp/retsu-phase1-option3"
  ],
  "frozen_fit_before": "2022-07-01T00:00:00Z",
  "frozen_es_from": "2022-07-01T00:00:00Z",
  "frozen_es_until": "2023-01-01T00:00:00Z",
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z",
  "monitor_until": "2024-01-01T00:00:00Z",
  "test_from": "2024-01-01T00:00:00Z",
  "min_pool": 1575,
  "min_monitor": 200,
  "reduce_lr_grace": 20,
  "reduce_lr_patience": 20,
  "reduce_lr_factor": 0.2,
  "lr_floor": 4.8e-7,
  "es_patience": 80,
  "es_start_epoch": 100,
  "min_delta": 1e-8,
  "max_epochs": 2000,
  "batch": 256,
  "jobs": [
    {
      "name": "short",
      "horizons": [1, 2, 3, 4, 5, 6],
      "encoder_lr": 3e-6,
      "h_ref": 6,
      "recipe_identity": "recipe_c1c386eb49593197",
      "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_short.json",
      "columns": 118,
      "windows": "sealed",
      "mask": "ok_short",
      "y_key": "y_short",
      "seasonal_champion": "/var/tmp/retsu-phase1-causal-p2/step4/short/lr3e-06_full_encoder_linear/champion.pt",
      "seasonal_status": "/var/tmp/retsu-phase1-causal-p2/step4/short/lr3e-06_full_encoder_linear/STATUS.json",
      "seasonal_holdout": "/var/tmp/retsu-phase1-causal-p2/step4/short/holdout_2024.json",
      "rows": {"fit": 22667, "monitor": 1506, "hold": 3303},
      "seasonal_h2_2023": {
        "mae": 0.0012825947637337763,
        "per_horizon": {
          "1": 0.0007170153744549471,
          "2": 0.0010189258528602771,
          "3": 0.0012400447974697778,
          "4": 0.001416963785289842,
          "5": 0.0015742270041876013,
          "6": 0.0017283917681402128
        }
      },
      "seasonal_2024": {
        "mae": 0.0012134069131846633,
        "per_horizon": {
          "1": 0.0006774586143904524,
          "2": 0.0009671980664538567,
          "3": 0.0011776546135241486,
          "4": 0.0013470267467595013,
          "5": 0.0014934336640489202,
          "6": 0.001617669773931101
        }
      }
    },
    {
      "name": "long",
      "horizons": [24, 48],
      "encoder_lr": 3e-5,
      "h_ref": 48,
      "recipe_identity": "recipe_b26b8532fd6e03c3",
      "recipe_path": "/var/tmp/retsu-phase1-causal-p2/step3/mask/RECIPE_long.json",
      "columns": 112,
      "windows": "sealed",
      "mask": "ok_long",
      "y_key": "y_long",
      "seasonal_champion": "/var/tmp/retsu-phase1-causal-p2/step4/long/lr3e-05_full_encoder_linear/champion.pt",
      "seasonal_status": "/var/tmp/retsu-phase1-causal-p2/step4/long/lr3e-05_full_encoder_linear/STATUS.json",
      "seasonal_holdout": "/var/tmp/retsu-phase1-causal-p2/step4/long/holdout_2024.json",
      "rows": {"fit": 8122, "monitor": 527, "hold": 1188},
      "seasonal_h2_2023": {
        "mae": 0.0031535822932242264,
        "per_horizon": {
          "24": 0.0028365397635972014,
          "48": 0.0034706248228512514
        }
      },
      "seasonal_2024": {
        "mae": 0.0025172796686617534,
        "per_horizon": {
          "24": 0.002550876731038754,
          "48": 0.0024836826062847534
        }
      }
    },
    {
      "name": "h12",
      "horizons": [12],
      "encoder_lr": 3e-6,
      "h_ref": 12,
      "recipe_identity": "recipe_cb69e8f60044af7f",
      "recipe_path": "/var/tmp/retsu-phase1-causal-p2/RECIPE.json",
      "columns": 164,
      "windows": "parent",
      "mask": "same_segment",
      "y_key": null,
      "seasonal_champion": "/var/tmp/retsu-phase1-h12-h36/h12/champion.pt",
      "seasonal_status": "/var/tmp/retsu-phase1-h12-h36/h12/STATUS.json",
      "seasonal_holdout": "/var/tmp/retsu-phase1-h12-h36/h12/holdout_2024.json",
      "rows": {"fit": 20611, "monitor": 1362, "hold": 3009},
      "seasonal_h2_2023": {
        "mae": 0.0023732543713205143,
        "per_horizon": {"12": 0.0023732543713205143}
      },
      "seasonal_2024": {
        "mae": 0.002130146158736758,
        "per_horizon": {"12": 0.002130146158736758}
      }
    },
    {
      "name": "h36",
      "horizons": [36],
      "encoder_lr": 3e-5,
      "h_ref": 36,
      "recipe_identity": "recipe_cb69e8f60044af7f",
      "recipe_path": "/var/tmp/retsu-phase1-causal-p2/RECIPE.json",
      "columns": 164,
      "windows": "parent",
      "mask": "same_segment",
      "y_key": null,
      "seasonal_champion": "/var/tmp/retsu-phase1-h12-h36/h36/champion.pt",
      "seasonal_status": "/var/tmp/retsu-phase1-h12-h36/h36/STATUS.json",
      "seasonal_holdout": "/var/tmp/retsu-phase1-h12-h36/h36/holdout_2024.json",
      "rows": {"fit": 12270, "monitor": 794, "hold": 1791},
      "seasonal_h2_2023": {
        "mae": 0.002871205627304517,
        "per_horizon": {"36": 0.002871205627304517}
      },
      "seasonal_2024": {
        "mae": 0.00229505964238758,
        "per_horizon": {"36": 0.00229505964238758}
      }
    }
  ]
}
```
