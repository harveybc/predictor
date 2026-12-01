# Sonda pareada de la ventana de 48 filas — EURUSD, incremento estacional de 1 h

Este archivo manda. Se escribe antes de la primera puntuación. No hay entrenamiento. No hay grilla. No se sella una receta. No se toca la estrategia. No se escriben `Prediction_h_*` ni `Prediction_d_*`. No se recalcula el STL. No se reentrenan los campeones. No se mira H2 2023 ni 2024. No se rellena `px.er_2`. No se borra `/var/tmp/retsu-phase1-window48-probe` ni su marca de terminada.

Esa sonda paró sin MAE. El corte de puntuación conservó las 1837 filas. El ajuste conjunto perdió 51: 24 son calentamiento de `stl.kf.lc.innovation_std` y 27 son huecos de `px.er_2`. No se vuelve a correr.

`px.er_k` es el valor absoluto de `log(C_t / C_{t-k})` dividido por la suma de los valores absolutos de los log-retornos de una barra. Un camino de suma 0 queda en NaN. En `k = 1` el valor definido es siempre 1, y solo esa columna se rellena con 1. En `k = 2` las barras 2018-03-16 08:00, 2019-10-29 23:00, 2020-11-02 23:00 y 2021-08-25 20:00 tienen los dos log-retornos en 0. El cociente es 0/0 y el límite no es único. Rellenar con 0 o con 1 sería otra columna. Esta sonda usa el parquet tal como está.

La pregunta sigue siendo si los saltos `[-48, -46, …, 0]` bajan el MAE de 1 h frente a `[-24, -22, …, 0]`, con las mismas 118 columnas y el mismo z expansivo. Las dos ridge de la comparación usan las filas de la máscara propia anteriores a 2023-01-01 cuya ventana de 25 filas es finita. Una tercera ridge corta usa todas las filas de esa máscara, con la ventana de 13. La puntuación es `[2023-01-01, 2023-07-01)`, las 1837 filas, en las tres. El recorte del ajuste es material si el MAE de las dos ridge cortas difiere en más de 0.00001. La ventana larga pasa solo si baja la ridge corta pareada en más de 0.00001, baja el naive de incremento cero en más de 0.00001, y el recorte no es material.

Antes de puntuar, la anatomía tiene que ser la ya medida: ajuste largo 22526, puntuación larga 1837, ajuste conjunto perdido 51, huecos 27, puntuación perdida 0. Si no lo es, la sonda para sin MAE. Cada hueco tiene que ser solo `px.er_2` sin valor, con el conteo expansivo ya en 2000. Cualquier otra columna detiene la sonda sin MAE. Toda fila de la máscara propia que la ventana larga deja fuera tiene que ser calentamiento o ese hueco. Las 13 filas reconstruidas tienen que coincidir con `windows.npz` en las filas de puntuación, con diferencia absoluta máxima de 0.0001. Si no coinciden, la sonda para sin MAE y sin marca de terminada.

Lambda es 1. El intercepto no se penaliza. La desviación se calcula en el ajuste, con divisor `n`, y una desviación menor que 1e-12 pasa a 1. No se muestrea.

```window48-paired
{
  "schema": "retsu_window48_paired.v1",
  "asset": "eurusd",
  "target": "seasonal_increment",
  "horizon": 1,
  "selection": "one change. same sealed 118 columns and the same expanding z, with px.er_2 left unfilled. short offsets -24..0 versus long offsets -48..0, both fit on the own-mask rows whose 25-slot window is finite. a third short ridge uses every own-mask fit row. score on [2023-01-01, 2023-07-01). pass only if the long ridge beats the paired short ridge and the zero-increment naive by more than 1e-5, and the two short MAEs differ by at most 1e-5. H2 2023 and 2024 are not scored. no encoder training.",
  "budget_trainings_max": 0,
  "budget_probes_max": 1,
  "keep_margin": 1e-5,
  "model": "ridge",
  "ridge_lambda": 1.0,
  "match_abs_max": 0.0001,
  "min_count": 2000,
  "fill": "none",
  "hole_column": "px.er_2",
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
  "out_dir": "/var/tmp/retsu-phase1-window48-paired",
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
    "/var/tmp/retsu-phase1-window48-probe"
  ],
  "expected_joint": {"fit": 20960, "score": 1707},
  "expected_own": {"fit": 22580, "score": 1837},
  "expected_long": {"fit": 22526, "score": 1837},
  "expected_lost_joint_fit": 51,
  "expected_hole_rows": 27,
  "mask_score_from": "2023-01-01T00:00:00Z",
  "mask_score_until": "2023-07-01T00:00:00Z",
  "monitor_from": "2023-07-01T00:00:00Z"
}
```
