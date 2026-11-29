# Opción 3 — ranking del portafolio G10

Este archivo manda. No se abre la opción 4. No se diseña la estrategia. No se rehace el canal de EURUSD. No se leen H2 2023 ni 2024 para ordenar.

Los activos son los diez pares G10 de una hora que ya están en el lago. EURUSD es la referencia, no un ingreso nuevo. La sesión es la del dataset de EURUSD, en la hora de disponibilidad: martes 09–23, miércoles 00–23, jueves 00–23, viernes 00–09 UTC. No hay lunes, sábado ni domingo. El ajuste usa barras desde 2016-01-01 hasta antes de 2023-07-01.

El STL es el de `stl.close` ya congelado: periodo 48, seasonal 13, robust false, historia 384. No se busca otro periodo. En 16 orígenes del ajuste se miden tres cosas. La fuerza estacional es `max(0, 1 − var(residuo) / var(estacional + residuo))`. La fuerza de tendencia es `max(0, 1 − var(residuo) / var(tendencia + residuo))`. La parte de ruido es `var(residuo) / var(estacional + tendencia + residuo)`. El orden es mayor fuerza estacional, luego menor ruido, luego mayor fuerza de tendencia.

Entra un par distinto de EURUSD cuando su fuerza estacional es al menos la de EURUSD y su ruido no la supera. El empate usa 1e-12. Esta corrida solo rankea. La selección de columnas de un par admitido queda para cuando ese par tenga su matriz de features. Aquí no se entrena.

```option3
{
  "schema": "retsu_option3.v1",
  "assets": ["audusd", "eurgbp", "eurjpy", "eurusd", "gbpjpy", "gbpusd", "nzdusd", "usdcad", "usdchf", "usdjpy"],
  "reference": "eurusd",
  "lake": "/home/harveybc/Documents/GitHub/financial-data/market_data/forex/g10",
  "timeframe": "1h",
  "train_start": "2016-01-01T00:00:00Z",
  "train_end": "2023-07-01T00:00:00Z",
  "session_available_at_utc": {
    "tuesday": [9, 23],
    "wednesday": [0, 23],
    "thursday": [0, 23],
    "friday": [0, 9]
  },
  "stl": {"period": 48, "seasonal": 13, "robust": false, "history": 384},
  "origins": 16,
  "forecast_horizon_bars": 24,
  "min_delta": 1e-12,
  "admit": "seasonal_strength >= reference and noise_share <= reference"
}
```
