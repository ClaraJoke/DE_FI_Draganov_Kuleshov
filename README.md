


```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 1. Воспроизведение отчёта 

```powershell
.\.venv\Scripts\python.exe -X utf8 run.py --economic --recompute-mc --out results_check
```
## 2. Новые исторические данные из API

```powershell
.\.venv\Scripts\python.exe -X utf8 download_data.py --start auto --end latest --out data_new.zip
.\.venv\Scripts\python.exe -X utf8 run.py --data data_new.zip --economic --out results_new
```

```powershell
.\.venv\Scripts\python.exe -X utf8 download_data.py --start 2026-05-20 --end 2026-12-01 --out data_redownload.zip
```
## Файлы

- `download_data.py` — получение данных и упаковка совместимого архива.
- `model.py` — GBM–OU, калибровка, Монте-Карло, прогноз funding и базиса.
- `engine.py` — торговый цикл через `HyperliquidEntity` из fractal-defi 1.4.0.
- `run.py` — проверки данных, эксперименты, метрики, графики.
- `data.zip` — замороженный набор для отчёта (добавить исходный архив, не заменять новым).
- `report.pdf`, `report.tex` — согласованные PDF и исходник (XeLaTeX, DejaVu Serif, PGFPlots); рисунок ETH строится из подтверждённых журналов и приложен к проекту.
- `results/` — результаты подтверждённого запуска; `metrics.csv`, `calibrations.csv`, `risk_tables.csv`, `forecast_accuracy.csv`, `regimes.csv`, `reproduction.csv`, `experiment.json`, `logs.zip` (104 журнала) и графики.

## Эксперименты и ограничения

`close_lag` воспроизводит исходный протокол, `high_lag` учитывает High, `high_immediate` исполняет защитные сделки на наблюдаемом Close, `high_immediate_stress` добавляет стрессовую маржу. `matched` — три стратегии при равной начальной экспозиции (1x/2x/3x); rolling калибруется каждые 7 дней только по прошлым 60 суткам. `--economic` добавляет горизонты 14/30 дней одновременно с исправлением cap прогнозного funding и Aave hurdle. Поэтому это совместные спецификации, не чистый причинный эффект горизонта. Aave — альтернативный lending-ориентир, не безрисковая инвестиция. Старая 183-дневная история ETH и её результаты сохранены в исходном архиве, но не пересчитываются единым мультиактивным тестом.

Метрики: net PnL, CAGR, Sharpe (нулевой ориентир и Aave), максимальная просадка, turnover, fees, slippage, fixed costs, funding, basis PnL, liquidation residual. Режимы: кварталы и положение предыдущего базиса относительно начального среднего. Проверки: хеши, соответствие raw, часовая сетка, отсутствие будущих данных в обучении, равные начальные позиции, баланс денежных потоков. Ликвидация моделируется по High торговой свечи (прокси mark price), спот заменяет oracle; отсутствуют точные внутрисвечные цены, повторный вход, gas/bridge и ограничения ликвидности. Динамическая защита не гарантирует отсутствия ликвидаций. Модификации разработаны после анализа того же периода — это чувствительность, а не независимое подтверждение эффективности. Дополнительная ценность OU относительно простого leverage-триггера не выделена.

## Источники

- [Hyperliquid Funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding), [Liquidations](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/liquidations), [Info API](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint).
- [DefiLlama — Aave V3 Ethereum USDC](https://yields.llama.fi/chart/aa70268e-4b52-42bf-a116-608b370f9501).
- [fractal-defi](https://github.com/Logarithm-Labs/fractal-defi), версия 1.4.0.
- Модель постоянного базиса и постановка Variant 2 — материалы семинара курса.

