<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

# Собери EDA этих данных в google colab.

Необходимо собрать список сценариев и промптов
Илья и Любовь -- траты по моделям -- восколько раз сокращение, во сколько раз линк апи дешевле. Восколько раз изменить себестоимость

Какие модели дешевле, Какая модель самая эффективная
Цель пересмотреть экономику

Я прикрепил тебе все файлы

events.csv слишком большой прикрепляю пример
0,bench_1783803009858,2026-07-11T20:50:11.923Z,,,,text-long-email,long_text,0,google/gemini-3.1-flash-lite-preview,,text,openrouter,,{},,,,,,,provider_attempt,,,,0,0,,,,1980,,,,,,,,,unavailable,,,,ok,,,,,,,,,,pending,,deepseek/deepseek-v4-flash
1,bench_1783803009858,2026-07-11T20:50:12.004Z,,,,text-short-followup,short_text,0,google/gemini-3.1-flash-lite-preview,,text,openrouter,,{},,,,,,,provider_attempt,,,,0,0,,,,2060,,,,,,,,,unavailable,,,,ok,,,,,,,,,,pending,,claude-opus-4-8

Собери EDA этих данных в google colab.

Необходимо собрать список сценариев и промптов
Илья и Любовь -- траты по моделям -- восколько раз сокращение, во сколько раз линк апи дешевле. Восколько раз изменить себестоимость

Какие модели дешевле, Какая модель самая эффективная
Цель пересмотреть экономику

Я прикрепил тебе все файлы

events.csv слишком большой прикрепляю пример
0,bench_1783803009858,2026-07-11T20:50:11.923Z,,,,text-long-email,long_text,0,google/gemini-3.1-flash-lite-preview,,text,openrouter,,{},,,,,,,provider_attempt,,,,0,0,,,,1980,,,,,,,,,unavailable,,,,ok,,,,,,,,,,pending,,deepseek/deepseek-v4-flash
1,bench_1783803009858,2026-07-11T20:50:12.004Z,,,,text-short-followup,short_text,0,google/gemini-3.1-flash-lite-preview,,text,openrouter,,{},,,,,,,provider_attempt,,,,0,0,,,,2060,,,,,,,,,unavailable,,,,ok,,,,,,,,,,pending,,claude-opus-4-8

Коротко: я бы собрал EDA так, чтобы в одном ноутбуке ответить на три вещи:

1) токеномика и тарифы (где деньги сгорают и во сколько раз можно удешевить),
2) выбор базовых моделей и fallback’ов по каждому сценарию,
3) список аномалий → пул продуктовых гипотез.

Ниже — структура анализа и конкретные шаги под Colab.

***

## 1. Какие бизнес‑вопросы явно закрыть

Сформулируй бизнесовые вопросы как чек‑лист, чтобы в конце ноутбука на них ответить текстом:

1. Токеномика и тарифы
    - Какие 3–5 моделей дают львиную долю затрат?
    - Для каждой: какова фактическая стоимость за 1M токенов vs расценки из price‑snapshot?
    - Где LinkAPI/любая обёртка даёт кратное удешевление vs OpenRouter для того же base‑model?
2. Модели: базовые и fallback
    - Для каждого сценария (`short_text`, `long_text`, `analytic`, `presentation`, `rag`, `deep_research`, `image`) какая модель:
        - самая дешёвая по цене за 1M токенов,
        - достаточно стабильная (низкий `failure rate` / timeout),
        - не аномально медленная по `latency_ms`?
    - Какие 1–2 модели использовать как fallback (другое семейство / провайдер, но похожее качество и цена)?
3. Аномалии и гипотезы
    - Какие модели/сценарии сильно выбиваются по цене за токен, latency или error‑rate?
    - Есть ли несоответствие между фактическими cost и price‑snapshot (сильно выше или ниже ожидаемого)?
    - Как это конвертировать в продуктовые гипотезы по тарифам и выбору моделей?

***

## 2. Базовая структура ноутбука в Colab

### 2.1. Загрузка и подготовка данных

В начале ноутбука:

```python
import pandas as pd
import json
from pathlib import Path

scenarios = pd.read_csv('events_or_scenarios.csv')  # твой scenarios.csv
with open('manifest.snapshot.json') as f:
    manifest = json.load(f)
with open('price-snapshot.json') as f:
    price = json.load(f)
with open('summary.json') as f:
    summary = json.load(f)
```

Дальше:

- Проверить схему: список колонок, количество строк, распределение `scenario_type`.
- Отдельно собрать таблицу «фиксчер ↔ файл с промптом» из `manifest['fixtures']` — это и будет список сценариев и промптов.

В подготовленном агрегате по сценариям 704 строк и 7 типов сценариев (short/long text, analytic, presentation, rag, deep_research, image), что подтверждает адекватный объём для сравнений.

### 2.2. Агрегации, которые нужны почти для всего

Сделай три уровня агрегации:

1. **По модели в целом** (для токеномики):
```python
model_overall = (
    scenarios
    .groupby(['model_id', 'provider'], as_index=False)
    .agg(
        n_runs=('scenario_id', 'count'),
        tokens_input=('tokens_input', 'sum'),
        tokens_output=('tokens_output', 'sum'),
        tokens_total=('tokens_total', 'sum'),
        cost_actual=('provider_actual_cost_usd', 'sum'),
        cost_est=('provider_estimated_cost_usd', 'sum'),
        cost_uncached=('uncached_equivalent_cost_usd', 'sum'),
        credits=('product_credits_cost', 'sum'),
        failures=('terminal_status', lambda s: (s != 'completed').sum()),
        latency_p50=('latency_ms', 'median')
    )
)
model_overall['fail_rate'] = model_overall['failures'] / model_overall['n_runs']
model_overall['cost_per_1m'] = model_overall['cost_actual'] / (model_overall['tokens_total'] / 1_000_000)
```

2. **По модели и типу сценария** — для heatmap и выбора базовых моделей:
```python
model_scenario = (
    scenarios
    .groupby(['model_id', 'provider', 'scenario_type'], as_index=False)
    .agg(
        n_runs=('scenario_id', 'count'),
        tokens_total=('tokens_total', 'sum'),
        cost_actual=('provider_actual_cost_usd', 'sum'),
        latency_p50=('latency_ms', 'median'),
        failures=('terminal_status', lambda s: (s != 'completed').sum())
    )
)
model_scenario['fail_rate'] = model_scenario['failures'] / model_scenario['n_runs']
model_scenario['cost_per_run'] = model_scenario['cost_actual'] / model_scenario['n_runs']
```

3. **Каталог сценариев и промптов**:
```python
fixtures = pd.DataFrame([
    {'fixture_id': fx['id'], 'file': fx['file']}
    for fx in manifest['fixtures']
])
```


***

## 3. Heatmap «модель × сценарий»

Идея хитмапа — быстро увидеть, где больше всего токенов и денег.

### 3.1. Heatmap по токенам или стоимости

```python
import seaborn as sns
import matplotlib.pyplot as plt

pivot_tokens = model_scenario.pivot_table(
    index='scenario_type',
    columns='model_id',
    values='tokens_total',
    aggfunc='sum',
    fill_value=0
)

plt.figure(figsize=(16, 6))
sns.heatmap(
    pivot_tokens,
    cmap='Reds',
    cbar_kws={'label': 'Total tokens'}
)
plt.title('Tokens by scenario type and model')
plt.show()
```

Те же шаги можно повторить для:

- `values='cost_actual'` — где больше всего денег,
- `values='cost_per_run'` — где самый дорогой один прогон,
- `values='fail_rate'` — где модели чаще всего падают.


### 3.2. Нормализованные heatmap’ы

Чтобы видеть структуру, а не просто «где трафика много»:

- Нормализовать по строкам (доля модели внутри сценария).
- Нормализовать по колонкам (доля сценария в расходах конкретной модели).

```python
row_norm = pivot_tokens.div(pivot_tokens.sum(axis=1), axis=0)
col_norm = pivot_tokens.div(pivot_tokens.sum(axis=0), axis=1)
```

По row‑norm видно, какие модели съедают трафик в каждом сценарии, по col‑norm — в каких сценариях модель «жрёт» больше всего.

***

## 4. Сравнение OpenRouter vs LinkAPI (Илья vs Любовь)

Для моделей, которые есть и у OpenRouter, и у LinkAPI, собираешь пары и считаешь кратность удешевления:

```python
def base_model(m):  # убираем namespace
    return m.split('/')[-1]

model_overall['base_model'] = model_overall['model_id'].apply(base_model)

pairs = []
for base, grp in model_overall.groupby('base_model'):
    if {'openrouter', 'linkapi'} <= set(grp['provider']):
        or_row = grp[grp['provider'] == 'openrouter'].iloc[^1_0]
        li_row = grp[grp['provider'] == 'linkapi'].iloc[^1_0]
        if li_row['cost_per_1m'] > 0:
            pairs.append({
                'base_model': base,
                'openrouter_cost_per_1m': or_row['cost_per_1m'],
                'linkapi_cost_per_1m': li_row['cost_per_1m'],
                'ratio_or_li': or_row['cost_per_1m'] / li_row['cost_per_1m']
            })

pairs_df = pd.DataFrame(pairs).sort_values('ratio_or_li', ascending=False)
```

С этого фрейма можно:

- Отвечать на вопрос «во сколько раз LinkAPI дешевле» по каждой модели,
- Считать экономию при миграции части трафика на LinkAPI,
- Показывать бизнесу табличку: модель → текущий провайдер → “экономия x7 при переходе”.

***

## 5. Как выбрать базовые модели и fallback

### 5.1. Метрики на уровне «модель × сценарий»

Для каждого `scenario_type`:

1. Отфильтровать `model_scenario` по `scenario_type`.
2. Отбросить модели с `n_runs` слишком маленьким (например, `< 5`).
3. Рассчитать:
    - `cost_per_run`
    - `cost_per_1m` (через join с `model_overall` / расценками из price‑snapshot)
    - `fail_rate`
    - `latency_p50`
4. Построить scatter:
```python
subset = model_scenario[model_scenario['scenario_type'] == 'short_text']
sns.scatterplot(
    data=subset,
    x='cost_per_run',
    y='latency_p50',
    hue='model_id',
    size='fail_rate',
)
```

Модели в левом нижнем углу (дёшево, быстро, плюс низкий fail_rate) — кандидаты на базовые.

### 5.2. Логика выбора

Для каждого сценария:

- **Базовая модель**:
    - минимальный `cost_per_run` среди моделей с `fail_rate ≤ threshold` (например 5–10%) и нормальной latency;
    - плюс учитываешь субъективное качество (если есть отдельные метрики / ручная оценка).
- **Fallback‑1**:
    - другая модель от другого вендора (например, вместо OpenAI взять DeepSeek/Qwen),
    - чуть дороже, но с низким error‑rate.
- **Fallback‑2** (опционально):
    - максимально дешёвая «страховка» с приемлемым качеством, если и базовый, и Fallback‑1 не доступны.

Это можно собрать в одну таблицу:


| scenario_type | base_model | fallback_1 | fallback_2 | комментарий |
| :-- | :-- | :-- | :-- | :-- |

Эта матрица — один из ключевых артефактов для бизнеса.

***

## 6. Как искать аномалии по моделям

### 6.1. Аномалии по стоимости

1. Сравнение факта и прайса:
    - По каждому `model_id` посчитать ожидаемый cost, исходя из `price_snapshot` (input/output per 1M) и токенов.
    - Сравнить с `cost_actual` и сделать колонку `actual_vs_expected_ratio`.

Высокий `ratio` → гипотеза: «что‑то не так с тарификацией / маршрутизацией».
2. Внутригрупповые outlier’ы:

Для каждого `scenario_type`:
    - взять `cost_per_run` по моделям,
    - считать z‑score или IQR и отметить выбросы.

### 6.2. Аномалии по надёжности и latency

- По `scenario_type` и `model_id` считать `fail_rate` и `latency_p50/p95`.
- Аномальные точки:
    - `fail_rate` сильно выше медианы по группе,
    - latency в разы выше.


### 6.3. Детализация через events.csv

Если нужно forensic‑разбор:

- фильтруешь события по конкретному model_id / scenario_id,
- смотришь на фазы (`phase`: provider_attempt, model_pass, toolcall, image_generation, cost_reconciliation) и видишь, где именно растут токены/latency.[^1_1]

***

## 7. Как сформировать пул продуктовых гипотез

Каждую аномалию или pattern превращаешь в гипотезу вида:

**Шаблон:**

> Если мы [изменим X в тарифе/роутинге], то [получим Y эффект] для [такого‑то сегмента клиентов], потому что [такой‑то инсайт из данных].

Примеры гипотез:

1. **Миграция по провайдеру для конкретной модели**
«Переключаем `gemini-3.5-flash` с OpenRouter на LinkAPI в базовых текстовых сценариях — ожидаем снижение фактической стоимости за 1M токенов в N раз при той же модели → можем снизить себестоимость тарифа или увеличить маржу».
2. **Дробление тарифов по типу сценария**
«Выделяем отдельный тариф/аддон для deep_research‑задач, где средний `cost_per_run` в X раз выше, чем у short_text, и коммуницируем это как premium‑функциональность».
3. **Оптимизация длинных сценариев**
«В long_text‑сценариях переводим базовую модель с A на B, где cost_per_run ниже на k %, а latency сравнимая → снижение себестоимости без ухудшения UX».
4. **Fallback‑гипотезы**
«Если в сценарии `rag` текущий базовый поставщик даёт повышенный fail_rate, переключаем fallback‑роутинг на альтернативный стек, чтобы уменьшить долю неудачных ответов с X % до Y %».
5. **Перепаковка токенов в тарифы**
«На основе фактического распределения токенов по сценариям пересобрать пакетные тарифы (N “коротких задач” + M “длинных”) так, чтобы unit‑экономика на среднюю активность была > 0».

***

## 8. Как оформить ответ бизнесу

В ноутбуке сделай финальный markdown‑блок:

1. **Текущая картина**
    - топ‑модели по расходу,
    - вклад по сценариям,
    - общая стоимость за период.
2. **Рекомендации по моделям**
    - таблица «scenario_type → base + fallback + ожидаемая экономия/риск».
3. **Рекомендации по тарифам**
    - какие сценарии следует считать премиальными,
    - где возможно снижение цены / повышение маржи без потери качества.
4. **Список гипотез и следующих экспериментов**
    - 5–10 гипотез, каждая с ожидаемым эффектом и метриками (CAC payback, gross margin, NRR и т.д.).

***

Если хочешь, я могу на следующем шаге:

- набросать готовый Colab‑ноутбук (код блоками),
- или помочь конкретно с расчётом «во сколько раз LinkAPI дешевле по каждому base‑model» и выбором базовых моделей под каждый из твоих сценариев.
<span style="display:none">[^1_2][^1_3][^1_4][^1_5][^1_6]</span>

<div align="center">⁂</div>

[^1_1]: README.md

[^1_2]: price-snapshot.json

[^1_3]: summary.json

[^1_4]: scenarios.csv

[^1_5]: manifest.snapshot.json

[^1_6]: image-6.jpg


---

# набросай готовый Colab‑ноутбук (код блоками) по описанию выше

Вот скелет Colab‑ноутбука, разбитый на логические ячейки. Можно просто копировать по порядку.
Предполагаю, что файлы называются `scenarios.csv`, `manifest.snapshot.json`, `price-snapshot.json`, `summary.json` и лежат в корне Colab (`/content`). Структура `scenarios.csv` соответствует колонкам в примере: `scenario_id, scenario_type, model_id, provider, ...`.[^2_1]

***

## 1. Импорты и базовые настройки

```python
!pip install seaborn --quiet

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_rows", 50)
pd.set_option("display.max_columns", 50)

sns.set_theme(style="whitegrid")
```


***

## 2. Загрузка данных

```python
# Если ты загружаешь файлы через интерфейс Colab, можно так:
# from google.colab import files
# uploaded = files.upload()

SCENARIOS_PATH = "scenarios.csv"
MANIFEST_PATH = "manifest.snapshot.json"
PRICE_PATH = "price-snapshot.json"
SUMMARY_PATH = "summary.json"

scenarios = pd.read_csv(SCENARIOS_PATH)

with open(MANIFEST_PATH, "r") as f:
    manifest = json.load(f)

with open(PRICE_PATH, "r") as f:
    price_snapshot = json.load(f)

with open(SUMMARY_PATH, "r") as f:
    summary = json.load(f)

scenarios.head()
```


***

## 3. Быстрый обзор данных

```python
print("shape:", scenarios.shape)
print("\ncolumns:", scenarios.columns.tolist())

print("\nscenario_type value_counts:")
print(scenarios["scenario_type"].value_counts())

print("\nterminal_status value_counts:")
print(scenarios["terminal_status"].value_counts())

print("\nprovider value_counts:")
print(scenarios["provider"].value_counts())
```


***

## 4. Каталог сценариев и промптов из manifest

```python
fixtures = pd.DataFrame([
    {
        "fixture_id": fx["id"],
        "file": fx["file"],
        # если в manifest есть доп. поля (например, человек/персона),
        # можно добавить их сюда
    }
    for fx in manifest["fixtures"]
])

print("Всего фикстур:", len(fixtures))
fixtures.head()
```


***

## 5. Нормализация и базовые фичи

```python
df = scenarios.copy()

# Защитный каст типов
num_cols = [
    "latency_ms",
    "tokens_input",
    "tokens_output",
    "tokens_total",
    "cached_tokens",
    "provider_actual_cost_usd",
    "provider_estimated_cost_usd",
    "uncached_equivalent_cost_usd",
    "product_credits_cost",
]

for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Флаг ошибки
df["is_failed"] = df["terminal_status"].ne("completed")

df.head()
```


***

## 6. Агрегации по модели и провайдеру (глобальная токеномика)

```python
model_overall = (
    df
    .groupby(["model_id", "provider"], as_index=False)
    .agg(
        n_runs=("scenario_id", "count"),
        tokens_input=("tokens_input", "sum"),
        tokens_output=("tokens_output", "sum"),
        tokens_total=("tokens_total", "sum"),
        cost_actual=("provider_actual_cost_usd", "sum"),
        cost_est=("provider_estimated_cost_usd", "sum"),
        cost_uncached=("uncached_equivalent_cost_usd", "sum"),
        credits=("product_credits_cost", "sum"),
        failures=("is_failed", "sum"),
        latency_p50=("latency_ms", "median"),
    )
)

model_overall["fail_rate"] = model_overall["failures"] / model_overall["n_runs"]
model_overall["cost_per_1m"] = model_overall["cost_actual"] / (model_overall["tokens_total"] / 1_000_000)

# base_model без namespace (deepseek/deepseek-v4-flash -> deepseek-v4-flash)
model_overall["base_model"] = model_overall["model_id"].str.split("/").str[-1]

model_overall.sort_values("cost_actual", ascending=False).head(10)
```


***

## 7. Агрегации модель × сценарий (для heatmap и выбора базовых моделей)

```python
model_scenario = (
    df
    .groupby(["model_id", "provider", "scenario_type"], as_index=False)
    .agg(
        n_runs=("scenario_id", "count"),
        tokens_total=("tokens_total", "sum"),
        cost_actual=("provider_actual_cost_usd", "sum"),
        latency_p50=("latency_ms", "median"),
        failures=("is_failed", "sum"),
    )
)

model_scenario["fail_rate"] = model_scenario["failures"] / model_scenario["n_runs"]
model_scenario["cost_per_run"] = model_scenario["cost_actual"] / model_scenario["n_runs"]

model_scenario.head()
```


***

## 8. Heatmap: где тратится больше всего токенов и денег

```python
# Heatmap по токенам
pivot_tokens = model_scenario.pivot_table(
    index="scenario_type",
    columns="model_id",
    values="tokens_total",
    aggfunc="sum",
    fill_value=0,
)

plt.figure(figsize=(18, 6))
sns.heatmap(
    pivot_tokens,
    cmap="Reds",
    cbar_kws={"label": "Total tokens"},
)
plt.title("Total tokens by scenario_type × model_id")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
```

```python
# Heatmap по фактической стоимости
pivot_cost = model_scenario.pivot_table(
    index="scenario_type",
    columns="model_id",
    values="cost_actual",
    aggfunc="sum",
    fill_value=0,
)

plt.figure(figsize=(18, 6))
sns.heatmap(
    pivot_cost,
    cmap="Reds",
    cbar_kws={"label": "Total actual cost (USD)"},
)
plt.title("Total cost by scenario_type × model_id")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
```

```python
# Нормализация по строкам (доля модели внутри сценария)
row_norm = pivot_tokens.div(pivot_tokens.sum(axis=1), axis=0).fillna(0)

plt.figure(figsize=(18, 6))
sns.heatmap(
    row_norm,
    cmap="Blues",
    cbar_kws={"label": "Share of tokens per scenario"},
)
plt.title("Token share per scenario_type (row-normalized)")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
```


***

## 9. Сравнение провайдеров (OpenRouter vs LinkAPI) по одной и той же модели

```python
# Помечаем семейство провайдера
model_overall["provider_family"] = model_overall["provider"]

pairs = []

for base, grp in model_overall.groupby("base_model"):
    fams = set(grp["provider_family"])
    if {"openrouter", "linkapi"} <= fams:
        or_row = grp[grp["provider_family"] == "openrouter"].iloc[^2_0]
        li_row = grp[grp["provider_family"] == "linkapi"].iloc[^2_0]

        ratio = None
        if li_row["cost_per_1m"] > 0:
            ratio = or_row["cost_per_1m"] / li_row["cost_per_1m"]

        pairs.append({
            "base_model": base,
            "openrouter_cost_per_1m": or_row["cost_per_1m"],
            "linkapi_cost_per_1m": li_row["cost_per_1m"],
            "or_vs_li_cost_ratio": ratio,
            "openrouter_cost_actual": or_row["cost_actual"],
            "linkapi_cost_actual": li_row["cost_actual"],
            "openrouter_tokens": or_row["tokens_total"],
            "linkapi_tokens": li_row["tokens_total"],
        })

or_vs_li = pd.DataFrame(pairs).sort_values("or_vs_li_cost_ratio", ascending=False)
or_vs_li
```

Эта таблица сразу показывает, «во сколько раз OpenRouter дороже LinkAPI» на 1M токенов по каждой модели, и где выгоднее откатиться на LinkAPI.

***

## 10. Привязка прайс‑шота: ожидаемая vs фактическая цена

```python
price_entries = price_snapshot["entries"]  # dict: key -> {inputPer1M, outputPer1M, ...}

def expected_cost_for_row(row):
    model_id = row["model_id"]
    entry = price_entries.get(model_id)
    if entry is None:
        # пробуем добавить namespace провайдера
        key2 = f"{row['provider']}/{model_id}"
        entry = price_entries.get(key2)
    if entry is None:
        return np.nan

    inp = entry.get("inputPer1M")
    out = entry.get("outputPer1M")
    if inp is None or out is None:
        return np.nan

    tokens_in = row["tokens_input"]
    tokens_out = row["tokens_output"]

    return (tokens_in / 1_000_000) * inp + (tokens_out / 1_000_000) * out

model_overall["expected_cost_from_snapshot"] = model_overall.apply(expected_cost_for_row, axis=1)
model_overall["actual_vs_expected_ratio"] = model_overall["cost_actual"] / model_overall["expected_cost_from_snapshot"]

model_overall.sort_values("actual_vs_expected_ratio", ascending=False).head(15)
```

Здесь сразу будут видны аномалии тарификации (слишком большая/маленькая фактическая цена относительно прайса).

***

## 11. Выбор базовых моделей и fallback по сценарию (helper‑функция)

```python
def scenario_leaderboard(
    scenario_type,
    min_runs=5,
    max_fail_rate=0.2,
    sort_by="cost_per_run"
):
    subset = model_scenario[model_scenario["scenario_type"] == scenario_type].copy()
    subset = subset[subset["n_runs"] >= min_runs]
    subset = subset[subset["fail_rate"] <= max_fail_rate]

    subset = subset.merge(
        model_overall[["model_id", "provider", "cost_per_1m", "fail_rate", "latency_p50"]],
        on=["model_id", "provider"],
        suffixes=("", "_overall"),
        how="left",
    )

    return subset.sort_values(sort_by)


for stype in df["scenario_type"].unique():
    print("=" * 80)
    print("SCENARIO_TYPE:", stype)
    display(
        scenario_leaderboard(stype).head(5)[
            [
                "model_id",
                "provider",
                "n_runs",
                "cost_per_run",
                "cost_per_1m",
                "fail_rate",
                "latency_p50",
            ]
        ]
    )
```

Эта ячейка даст по каждому сценарию top‑5 моделей‑кандидатов для базового и fallback‑вариантов.

***

## 12. Поиск аномалий (стоимость, latency, отказоустойчивость)

```python
# Аномалии по стоимости внутри каждого scenario_type
def cost_outliers_iqr(subset, col="cost_per_run"):
    q1 = subset[col].quantile(0.25)
    q3 = subset[col].quantile(0.75)
    iqr = q3 - q1
    high = q3 + 1.5 * iqr
    return subset[subset[col] > high]

anomalies_cost = []

for stype, grp in model_scenario.groupby("scenario_type"):
    out = cost_outliers_iqr(grp, "cost_per_run")
    out["scenario_type"] = stype
    anomalies_cost.append(out)

anomalies_cost = pd.concat(anomalies_cost, ignore_index=True)
anomalies_cost.sort_values("cost_per_run", ascending=False).head(20)
```

```python
# Аномалии по fail_rate (модели, сильно более нестабильные в рамках сценария)
anomalies_fail = []

for stype, grp in model_scenario.groupby("scenario_type"):
    median_fail = grp["fail_rate"].median()
    std_fail = grp["fail_rate"].std()
    threshold = median_fail + 2 * std_fail
    out = grp[grp["fail_rate"] > threshold]
    out["scenario_type"] = stype
    anomalies_fail.append(out)

anomalies_fail = pd.concat(anomalies_fail, ignore_index=True)
anomalies_fail.sort_values("fail_rate", ascending=False).head(20)
```


***

## 13. Черновик ответов для бизнеса (markdown‑ячейка)

В конце ноутбука добавь markdown‑ячейку (без кода), куда руками выпишешь:

- какие модели самые дорогие и где они используются;
- для каких сценариев какие базовые модели и fallback ты предлагаешь;
- во сколько раз LinkAPI дешевле по ключевым моделям;
- список гипотез (миграция провайдера, изменение тарифов, разделение сценариев на базовые/премиальные и т.д.).

Это уже будет готовый «ответ на бизнесовый вопрос» поверх всех вышеописанных вычислений.

Если хочешь, могу отдельно дописать шаблон этой финальной markdown‑ячейки с заготовкой bullet‑поинтов под твои числа.

<div align="center">⁂</div>

[^2_1]: scenarios.csv


---

# Как решать эти ошибки?

# Аномалии по стоимости внутри каждого scenario_type

def cost_outliers_iqr(subset, col="cost_per_run"):
    q1 = subset[col].quantile(0.25)
    q3 = subset[col].quantile(0.75)
    iqr = q3 - q1
    high = q3 + 1.5 * iqr
    return subset[subset[col] > high]

anomalies_cost = []

for stype, grp in model_scenario.groupby("scenario_type"):
    out = cost_outliers_iqr(grp, "cost_per_run")
    out["scenario_type"] = stype
    anomalies_cost.append(out)

anomalies_cost = pd.concat(anomalies_cost, ignore_index=True)
anomalies_cost.sort_values("cost_per_run", ascending=False).head(20)

/tmp/ipykernel_802/3110833269.py:13: SettingWithCopyWarning:
A value is trying to be set on a copy of a slice from a DataFrame.
Try using .loc[row_indexer,col_indexer] = value instead

See the caveats in the documentation: [https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html\#returning-a-view-versus-a-copy](https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy)
out["scenario_type"] = stype
/tmp/ipykernel_802/3110833269.py:13: SettingWithCopyWarning:
A value is trying to be set on a copy of a slice from a DataFrame.
Try using .loc[row_indexer,col_indexer] = value instead

Это не ошибка, а предупреждение pandas `SettingWithCopyWarning`: ты модифицируешь срез DataFrame, и pandas не уверен, это копия или «вид».[^3_1][^3_2]

В твоём коде проблема вот тут:

```python
out = cost_outliers_iqr(grp, "cost_per_run")
out["scenario_type"] = stype   # <-- тут warning
```


### Как правильно

Самое простое — явно сделать копию перед изменением:

```python
def cost_outliers_iqr(subset, col="cost_per_run"):
    q1 = subset[col].quantile(0.25)
    q3 = subset[col].quantile(0.75)
    iqr = q3 - q1
    high = q3 + 1.5 * iqr
    return subset[subset[col] > high]


anomalies_cost = []

for stype, grp in model_scenario.groupby("scenario_type"):
    out = cost_outliers_iqr(grp, "cost_per_run").copy()  # <- ключевой .copy()
    out["scenario_type"] = stype
    anomalies_cost.append(out)

anomalies_cost = pd.concat(anomalies_cost, ignore_index=True)
anomalies_cost.sort_values("cost_per_run", ascending=False).head(20)
```

Альтернативно, можно использовать `assign`, но всё равно лучше с `.copy()`:

```python
for stype, grp in model_scenario.groupby("scenario_type"):
    out = cost_outliers_iqr(grp, "cost_per_run").copy()
    out = out.assign(scenario_type=stype)
    anomalies_cost.append(out)
```

Так ты чётко говоришь pandas: «я работаю с отдельной копией, можно смело писать в неё», и предупреждение пропадает.[^3_2][^3_1]
<span style="display:none">[^3_3][^3_4][^3_5][^3_6][^3_7][^3_8]</span>

<div align="center">⁂</div>

[^3_1]: https://stackoverflow.com/questions/20625582/how-to-deal-with-settingwithcopywarning-in-pandas

[^3_2]: https://www.geeksforgeeks.org/python/how-to-fix-settingwithcopywarning-in-pandas/

[^3_3]: https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.errors.SettingWithCopyWarning.html

[^3_4]: https://www.reddit.com/r/learnpython/comments/wxp35z/pythonpandas_settingwithcopywarning/

[^3_5]: https://www.datacamp.com/tutorial/settingwithcopywarning-pandas

[^3_6]: https://www.dataquest.io/blog/settingwithcopywarning/

[^3_7]: https://qiita.com/FukuharaYohei/items/b3aa7113d08858676910

[^3_8]: https://www.youtube.com/watch?v=wITIN2DOXtU


---

# [https://colab.research.google.com/drive/1ublllp0wRlv4cVYglyPuJwAFZpoKY0-E?usp=sharing](https://colab.research.google.com/drive/1ublllp0wRlv4cVYglyPuJwAFZpoKY0-E?usp=sharing)

Прочитай данные из этого ноутбука и собери информацию, что нужно для выбора модели?

Вот что показывает ноутбук и что нужно знать для выбора модели:

***

## Общая картина данных

**704 строки × 17 колонок** — это запуски бенчмарка по 7 типам сценариев:[^4_1]


| scenario_type | кол-во прогонов |
| :-- | :-- |
| long_text | 120 |
| short_text | 120 |
| analytic | 120 |
| presentation | 120 |
| rag | 100 |
| deep_research | 100 |
| image | 24 |

**Провайдеры:** openrouter (408 прогонов), linkapi (272), replicate (24)[^4_1]

**Статусы:** completed — 622, failed — 79, timeout — 3[^4_1]

***

## Критическая проблема: отсутствие данных по стоимости через LinkAPI

Для большинства моделей через LinkAPI `cost_actual = 0.0` и `cost_per_1m = 0.0`. Это означает:[^4_1]

- **Нельзя корректно сравнить OpenRouter vs LinkAPI по цене** — данные о стоимости не проставлены
- Единственная пара, по которой расчёт получился: **gemini-3.5-flash**: OpenRouter = \$1.25/1M, LinkAPI = \$0.072/1M → **соотношение ×17.4** в пользу LinkAPI[^4_1]
- Для `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra` через LinkAPI тоже 0, поэтому ratio = NaN[^4_1]

**Что нужно исправить:** проверить, передаётся ли `provider_actual_cost_usd` в логи для linkapi-прогонов.

***

## Самые дорогие модели (аномалии по cost_per_run)

Топ по стоимости одного прогона:[^4_1]


| model_id | provider | scenario_type | cost_actual (total) | latency_p50 |
| :-- | :-- | :-- | :-- | :-- |
| openai/gpt-5.6-sol | openrouter | presentation | \$18.49 | 251 732 ms |
| openai/gpt-5.6-sol | openrouter | deep_research | \$8.95 | 422 560 ms |
| openai/gpt-5.6-terra | openrouter | presentation | \$7.78 | 108 073 ms |
| openai/gpt-5.6-terra | openrouter | deep_research | \$5.86 | 268 496 ms |
| openai/gpt-5.6-luna | openrouter | deep_research | \$2.37 | 243 039 ms |

→ `gpt-5.6-sol` — самая дорогая модель, особенно в presentation и deep_research.

***

## Самые нестабильные модели (высокий fail_rate)[^4_1]

| model_id | provider | scenario_type | fail_rate |
| :-- | :-- | :-- | :-- |
| gemini-3.1-pro | linkapi | deep_research | **1.00** (5 из 5 упали!) |
| google/gemini-3.5-flash | openrouter | presentation | 0.83 |
| qwen/qwen3.6-35b-a3b | openrouter | deep_research | 0.80 |
| minimax/minimax-m3 | openrouter | deep_research | 0.60 |
| google/gemini-3.5-flash | openrouter | rag | 0.60 |
| gemini-3.5-flash | linkapi | rag | 0.60 |


***

## Лидерборд по сценариям (топ по cost_per_run)

Для большинства сценариев лидируют модели через **LinkAPI с cost = 0.0** — это скорее всего проблема данных. Среди моделей с реальными ценами:

**image** — единственный сценарий с одной моделью: `openai/gpt-image-2` через replicate: \$0.065/run, fail_rate = 0.167[^4_1]

**analytic, long_text, rag, presentation, deep_research, short_text** — через linkapi все цены нулевые, через openrouter дешевле всего:

- `deepseek/deepseek-v4-pro` — \$1.65/1M токенов, fail_rate = 0
- `qwen/qwen3.7-plus` — \$1.03/1M токенов, fail_rate низкий
- `z-ai/glm-5.2` — \$0.97/1M токенов

***

## Что нужно сделать для полноценного выбора модели

1. **Починить данные по стоимости для LinkAPI** — без этого экономику не пересчитать
2. **Добавить метрику качества** — сейчас есть только стоимость и latency; нет скоринга ответов
3. **Удалить `gemini-3.1-pro` (linkapi)** из рассмотрения — 100% fail_rate в deep_research
4. **Осторожно с `google/gemini-3.5-flash` через openrouter** — в rag и presentation падает в 60-83% случаев
5. **Для `gpt-5.6-sol`** — решить, оправдана ли цена ×10-15 к другим моделям

<div align="center">⁂</div>

[^4_1]: https://colab.research.google.com/drive/1ublllp0wRlv4cVYglyPuJwAFZpoKY0-E?usp=sharing


---

# Как добавить эти изменения в EDA? Начни с первого блока, потом я скажу продолжить со второго

Да — начни с **первого блока `Data quality checks`**, его и правда логично вставлять сразу после базовой загрузки `df` и до всех сравнений моделей, потому что в текущем ноутбуке не хватает проверки пропусков, дублей, mismatch токенов, нулевой стоимости и разбиения по статусам.[^5_1]

## Куда вставить

Вставь этот блок **после** ячейки, где у тебя уже готов `df = scenarios.copy(...)` и выполнены базовые преобразования, но **до** heatmap, leaderboard и аномалий, потому что дальше все агрегаты будут опираться на эти derived-поля и sanity checks.[^5_1]

## Блок 1

### Markdown-ячейка

```markdown
## Data quality checks
Проверим пропуски, дубли, согласованность токенов, нулевые стоимости и распределение статусов.
```


### Code-ячейка 1 — флаги и derived columns

```python
df = df.copy()

df["completed_flag"] = df["terminalstatus"].eq("completed")
df["failed_flag"] = df["terminalstatus"].eq("failed")
df["timeout_flag"] = df["terminalstatus"].eq("timeout")

df["token_mismatch"] = df["tokenstotal"] - (df["tokensinput"] + df["tokensoutput"])
df["cache_share"] = np.where(df["tokensinput"] > 0, df["cachedtokens"] / df["tokensinput"], np.nan)

df["actual_to_estimated"] = np.where(
    df["providerestimatedcostusd"] > 0,
    df["provideractualcostusd"] / df["providerestimatedcostusd"],
    np.nan
)

df["actual_to_uncached"] = np.where(
    df["uncachedequivalentcostusd"] > 0,
    df["provideractualcostusd"] / df["uncachedequivalentcostusd"],
    np.nan
)

df["cost_per_run"] = df["provideractualcostusd"]
df["cost_per_1m_total_tokens"] = np.where(
    df["tokenstotal"] > 0,
    df["provideractualcostusd"] / df["tokenstotal"] * 1_000_000,
    np.nan
)

df["cost_per_1m_output_tokens"] = np.where(
    df["tokensoutput"] > 0,
    df["provideractualcostusd"] / df["tokensoutput"] * 1_000_000,
    np.nan
)

df["attempts_over_1"] = df["attempts"] > 1
```


### Code-ячейка 2 — пропуски

```python
quality_summary = pd.DataFrame({
    "missing_cnt": df.isna().sum(),
    "missing_pct": df.isna().mean().round(4)
}).sort_values("missing_pct", ascending=False)

quality_summary
```


### Code-ячейка 3 — дубли и sanity checks

```python
dup_mask = df.duplicated(subset=["scenarioid", "modelid", "provider", "repeatindex"], keep=False)

sanity_checks = pd.Series({
    "rows_total": len(df),
    "duplicate_rows_by_key": int(dup_mask.sum()),
    "token_mismatch_rows": int((df["token_mismatch"] != 0).sum()),
    "zero_actual_cost_rows": int((df["provideractualcostusd"] == 0).sum()),
    "zero_latency_rows": int((df["latencyms"] == 0).sum()),
    "null_error_with_failure": int(df.loc[~df["completed_flag"] & df["errormessage"].isna()].shape[^5_0]),
    "attempts_gt_1_rows": int(df["attempts_over_1"].sum())
})

sanity_checks.to_frame("value")
```


## Что этот блок даст

После него у тебя появится базовый слой для всей экономики: можно будет отдельно смотреть `completed/failed/timeout`, сравнивать `actual vs estimated vs uncached`, находить строки с нулевой стоимостью и понимать, не ломают ли агрегаты дубли или token mismatch.[^5_1]

Особенно полезно то, что этот блок заранее создаёт поля `cost_per_run`, `actual_to_estimated`, `actual_to_uncached` и `cache_share` — они потом пригодятся для сравнения Ильи и Любови, удешевления через link API и пересчёта себестоимости.[^5_1]

## Маленькая правка

Чтобы блок сразу был устойчивее, я бы заменил проверку mismatch на числовой допуск, потому что в реальных данных могут быть `NaN` или редкие артефакты типов:

```python
sanity_checks = pd.Series({
    "rows_total": len(df),
    "duplicate_rows_by_key": int(dup_mask.sum()),
    "token_mismatch_rows": int(df["token_mismatch"].fillna(0).ne(0).sum()),
    "zero_actual_cost_rows": int(df["provideractualcostusd"].fillna(0).eq(0).sum()),
    "zero_latency_rows": int(df["latencyms"].fillna(0).eq(0).sum()),
    "null_error_with_failure": int(df.loc[~df["completed_flag"] & df["errormessage"].isna()].shape[^5_0]),
    "attempts_gt_1_rows": int(df["attempts_over_1"].fillna(False).sum())
})

sanity_checks.to_frame("value")
```

Продолжить со **вторым блоком `Reliability split: completed vs failed vs timeout`**?
<span style="display:none">[^5_2]</span>

<div align="center">⁂</div>

[^5_1]: paste.txt

[^5_2]: https://colab.research.google.com/drive/1ublllp0wRlv4cVYglyPuJwAFZpoKY0-E?usp=sharing\#scrollTo=hkXFIWdCuEfH

