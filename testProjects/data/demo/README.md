# Demo Dataset (RU)

## Что внутри

- `manifest.json` — список документов для автозагрузки в индекс.
- `query_cases.ru.json` — готовые тестовые вопросы и ожидания.
- `query_cases.modes.ru.json` — кейсы для сравнения режимов `full/rag_baseline/year_only/doc_type_only/no_authority`.
- `resolver_tuning_dataset.json` — размеченный dev-набор для tuning весов resolver.
- `docs/*.txt|*.md|*.csv|*.json` — источники в разных форматах.
- `run_demo_cases.py` — прогон кейсов с PASS/FAIL.
- `run_demo_cases.sh` — быстрый запуск `run_demo_cases.py`.

## Сценарии

### Где ожидаются противоречия

- Вакцина (безопасность): `med_vaccine_official_ru.txt` + `med_vaccine_alt_ru.md`
- Вакцина (явный запрос про конфликт): `med_vaccine_official_ru.txt` + `med_vaccine_alt_ru.md`
- Целевое давление при диабете: `cardio_target_a_ru.csv` + `cardio_target_b_ru.json`

### Где противоречий быть не должно

- Вакцина (узкий вопрос про госпитализацию, релевантен один источник)
- Сон (рекомендованные часы): `sleep_hygiene_ru.md` + `sleep_risks_ru.txt`
- Сон (влияние <6 часов): `sleep_hygiene_ru.md` + `sleep_risks_ru.txt`
- Кардио (режим наблюдения): `cardio_target_a_ru.csv` + `cardio_target_b_ru.json`

## Воспроизводимая проверка качества

Запуск:

```bash
cd /home/rabdel/projects/testProjects
python3 data/demo/run_demo_cases.py --api http://localhost:8080 --reload-demo
```

Сравнение режимов:

```bash
python3 data/demo/run_demo_cases.py --api http://localhost:8080 --cases data/demo/query_cases.modes.ru.json
```

Что получаете:

- `PASS/FAIL` по каждому кейсу.
- сводка `pass_rate`.
- метрики по конфликтам: `accuracy`, `precision`, `recall`, `f1`.
- файл отчета `data/demo/quality_report.latest.json` (можно приложить к ВКР как воспроизводимый артефакт).
- файл `data/demo/error_analysis.latest.json` с типологией ошибок и примерами `question_id`.

## Tuning resolver (веса и δ)

```bash
cd /home/rabdel/projects/testProjects
python3 scripts/tune_resolver.py \
  --dataset data/demo/resolver_tuning_dataset.json \
  --weights-out storage/resolver_weights.json \
  --report-out storage/resolver_tuning_report.json
```
