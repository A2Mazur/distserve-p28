# DistServe

**Проектное задание:** [P28. DistServe: раздельное выполнение prefill и decode](https://distsys.ru/osukhoroslov/nis2/src/branch/main/project-tasks/p28-distserve.md)

**Участники:**

- Плахута Алексей
- Серебренников Дан
- Мазур Александр

## Сквозной запуск КТ-2

Вторая точка запускает **собственный событийный CPU-симулятор** раздельных
prefill/decode, FIFO-очередь передачи KV, сбор событий и обработку метрик.
Нужен только Python 3.11–3.14; внешние пакеты, GPU, Docker и веса LLM не нужны.

```bash
python3 scripts/checkpoint2.py --output artifacts/local/checkpoint-2
python3 scripts/verify_checkpoint2.py artifacts/local/checkpoint-2
```

Ожидается `PASS`: 4 завершённых запроса, 90 событий и 28 сравнений с закреплённым
авторским эталоном с погрешностью ≤`1e-8` мс. Новый запуск сохраняется отдельно
от [сданных результатов](artifacts/checkpoint-2/). Запись запуска можно прочитать
в [demo.txt](artifacts/checkpoint-2/demo.txt) или воспроизвести командой
`asciinema play artifacts/checkpoint-2/demo.cast`. Протокол и ограничения:
[контрольная точка 2](nis/checkpoints/02.md).

Команды КТ-1 с запуском самого эталона сохранены в её [протоколе](nis/checkpoints/01.md).

## Навигация

- [Описание проекта](nis/project.md)
- [План эксперимента](nis/experiment-plan.md)
- [Контрольная точка 1](nis/checkpoints/01.md)
- [Контрольная точка 2](nis/checkpoints/02.md)
- [Состояние проекта](nis/status.md)
- [Результаты](nis/results.md)
- [Описание применения генеративной модели](nis/ai-usage.md)
- [Адаптер эталона и аналитические проверки](scripts/checkpoint1.py)
- [Собственная событийная модель](distserve_sim/model.py)
- [Сквозной запуск КТ-2](scripts/checkpoint2.py)
- [Независимая проверка КТ-2](scripts/verify_checkpoint2.py)
- [Проверка целостности свидетельств](scripts/verify_evidence.py)
- [Входы и настройки проверок](configs/checkpoint-1.json)
- [Исходные события, метрики и окружение](artifacts/checkpoint-1/)
- [Происхождение и лицензия эталона](third_party/distserve/README.md)

Файлы третьей точки и итоговой сдачи добавляются к соответствующим этапам.
