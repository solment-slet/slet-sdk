## Запуск offline тестов

```bash
uv run pytest tests_offline
```

## Запуск e2e тестов

Предварительно запустите `Redis` на порту `:6379`
```bash
uv sync --group dev
source .venv/bin/activate
pytest -s -v tests/e2e
```