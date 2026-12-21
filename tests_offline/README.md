# Тесты slet-sdk без сервера

Набор из ~290 тестов, которые проверяют SDK **без Slet-сервера, Redis и внешней сети**.
Существующие e2e-тесты в `tests/` не затрагиваются.

Как это работает: `SletClient` уже принимает `transport=` (для httpx) и
`websockets_module=`. Тесты подставляют туда фейки из `_fakes.py`: HTTP-сервер
на `httpx.MockTransport` и поддельный `websockets`, которым тест играет за сервер.
Плюс 4 теста в `test_ws_loopback.py` работают с настоящей библиотекой
`websockets` через локальный сокет на `127.0.0.1`.

## Установка

Распакуйте архив в корень репозитория, должна появиться папка `tests_offline/`.

```bash
uv sync --group tests            # или: pip install -e . pytest pytest-asyncio
```

Нужны `pytest` и `pytest-asyncio` (лучше >= 0.24). `python-dotenv` и сервисы из `test-stack` не нужны.

## Запуск

Из корня репозитория:

```bash
uv run pytest tests_offline            # всё, около 3 секунд
uv run pytest tests_offline -k reconnect
uv run pytest tests_offline -m "not loopback"   # без локальных сокетов
uv run pytest tests_offline -rx        # показать список известных проблем с причинами
```

Не запускайте просто `pytest` в корне: он зацепит и `tests/` (e2e), которым нужен сервер.
Папка `tests_offline/` имеет свой `pytest.ini` и не использует `tests/conftest.py`.

## Что где

| Файл | Что проверяет |
|---|---|
| `test_client_http.py` | `SletClient`: сборка запроса, JSON-сериализация, ответы, маппинг ошибок, сетевые сбои |
| `test_client_auth.py` | signin/signup, обновление токенов (заранее, по 401, при гонке), авторизация WS-рукопожатия |
| `test_schemas_errors.py` | схемы ошибок, `SletClientError`, валидация паролей и email |
| `test_tools_manifest.py` | `@tool`, `ToolBelt`, валидаторы `AgentManifest` |
| `test_aelite_agents_threads.py` | REST: агенты и треды (маршруты, тела запросов, типы ответов) |
| `test_aelite_connect.py` | `connect` / `get_session_from_*`, дерево сессий и id подагентов |
| `test_aelite_ocr_tts.py` | OCR (multipart, определение формата), TTS (буферизация, события) |
| `test_agent_session_chat.py` | `AgentSession`: chat/stream, structured, файлы, триггеры, unsolicited, колбэки |
| `test_agent_session_tools.py` | регистрация и вызов клиентских тулов, локальные MCP stdio-серверы |
| `test_agent_session_reconnect.py` | обрыв связи, переподключение, условия отказа |
| `test_ws_loopback.py` | контрольные тесты на настоящем `websockets` |
| `test_known_issues.py` | найденные дефекты (см. ниже) |

## Известные проблемы (`xfail`)

Тесты из `test_known_issues.py` и один из `test_ws_loopback.py` описывают **ожидаемое**
поведение и помечены `xfail(strict=True)`: пока дефект есть, они считаются
«упавшими как ожидалось». Когда дефект починят, тест начнёт проходить, `strict`
превратит это в ошибку, и нужно просто убрать маркер.

- `update_thread(id, manifest=...)` без других полей падает с `ValueError`.
- `create_thread(agent=..., manifest=...)` не отклоняется на клиенте (в отличие от `ThreadCreate`).
- `connect(ThreadInfo)` без `manifest` падает на `UUID(...)`.
- `connect()` к треду без доступа к манифесту даёт `AttributeError`.
- `connect()` без `device` не генерирует имя устройства, хотя в докстринге так написано.
- Если подагент не подключился, уже подключённые родительские сессии не закрываются.
- `set_stream_mode()` не меняет URL, и после реконнекта режим возвращается прежним.
- **Штатное закрытие сервером (код 1000) не замечается: `chat()` зависает навсегда.**
- Отклонённое рукопожатие при реконнекте (`InvalidStatus`) не считается фатальным, идут все попытки.
- `register_tools()` в несколько вызовов даёт ложные предупреждения о ненайденных тулах.
- Исключения async-колбэков не попадают в `on_error`, в отличие от sync-колбэков.
- Тело ошибки в виде JSON-массива даёт `AttributeError` вместо `SletClientError`.

## Как добавить тест

```python
from _fakes import answer_with, manifest

async def test_example(open_session, ws):
    session = await open_session(manifest(), responder=answer_with("Hi", "!"))
    assert await session.chat("hello") == "Hi!"
    assert ws.last.sent_of_type("message")[0]["text"] == "hello"
```

Полезные фикстуры (`conftest.py`): `client` (с токенами), `anon_client`, `server`
(таблица HTTP-маршрутов: `server.on("GET", "/path", reply({...}))`), `ws` (подставной
модуль `websockets`), `open_session`, `track`, `logger`.

## Ограничения

Тесты не заменяют e2e: формат событий WebSocket взят из кода SDK и не сверяется с
реальным сервером. Если сервер изменит протокол, оффлайн-тесты этого не заметят.
