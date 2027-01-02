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

## Устройства и маршрутизация клиентских тулов

### Подключение

```python
from slet_sdk.aelite import Device

session = await client.aelite.connect(
    thread_id,
    device=Device(id="living-tv", name="tv", kind="tv", location="гостиная", tags=["guest"]),
)
session.register_tools([set_volume])        # реализация тула из манифеста
session.register_device_tools([open_app])   # тул только этого устройства (@tool)
```

`Device.id` должен быть постоянным: по нему сервер помнит устройство офлайн. Со строкой в `device`
устройство после отключения забывается.

### Манифест

| Поле | Что делает |
|---|---|
| `ToolConfig.routing` | `default` (`origin` - только инициатор, `all`), `selectable` (аргумент `devices` у модели), `allow_all` |
| `ToolConfig.broadcast` | как собирать ответы нескольких устройств |
| `device_tools` | client-only тулы: `enabled`, `call_mode` (`single`/`batch`), `schemas`, лимиты |
| `device_prompt` | содержимое `{devices}` и `{popular_device_tools}` |
| `device_access` | кто может управлять чужими устройствами |

Без `routing` и `broadcast` вызов идёт только инициатору. Манифест с `broadcast` без `routing`
работает по-старому: всем устройствам (с учётом `device_access`).

```python
AgentManifest(
    id="Home",
    system_prompt="Ассистент.\nЗапрос с {origin_device}.\n{devices}",
    tools=[ToolConfig(name="set_volume", type="client",
                      params={"level": ToolParam(type="int")}, routing=RoutingConfig())],
    device_tools=DeviceToolsConfig(enabled=True),
    device_access=[
        AccessRule(grant_to=[42], devices=[DeviceSelector(tags=["guest"])], tools="*"),
        AccessRule(grant_to=[57], devices=[DeviceSelector(name="tv")], tools=["set_volume"]),
    ],
)
```

Плейсхолдеры: `{origin_device}`, `{devices_count}`, `{devices_online_count}`,
`{device_tools_count}`, `{devices}`, `{popular_device_tools}`. Значения меняются, поэтому их лучше
ставить в конец промпта (кэш провайдера).

Тулы модели: `list_devices`, `describe_device_tool` (при `schemas="on_demand"`),
`call_device_tool` или `call_device_tools`.

### Ограничения

- Свои устройства доступны всегда, чужие только по правилу (и владельцу тоже).
- `AccessRule`: `grant_to` - кому дать доступ, `devices_of` - к чьим устройствам (по умолчанию
  `"owner"`). Оба поля: список id, `"owner"` или `"*"`.
- `device_access` и права треда может менять только владелец (аккаунт), даже если у других есть `edit`;
  иначе сервер отвечает 403. Остальной манифест пользователь с `edit` менять может, поэтому это
  право по-прежнему выдавайте только тем, кому доверяете: через промпт и модель он влияет на то,
  что агент делает в ходы владельца.
- Правила читаются в начале хода: изменение действует со следующего запроса.
- История треда общая: `device_access` не скрывает прошлые ответы агента.
- `tags`, `kind`, `location` устройство объявляет само.

## Распознавание речи (STT)

`client.aelite.stt` — GigaAM на сервере (`stt-service`). Звук: PCM 16 бит моно; `transcribe`
и `transcribe_stream` принимают также WAV с любой частотой.

```python
stt = client.aelite.stt

result = await stt.transcribe(pathlib.Path("meeting.wav"))     # весь текст и сегменты
async for event in stt.transcribe_stream(long_audio):          # текст по мере распознавания
    print(event.type, event.text)
async for event in stt.stream(microphone_chunks()):            # в реальном времени, 16 кГц
    print(event.type, event.text)                              # partial, segment, final

async with stt.session() as session:                           # много коротких реплик
    await session.start(1)
    await session.send(1, pcm)
    text = await session.finish(1)
```

Настройки голоса агента задаются в манифесте и доходят до всех его устройств:

```yaml
components:
  stt:
    mode: server          # или local
    head: e2e             # или raw
    wake_words: ["ассистент"]
    vad_threshold: 0.7
    max_pause_ms: 1500
```

Не заданные поля остаются по умолчанию на клиенте. Все поля: `STTConfig` в `aelite/manifest.py`.

## Idea

```python
class DevicesConfig(BaseModel):
    enabled: bool = False

    registry:   DeviceRegistryConfig
    discovery:  DeviceDiscoveryConfig
    prompt:     DevicePromptConfig
    promotion:  DevicePromotionConfig
    routing:    DeviceRoutingConfig
    policy:     DevicePolicyConfig
    limits:     DeviceLimitsConfig
    overrides:  list[DeviceOverride] = []   # правки по селектору (см. ниже)

class DeviceSelector(BaseModel):            # поля комбинируются по И
    id: str | None; kind: str | None; tags: list[str] = []; location: str | None; name_glob: str | None

class DeviceRegistryConfig(BaseModel):
    scope: Literal["thread", "user"] = "thread"      # какие устройства видит агент
    offline: Literal["hide", "show"] = "show"        # скрывать или показывать со статусом offline
    offline_ttl: int | None = 86400                  # сколько помнить декларацию отключившегося, сек (None = пока не удалят)
    wait_reconnect: float = 3.0                      # при вызове офлайн-устройства подождать возвращения, сек (0 = сразу ошибка)
    apply_changes: Literal["turn_boundary", "immediate"] = "turn_boundary"
    notify_agent: Literal["none", "next_turn", "trigger"] = "none"   # сообщать ли агенту о подключении/отключении

class DeviceDiscoveryConfig(BaseModel):
    list_tool: str | None = "list_devices"           # None отключает тул
    describe_tool: str | None = "describe_device_tool"
    call_tool: str | None = "call_device_tool"       # None допустим только при promotion.mode != "off"
    schemas: Literal["inline", "on_demand"] = "inline"   # полные схемы в list_devices или отдельным вызовом
    filters: list[Literal["kind", "location", "tag", "query", "online", "has_tool"]] = [...]
    max_results: int = 20
    retriever: DeviceToolRetrieverConfig             # те же поля, что у ToolRetrieverConfig

class DevicePromptConfig(BaseModel):
    placeholder: str = "devices"                     # {devices}
    detail: Literal["none", "devices", "tools", "schemas"] = "tools"
    format: Literal["markdown", "compact", "json"] = "markdown"
    include_offline: bool = True
    mark_origin: bool = True                         # пометить устройство, с которого пришёл запрос
    max_devices: int = 10
    max_chars: int = 4000
    on_overflow: Literal["truncate", "names_only", "fallback_to_list"] = "names_only"

class DevicePromotionConfig(BaseModel):              # тулы устройств как отдельные тулы
    mode: Literal["off", "explicit", "auto"] = "off"
    rules: list[PromotionRule] = []                  # select: DeviceSelector + tools: list[str] | "*"
    group_by_kind: bool = False                      # один тул на (kind, tool) с параметром device, а не копии
    name_template: str = "{device}__{tool}"
    max_promoted: int = 10
    auto: PromotionAuto                              # min_calls, window, scope

class DeviceRoutingConfig(BaseModel):
    default_target: Literal["origin", "none"] = "origin"
    when_no_origin: Literal["error", "single_candidate"] = "single_candidate"   # cron-триггеры
    ambiguity: Literal["error_with_candidates", "ask_user"] = "error_with_candidates"
    allow_all: bool = False                          # target="all"
    broadcast: BroadcastConfig = BroadcastConfig()   # переиспользуем существующий

class DevicePolicyConfig(BaseModel):
    pairing: Literal["any_authenticated", "owner_approval", "allowlist"] = "any_authenticated"
    allow: list[DeviceSelector] = []                 # пусто = все
    deny: list[DeviceSelector] = []
    tool_deny: list[ToolSelector] = []
    cross_device: Literal["allow", "origin_only", "deny"] = "allow"
    confirm: list[ConfirmRule] = []                  # какие вызовы требуют подтверждения пользователя
    max_description_chars: int = 300
    sanitize_descriptions: bool = True

class DeviceLimitsConfig(BaseModel):
    max_devices: int = 20
    max_tools_per_device: int = 30
    default_timeout: float = 15
    max_timeout: float = 60                          # зажимает таймаут из декларации
    max_parallel_per_device: int = 2
    max_result_chars: int = 4000
    retry: Literal["none", "safe_only"] = "none"     # физические действия не повторять

class DeviceOverride(BaseModel):
    select: DeviceSelector
    hidden: bool = False
    name: str | None; aliases: list[str] = []; description: str | None
    disable_tools: list[str] = []
    timeout: float | None; confirm: bool | None
```