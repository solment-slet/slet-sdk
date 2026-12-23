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