import ast
import json
import re

try:
    import yaml
except ImportError:  # pragma: no cover - JSON and Python literal fallback still work.
    yaml = None


def _append_unique(items, value):
    if value and value not in items:
        items.append(value)


def _last_int(value):
    match = re.search(r"(\d+)$", str(value))
    return match.group(1) if match else ""


def _strip_outer_quotes(value):
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def _short_value(value, limit=240):
    text = str(value).replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _load_mapping_text(raw):
    text = str(raw).strip()
    seen = set()
    last_error = None

    for _ in range(4):
        if text in seen:
            break
        seen.add(text)

        loaders = [
            ("JSON", json.loads),
            ("Python literal", ast.literal_eval),
        ]
        if yaml is not None:
            loaders.append(("YAML", yaml.safe_load))

        for _, loader in loaders:
            try:
                data = loader(text)
            except Exception as exc:
                last_error = exc
                continue

            if isinstance(data, str):
                stripped = data.strip()
                if stripped and stripped != text:
                    text = stripped
                    break
            else:
                return data
        else:
            stripped = _strip_outer_quotes(text)
            if stripped == text:
                break
            text = stripped
            continue
        continue

    message = (
        "Policy routes must be a JSON/YAML object mapping route keys to "
        "checkpoint paths or repo IDs"
    )
    if last_error is not None:
        message += f". Last parse error: {last_error}"
    message += f". Received: {_short_value(raw)}"
    raise ValueError(message)


def task_route_candidates(task):
    port_type = str(getattr(task, "port_type", "") or "").strip()
    target_module_name = str(getattr(task, "target_module_name", "") or "").strip()
    port_name = str(getattr(task, "port_name", "") or "").strip()

    candidates = []
    exact = (
        f"{target_module_name}/{port_name}" if target_module_name and port_name else ""
    )
    _append_unique(candidates, f"{port_type}/{exact}" if port_type and exact else "")
    _append_unique(candidates, exact)

    module_index = _last_int(target_module_name)
    port_index = _last_int(port_name)
    if port_type == "sc" and module_index:
        short_keys = (
            f"sc{module_index}",
            f"sc_{module_index}",
            f"sc_port_{module_index}_base",
            f"sc{module_index}_base",
        )
    elif module_index and port_index:
        short_keys = (
            f"m{module_index}_p{port_index}",
            f"m{module_index}p{port_index}",
            f"mount{module_index}_port{port_index}",
            f"mount{module_index}/port{port_index}",
        )
    else:
        short_keys = ()
    for key in short_keys:
        _append_unique(candidates, key)
        _append_unique(candidates, f"{port_type}/{key}" if port_type else "")

    _append_unique(candidates, target_module_name)
    _append_unique(candidates, port_type)
    return candidates


def parse_policy_routes(raw):
    if raw is None or str(raw).strip() == "":
        return {}

    data = _load_mapping_text(raw)
    if not isinstance(data, dict):
        raise ValueError(
            "Policy routes must be a JSON/YAML object. "
            f"Received {type(data).__name__}: {_short_value(raw)}"
        )

    routes = {}
    for key, value in data.items():
        route_key = str(key).strip()
        route_value = str(value).strip()
        if route_key and route_value:
            routes[route_key] = route_value
    return routes


def task_route_description(task):
    port_type = str(getattr(task, "port_type", "") or "").strip()
    target_module_name = str(getattr(task, "target_module_name", "") or "").strip()
    port_name = str(getattr(task, "port_name", "") or "").strip()
    return f"{target_module_name}/{port_name} (port_type={port_type})"


def select_policy_route(task, routes):
    candidates = task_route_candidates(task)
    for key in candidates:
        policy_path = routes.get(key, "")
        if policy_path:
            return key, policy_path

    available = ", ".join(sorted(routes)) or "<none>"
    tried = ", ".join(candidates)
    raise KeyError(
        f"No policy route for task {task_route_description(task)}. "
        f"Tried: {tried}. Available: {available}"
    )
