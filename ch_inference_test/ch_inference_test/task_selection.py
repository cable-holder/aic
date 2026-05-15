import re
from dataclasses import dataclass

from ch_milestones.config.task_options import ALL_VALUE, AUTO_VALUE, infer_port_type


@dataclass(frozen=True)
class TaskSelection:
    port_type: str = AUTO_VALUE
    target_module_name: str = ALL_VALUE
    port_name: str = ALL_VALUE


def parse_task_selection(value: str) -> TaskSelection:
    raw = str(value or "").strip()
    lowered = raw.lower().replace("-", "_")
    if lowered in ("", ALL_VALUE, "*"):
        return TaskSelection()
    if lowered in ("sfp", "sc"):
        return TaskSelection(port_type=lowered)

    match = re.fullmatch(r"m(?:ount)?(\d+)[_/]?p(?:ort)?(\d+)", lowered)
    if match:
        module_index, port_index = (int(group) for group in match.groups())
        if not 0 <= module_index <= 4:
            raise ValueError("SFP mount index must be between 0 and 4")
        if port_index not in (0, 1):
            raise ValueError("SFP port index must be 0 or 1")
        return TaskSelection(
            port_type="sfp",
            target_module_name=f"nic_card_mount_{module_index}",
            port_name=f"sfp_port_{port_index}",
        )

    match = re.fullmatch(r"mount(\d+)[_/]port(\d+)", lowered)
    if match:
        module_index, port_index = (int(group) for group in match.groups())
        if not 0 <= module_index <= 4:
            raise ValueError("SFP mount index must be between 0 and 4")
        if port_index not in (0, 1):
            raise ValueError("SFP port index must be 0 or 1")
        return TaskSelection(
            port_type="sfp",
            target_module_name=f"nic_card_mount_{module_index}",
            port_name=f"sfp_port_{port_index}",
        )

    match = re.fullmatch(r"sc(?:_?port)?_?(\d+)(?:_?base)?", lowered)
    if match:
        index = int(match.group(1))
        if index not in (0, 1):
            raise ValueError("SC port index must be 0 or 1")
        return TaskSelection(
            port_type="sc",
            target_module_name=f"sc_port_{index}",
            port_name="sc_port_base",
        )

    parts = raw.split("/")
    if len(parts) == 2:
        target_module_name, port_name = parts
        return TaskSelection(
            port_type=infer_port_type(target_module_name, port_name),
            target_module_name=target_module_name,
            port_name=port_name,
        )
    if len(parts) == 3:
        port_type, target_module_name, port_name = parts
        return TaskSelection(
            port_type=port_type,
            target_module_name=target_module_name,
            port_name=port_name,
        )

    raise ValueError(
        "task must be one of: all, sfp, sc, m4_p1, m4p1, mount4/port1, "
        "sc0, sc1, target_module/port, or port_type/target_module/port"
    )
