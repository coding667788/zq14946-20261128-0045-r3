"""检查点投影：可能世界枚举、四态判定、最短因果前缀、可重放扩展。

输入的分段日志在检查点上给出已持久化事件集合（对规范次序前缀封闭，可选
事件可缺席）。检查点之后的事件分两类：

* 必选的未决事件：在每个可能世界里都必须按序重放；
* 可选事件（``"optional": true``）：模拟“提交了但断电时可能没落盘”的更新，
  独立枚举其去留，每个子集连同全部必选事件重放，合法者构成一个可能世界。

只接受能扩展成完整合法历史的解释：任何子集重放失败都直接丢弃该世界；若
没有任何合法世界，检查点上所有读回都判 ``NO_LEGAL``。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from . import AMBIGUOUS, MUST_ACCEPT, MUST_REJECT, NO_LEGAL
from .model import (
    Case,
    Event,
    READCLOSE,
    READOPEN,
    canonical_order,
)
from .replay import (
    ACCEPTED,
    DENIED,
    OPEN,
    REJECTED,
    ReplayError,
    replay_events,
)

# 四态中文标签（CLI 渲染用；机器输出保留英文 token）。
VERDICT_LABELS = {
    MUST_ACCEPT: "必准",
    MUST_REJECT: "必拒",
    AMBIGUOUS: "歧义",
    NO_LEGAL: "无合法历史",
}


@dataclass(frozen=True)
class World:
    """一个可能世界：可见事件 + 某个可选子集 + 全部必选未决事件。"""

    included_optional: tuple[str, ...]
    extension: tuple[Event, ...]
    state: object


def _split_pending(case: Case, durable: Iterable[str]) -> tuple[list[Event], list[Event], list[Event]]:
    durable_set = set(durable)
    visible: list[Event] = []
    pending_required: list[Event] = []
    pending_optional: list[Event] = []
    for ev in case.events:
        if ev.id in durable_set:
            visible.append(ev)
        elif ev.optional:
            pending_optional.append(ev)
        else:
            pending_required.append(ev)
    return visible, pending_required, pending_optional


def enumerate_worlds(case: Case, durable: Iterable[str]) -> tuple[list[World], list[Event]]:
    """枚举检查点上的全部合法可能世界，返回 (世界列表, 可见事件)。"""
    visible, pending_required, pending_optional = _split_pending(case, durable)
    from .model import MAX_OPTIONAL_GROUPS

    if len(pending_optional) > MAX_OPTIONAL_GROUPS:
        raise ValueError(
            f"可选事件 {len(pending_optional)} 个，超过枚举上限 {MAX_OPTIONAL_GROUPS}"
        )

    # 可见前缀自身必须先能合法重放。
    try:
        replay_events(visible, case.initial_generation)
    except ReplayError:
        return [], visible

    worlds: list[World] = []
    optional = canonical_order(tuple(pending_optional))
    required = tuple(pending_required)
    for k in range(len(optional) + 1):
        for picked in combinations(optional, k):
            picked_ids = {ev.id for ev in picked}
            extension = canonical_order(required + picked)
            try:
                state = replay_events(visible + list(extension), case.initial_generation)
            except ReplayError:
                continue
            worlds.append(
                World(
                    included_optional=tuple(ev.id for ev in picked),
                    extension=extension,
                    state=state,
                )
            )
    # 规范决胜：先按包含的可选事件数量，再按 id 元组字典序。
    worlds.sort(key=lambda w: (len(w.included_optional), w.included_optional))
    return worlds, visible


def _verdict(readback_id: str, worlds: list[World], visible: list[Event]) -> str:
    if not worlds:
        return NO_LEGAL
    visible_open = {
        ev.readback
        for ev in visible
        if ev.kind == READOPEN and ev.readback == readback_id
    }
    if not visible_open:
        # readopen 本身尚未持久化：该读回还没进入检查点投影，交由上层标记
        # 为 NOT_VISIBLE，不参与四态。
        return "NOT_VISIBLE"
    finals = {w.state.readbacks[readback_id].status for w in worlds}
    accepted = ACCEPTED in finals
    settled = OPEN not in finals and DENIED not in finals
    if not settled:
        # 至少一个合法世界里读回尚未完结：完结事件还没跨过持久化边界，
        # 终态未定；只要还存在接受可能就是歧义，否则也是歧义（可能永不完结）。
        return AMBIGUOUS
    if accepted:
        # 所有世界都已完结：全部接受则必准，否则歧义。
        return MUST_ACCEPT if finals <= {ACCEPTED} else AMBIGUOUS
    # 所有可能世界都已完结且无一接受：必拒。
    return MUST_REJECT


def _causal_cone(case: Case, readback_id: str) -> list[str]:
    """结构性因果锥：读回直接/间接引用到的全部事件 id（与世界无关）。"""
    by_id = case.by_id()
    cone: set[str] = set()
    stack = [
        ev
        for ev in case.events
        if ev.readback == readback_id
        or (ev.kind == READCLOSE and ev.readback == readback_id)
    ]
    while stack:
        ev = stack.pop()
        if ev.id in cone:
            continue
        cone.add(ev.id)
        if ev.parent and ev.parent in by_id:
            stack.append(by_id[ev.parent])
    ordered = [ev for ev in case.events if ev.id in cone]
    return [ev.id for ev in ordered]


def _shortest_prefix(
    case: Case,
    checkpoint_durable: list[str],
    readback_id: str,
    target_verdict: str,
) -> list[str]:
    """规范最短因果前缀：在可见事件序列上找产生同一判定的最短前缀。

    前缀必须包含该读回的 readopen；扫描时只考虑检查点上确实可见的事件，
    并要求该前缀仍能扩展出合法世界（判定不是 NO_LEGAL，除非目标就是它）。
    """
    visible, _, _ = _split_pending(case, checkpoint_durable)
    cone = set(_causal_cone(case, readback_id))
    best: list[str] | None = None
    for i, ev in enumerate(visible, start=1):
        prefix = visible[:i]
        ids = {e.id for e in prefix}
        if readback_id not in {
            e.readback for e in prefix if e.kind == READOPEN
        }:
            continue
        if not cone.issubset(ids):
            # 因果锥未齐：完结/留存等关键事件尚不可见，不可能得到终态判定。
            if target_verdict != NO_LEGAL:
                continue
        worlds, _ = enumerate_worlds(case, ids)
        if _verdict(readback_id, worlds, prefix) == target_verdict:
            best = [e.id for e in prefix]
            break
    if best is None:
        # 兜底：完整可见序列本身（target_verdict 由调用方保证匹配）。
        best = [e.id for e in visible]
    return best


def _extension_witness(
    worlds: list[World], readback_id: str, want_accept: bool
) -> dict[str, object] | None:
    for world in worlds:
        rb = world.state.readbacks.get(readback_id)
        if rb is None:
            continue
        ok = rb.status == ACCEPTED if want_accept else rb.status in (REJECTED, DENIED)
        if ok:
            return {
                "included_optional": list(world.included_optional),
                "events": [ev.id for ev in world.extension],
                "final_status": rb.status,
                "granted_by": rb.granted_by,
                "retained": readback_id in world.state.retained,
            }
    return None


def inspect_checkpoint(case: Case, checkpoint_name: str, durable: Iterable[str]) -> dict[str, object]:
    worlds, visible = enumerate_worlds(case, durable)
    readback_ids = sorted(
        {ev.readback for ev in case.events if ev.kind == READOPEN and ev.readback}
    )
    rows: list[dict[str, object]] = []
    for rb_id in readback_ids:
        verdict = _verdict(rb_id, worlds, visible)
        if verdict == "NOT_VISIBLE":
            rows.append(
                {
                    "readback": rb_id,
                    "verdict": "NOT_VISIBLE",
                    "label": "尚未进入投影",
                    "visible": False,
                    "shortest_causal_prefix": [],
                    "replayable_extension": {
                        "accept_witness": _extension_witness(worlds, rb_id, True),
                        "reject_witness": _extension_witness(worlds, rb_id, False),
                    },
                }
            )
            continue
        row: dict[str, object] = {
            "readback": rb_id,
            "verdict": verdict,
            "label": VERDICT_LABELS[verdict],
            "visible": True,
            "shortest_causal_prefix": _shortest_prefix(
                case, list(durable), rb_id, verdict
            ),
            "replayable_extension": {
                "accept_witness": _extension_witness(worlds, rb_id, True),
                "reject_witness": _extension_witness(worlds, rb_id, False),
            },
        }
        rows.append(row)
    return {
        "checkpoint": checkpoint_name,
        "legal_worlds": len(worlds),
        "visible_events": [ev.id for ev in visible],
        "readbacks": rows,
    }


def inspect_case(case: Case) -> dict[str, object]:
    """枚举全部检查点投影；无检查点时以“完整日志”为单一投影。"""
    from .model import Checkpoint

    if case.checkpoints:
        checkpoints = case.checkpoints
    else:
        checkpoints = (
            Checkpoint("full", tuple(ev.id for ev in case.events)),
        )
    return {
        "case": case.name,
        "tool": "pageleases",
        "checkpoints": [
            inspect_checkpoint(case, cp.name, cp.durable) for cp in checkpoints
        ],
    }
