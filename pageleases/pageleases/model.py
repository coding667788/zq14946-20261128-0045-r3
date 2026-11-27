"""CASE 文档模型与加载器。

CASE 是纯数据 JSON，整数页号可达十亿（Python int 无压力），事务最多 20 个、
已声明栅栏点至多 18 个。所有事件都带显式 ``seq``（同一进程内的逻辑次序），
事件 id 仅用于引用与决胜，不隐含次序；seq 相同时按 id 决定规范次序。

事件种类（全部为半开整数区间 ``[lo, hi)``，``lo < hi``）：

grant      发放一个根租约，覆盖 [lo, hi)，槽名 slot 可复用。
split      把存活租约 parent 拆成两个互不相交的子区间，父节点不再可发新读回。
revoke     撤回租约节点及其全部拆分后代；提交后立即对新读者生效。
reuse      页复用：目标页代次加一，槽名可保持不变。
readopen   申请读回；被任一存活覆盖租约批准则 open，否则 denied。
retain     为已获准读回登记一个独立留存标记（与租约生命周期解耦）。
release    撤回/丢弃一个独立留存标记。
readclose  尝试完成读回；同代次且留存标记齐备才成功，否则显式拒绝。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# 事件种类（字符串常量，便于 JSON 直接落盘）。
GRANT = "grant"
SPLIT = "split"
REVOKE = "revoke"
REUSE = "reuse"
READOPEN = "readopen"
RETAIN = "retain"
RELEASE = "release"
READCLOSE = "readclose"

EVENT_KINDS = frozenset(
    {GRANT, SPLIT, REVOKE, REUSE, READOPEN, RETAIN, RELEASE, READCLOSE}
)
RANGE_KINDS = frozenset({GRANT, SPLIT})
PAGE_KINDS = frozenset({REUSE})

# 硬上限：未排序事务最多 20 个（事件总数上限，含全部可选事件）。
MAX_EVENTS = 20
# 已声明栅栏插入点至多 18 个。
MAX_FENCE_POINTS = 18
# 可选事件枚举上限：2^k 个可能世界，k 过大直接拒绝该 CASE。
MAX_OPTIONAL_GROUPS = 16


class CaseError(ValueError):
    """CASE 文档结构或声明本身不合法（与历史重放是否合法无关）。"""


@dataclass(frozen=True)
class Event:
    """一条显式日志事件。"""

    id: str
    kind: str
    seq: int
    lo: int | None = None
    hi: int | None = None
    page: int | None = None
    slot: str | None = None
    lease: str | None = None
    parent: str | None = None
    readback: str | None = None
    optional: bool = False
    note: str | None = None


@dataclass(frozen=True)
class Checkpoint:
    """检查点：durable 是该点已跨过持久化边界的事件 id 集合。"""

    name: str
    durable: tuple[str, ...]


@dataclass(frozen=True)
class FailPoint:
    """允许的断电点：故障发生时 survive 集合内的事件已经持久化。"""

    name: str
    survive: tuple[str, ...]


@dataclass(frozen=True)
class FencePoint:
    """已声明的持久化栅栏插入点；放置栅栏后 force 事件强制落盘。"""

    id: str
    cost: int
    force: str


@dataclass(frozen=True)
class Case:
    name: str
    events: tuple[Event, ...]
    checkpoints: tuple[Checkpoint, ...] = ()
    failpoints: tuple[FailPoint, ...] = ()
    fence_points: tuple[FencePoint, ...] = ()
    fence_targets: tuple[str, ...] = ()
    initial_generation: int = 0

    def event(self, event_id: str) -> Event:
        for ev in self.events:
            if ev.id == event_id:
                return ev
        raise CaseError(f"CASE {self.name}: 未声明的事件 id {event_id!r}")

    def by_id(self) -> dict[str, Event]:
        return {ev.id: ev for ev in self.events}


def canonical_order(events: tuple[Event, ...] | list[Event]) -> tuple[Event, ...]:
    """规范线性次序：seq 升序，平手按事件 id 字典序。"""
    return tuple(sorted(events, key=lambda e: (e.seq, e.id)))


def _require(obj: dict, key: str, ev_id: str, types: tuple[type, ...]) -> object:
    if key not in obj:
        raise CaseError(f"事件 {ev_id!r}: 缺少必填字段 {key!r}")
    value = obj[key]
    if not isinstance(value, types):
        names = "/".join(t.__name__ for t in types)
        raise CaseError(f"事件 {ev_id!r}: 字段 {key!r} 类型应为 {names}")
    return value


def _parse_event(obj: object) -> Event:
    if not isinstance(obj, dict):
        raise CaseError("events 中的每项都必须是 JSON 对象")
    ev_id = str(_require(obj, "id", "<?>", (str,)))
    kind = str(_require(obj, "id", ev_id, (str,)))
    kind = str(_require(obj, "kind", ev_id, (str,)))
    if kind not in EVENT_KINDS:
        raise CaseError(f"事件 {ev_id!r}: 未知 kind {kind!r}")
    seq = _require(obj, "seq", ev_id, (int,))
    assert isinstance(seq, int)
    if isinstance(seq, bool):
        raise CaseError(f"事件 {ev_id!r}: seq 不能是布尔值")

    def opt_int(key: str) -> int | None:
        if key not in obj or obj[key] is None:
            return None
        value = obj[key]
        if not isinstance(value, int) or isinstance(value, bool):
            raise CaseError(f"事件 {ev_id!r}: {key!r} 必须是整数")
        return value

    def opt_str(key: str) -> str | None:
        if key not in obj or obj[key] is None:
            return None
        value = obj[key]
        if not isinstance(value, str):
            raise CaseError(f"事件 {ev_id!r}: {key!r} 必须是字符串")
        return value

    ev = Event(
        id=ev_id,
        kind=kind,
        seq=seq,
        lo=opt_int("lo"),
        hi=opt_int("hi"),
        page=opt_int("page"),
        slot=opt_str("slot"),
        lease=opt_str("lease"),
        parent=opt_str("parent"),
        readback=opt_str("readback"),
        optional=bool(obj.get("optional", False)),
        note=opt_str("note"),
    )

    if kind in RANGE_KINDS:
        if ev.lo is None or ev.hi is None:
            raise CaseError(f"事件 {ev_id!r}: {kind} 需要半开区间 [lo, hi)")
        if ev.lo >= ev.hi:
            raise CaseError(f"事件 {ev_id!r}: 半开区间要求 lo < hi")
    if kind in PAGE_KINDS and ev.page is None:
        raise CaseError(f"事件 {ev_id!r}: {kind} 需要 page")
    if kind == GRANT and not ev.slot:
        raise CaseError(f"事件 {ev_id!r}: grant 需要 slot")
    if kind == SPLIT and (not ev.parent or not ev.lease):
        raise CaseError(f"事件 {ev_id!r}: split 需要 parent 与新子租约 lease")
    if kind == REVOKE and not ev.lease:
        raise CaseError(f"事件 {ev_id!r}: revoke 需要 lease")
    if kind in (READOPEN, RETAIN, RELEASE, READCLOSE) and not ev.readback:
        raise CaseError(f"事件 {ev_id!r}: {kind} 需要 readback 引用")
    if kind == READOPEN and (ev.lo is None or ev.hi is None):
        raise CaseError(f"事件 {ev_id!r}: readopen 需要申请区间 [lo, hi)")
    return ev


def load_case(path: str | Path) -> Case:
    """从 JSON 文件加载并做结构性校验。"""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        doc = json.load(fh)
    return case_from_dict(doc, source=str(path))


def case_from_dict(doc: object, source: str = "<dict>") -> Case:
    if not isinstance(doc, dict):
        raise CaseError(f"{source}: CASE 根必须是 JSON 对象")
    name = doc.get("name", source)
    if not isinstance(name, str):
        raise CaseError(f"{source}: name 必须是字符串")

    raw_events = doc.get("events", [])
    if not isinstance(raw_events, list) or not raw_events:
        raise CaseError(f"CASE {name}: events 必须是非空数组")
    if len(raw_events) > MAX_EVENTS:
        raise CaseError(f"CASE {name}: 事件总数 {len(raw_events)} 超过上限 {MAX_EVENTS}")
    events = canonical_order(tuple(_parse_event(item) for item in raw_events))

    seen: set[str] = set()
    for ev in events:
        if ev.id in seen:
            raise CaseError(f"CASE {name}: 事件 id 重复 {ev.id!r}")
        seen.add(ev.id)
    ids = set(seen)

    # 租约 id 空间：grant/split 显式命名的租约，以及 split 自动补出的兄弟节点。
    lease_ids: set[str] = set()
    for ev in events:
        if ev.kind == GRANT:
            lease_ids.add(ev.lease or ev.id)
        elif ev.kind == SPLIT:
            assert ev.parent is not None
            lease_ids.add(ev.lease or ev.id)
            lease_ids.add(f"{ev.parent}::sibling::{ev.id}")
    collision = ids & lease_ids
    if collision:
        raise CaseError(f"CASE {name}: 租约 id 与事件 id 冲突: {sorted(collision)}")
    reference_ids = ids | lease_ids

    # 引用完整性。
    for ev in events:
        if ev.parent and ev.parent not in reference_ids:
            raise CaseError(f"事件 {ev.id}: 未知 parent {ev.parent!r}")
        if ev.kind == REVOKE and ev.lease not in reference_ids:
            raise CaseError(f"事件 {ev.id}: 未知撤回目标 {ev.lease!r}")
        if ev.readback:
            opens = [e for e in events if e.kind == READOPEN and e.readback == ev.readback]
            if not opens:
                raise CaseError(
                    f"事件 {ev.id}: 读回 {ev.readback!r} 没有对应的 readopen 事件"
                )

    checkpoints: list[Checkpoint] = []
    for cp in doc.get("checkpoints", []) or []:
        durable = tuple(cp["durable"]) if isinstance(cp, dict) else cp
        cp_name = cp.get("name") if isinstance(cp, dict) else None
        missing = [x for x in durable if x not in ids]
        if missing:
            raise CaseError(f"检查点 {cp_name}: 引用了未知事件 {missing}")
        checkpoints.append(Checkpoint(cp_name, durable))

    failpoints: list[FailPoint] = []
    for fp in doc.get("failpoints", []) or []:
        survive = tuple(fp["survive"]) if isinstance(fp, dict) else fp
        fp_name = fp.get("name") if isinstance(fp, dict) else None
        missing = [x for x in survive if x not in ids]
        if missing:
            raise CaseError(f"断电点 {fp_name}: 引用了未知事件 {missing}")
        failpoints.append(FailPoint(fp_name, survive))

    fence_points: list[FencePoint] = []
    for fp in doc.get("fence_points", []) or []:
        if not isinstance(fp, dict) or not all(
            isinstance(fp.get(k), str) for k in ("id", "force")
        ) or not isinstance(fp.get("cost"), int):
            raise CaseError("fence_points 项需要字符串 id/force 与整数 cost")
        if fp["force"] not in ids:
            raise CaseError(f"栅栏点 {fp['id']}: force 引用未知事件 {fp['force']!r}")
        if fp["cost"] < 0:
            raise CaseError(f"栅栏点 {fp['id']}: cost 不能为负")
        fence_points.append(FencePoint(fp["id"], fp["cost"], fp["force"]))
    if len(fence_points) > MAX_FENCE_POINTS:
        raise CaseError(
            f"CASE {name}: 栅栏点 {len(fence_points)} 个，超过上限 {MAX_FENCE_POINTS}"
        )
    fp_ids = [p.id for p in fence_points]
    if len(set(fp_ids)) != len(fp_ids):
        raise CaseError(f"CASE {name}: 栅栏点 id 重复")

    targets = tuple(doc.get("fence_targets", []) or ())
    if not all(isinstance(x, str) for x in targets):
        raise CaseError("fence_targets 必须是读回 id 字符串数组")
    open_rbs = {e.readback for e in events if e.kind == READOPEN}
    unknown = [t for t in targets if t not in open_rbs]
    if unknown:
        raise CaseError(f"fence_targets 引用未知读回: {unknown}")

    initial_generation = doc.get("initial_generation", 0)
    if not isinstance(initial_generation, int) or isinstance(initial_generation, bool):
        raise CaseError("initial_generation 必须是整数")
    if initial_generation < 0:
        raise CaseError("initial_generation 不能为负")

    case = Case(
        name=name,
        events=events,
        checkpoints=tuple(checkpoints),
        failpoints=tuple(failpoints),
        fence_points=tuple(fence_points),
        fence_targets=targets,
        initial_generation=initial_generation,
    )
    _validate_persistence_sets(case)
    return case


def _validate_persistence_sets(case: Case) -> None:
    """持久化集合必须对规范次序前缀封闭（明确边界，不允许“洞”）。

    规则：若某个必选事件已持久化，则规范次序中位于它之前的**全部必选事件**
    都必须持久化；可选事件可自由缺席。
    """
    ordered_ids = [ev.id for ev in case.events]
    optional_ids = {ev.id for ev in case.events if ev.optional}
    required_before: dict[str, set[str]] = {}
    seen_required: set[str] = set()
    for eid in ordered_ids:
        required_before[eid] = set(seen_required)
        if eid not in optional_ids:
            seen_required.add(eid)

    def check(ids: tuple[str, ...], label: str) -> None:
        have = set(ids)
        for eid in have:
            missing = required_before[eid] - have
            if missing:
                raise CaseError(
                    f"{label}: 事件 {eid!r} 已持久化，但更早的必选事件 "
                    f"{sorted(missing)} 尚未持久化，边界不封闭"
                )

    for cp in case.checkpoints:
        check(cp.durable, f"检查点 {cp.name}")
    for fp in case.failpoints:
        check(fp.survive, f"断电点 {fp.name}")
