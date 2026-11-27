"""合法历史重放器。

重放是确定性的：给定一个事件序列（按规范次序或某个前缀/扩展），逐步更新
模拟状态。任何违反租约/读回规则的动作都抛出 :class:`ReplayError`，该序列
即不是合法历史。

关键规则（与任务说明一一对应）：

* 租约是半开区间树；``split`` 生成两个拆分后代，父节点转为内部节点。
* 同一页可被多个独立存活租约同时覆盖（双重覆盖）。
* ``revoke`` 只让目标节点及其拆分后代失效，兄弟租约不受影响；撤回提交后
  立刻对新读者生效（重放中提交即生效，持久化边界由 inspect/fence 层处理）。
* ``reuse`` 让单个页的代次加一，槽名可保持不变。
* 旧读回即便已获准，``readclose`` 时也必须满足：区间内每页代次与获准当时
  相同，且该读回持有独立留存标记；否则显式拒绝。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import Event

# 各 _apply_<kind> 处理器通过 getattr 按事件 kind 动态分发。

OPEN = "open"
DENIED = "denied"
ACCEPTED = "accepted"
REJECTED = "rejected"


class ReplayError(Exception):
    """事件序列无法构成合法历史。"""


@dataclass
class LeaseNode:
    lease_id: str
    slot: str
    lo: int
    hi: int
    parent: str | None
    alive: bool = True
    children: tuple[str, str] | None = None

    def covers(self, lo: int, hi: int) -> bool:
        return self.lo <= lo and hi <= self.hi


@dataclass
class Readback:
    readback_id: str
    lo: int
    hi: int
    status: str = OPEN
    granted_by: str | None = None
    gen_snapshot: dict[int, int] = field(default_factory=dict)
    open_event: str | None = None
    close_event: str | None = None


@dataclass
class ReplayState:
    initial_generation: int = 0
    leases: dict[str, LeaseNode] = field(default_factory=dict)
    generations: dict[int, int] = field(default_factory=dict)
    readbacks: dict[str, Readback] = field(default_factory=dict)
    retained: set[str] = field(default_factory=set)
    applied: list[str] = field(default_factory=list)

    # ---- 派生查询 -------------------------------------------------------

    def gen(self, page: int) -> int:
        return self.generations.get(page, self.initial_generation)

    def alive_leases_covering(self, lo: int, hi: int) -> list[LeaseNode]:
        return [
            node
            for node in self.leases.values()
            if node.alive and node.covers(lo, hi)
        ]

    def coverage_rows(self) -> list[dict[str, object]]:
        """verify 用：全部租约的区间覆盖投影。"""
        return [
            {
                "lease": node.lease_id,
                "slot": node.slot,
                "lo": node.lo,
                "hi": node.hi,
                "parent": node.parent,
                "alive": node.alive,
                "children": list(node.children) if node.children else [],
            }
            for node in sorted(self.leases.values(), key=lambda n: (n.lo, n.lease_id))
        ]

    def readback_rows(self) -> list[dict[str, object]]:
        return [
            {
                "readback": rb.readback_id,
                "lo": rb.lo,
                "hi": rb.hi,
                "status": rb.status,
                "granted_by": rb.granted_by,
                "retained": rb.readback_id in self.retained,
                "open_event": rb.open_event,
                "close_event": rb.close_event,
            }
            for rb in sorted(self.readbacks.values(), key=lambda r: r.readback_id)
        ]

    # ---- 事件应用 -------------------------------------------------------

    def apply(self, ev: Event) -> None:
        handler = getattr(self, f"_apply_{ev.kind}")
        handler(ev)
        self.applied.append(ev.id)

    def _apply_grant(self, ev: Event) -> None:
        assert ev.lo is not None and ev.hi is not None and ev.slot is not None
        if ev.lease is not None and ev.lease in self.leases:
            raise ReplayError(f"{ev.id}: 租约 id {ev.lease!r} 已存在")
        lease_id = ev.lease or ev.id
        if lease_id in self.leases:
            raise ReplayError(f"{ev.id}: 租约 id {lease_id!r} 已存在")
        self.leases[lease_id] = LeaseNode(
            lease_id=lease_id, slot=ev.slot, lo=ev.lo, hi=ev.hi, parent=None
        )

    def _apply_split(self, ev: Event) -> None:
        assert ev.lo is not None and ev.hi is not None
        parent = self.leases.get(ev.parent or "")
        if parent is None:
            raise ReplayError(f"{ev.id}: 待拆分租约 {ev.parent!r} 不存在")
        if not parent.alive:
            raise ReplayError(f"{ev.id}: 租约 {parent.lease_id!r} 已失效，不能再拆分")
        if parent.children is not None:
            raise ReplayError(f"{ev.id}: 租约 {parent.lease_id!r} 已拆分过")
        if not (parent.lo <= ev.lo < ev.hi <= parent.hi):
            raise ReplayError(
                f"{ev.id}: 拆分区间 [{ev.lo}, {ev.hi}) 超出父区间 "
                f"[{parent.lo}, {parent.hi})"
            )
        child_id = ev.lease or ev.id
        if child_id in self.leases:
            raise ReplayError(f"{ev.id}: 子租约 id {child_id!r} 已存在")
        sibling_id = f"{parent.lease_id}::sibling::{ev.id}"
        # 半开区间拆成前后两段：事件给出的 [lo, hi) 必须是父区间的一个前缀
        # 或后缀分段，另一段由父区间补集自动命名推出。
        if ev.lo == parent.lo and ev.hi < parent.hi:
            first, second = child_id, sibling_id
            first_range, second_range = (ev.lo, ev.hi), (ev.hi, parent.hi)
        elif ev.hi == parent.hi and ev.lo > parent.lo:
            first, second = sibling_id, child_id
            first_range, second_range = (parent.lo, ev.lo), (ev.lo, ev.hi)
        else:
            raise ReplayError(
                f"{ev.id}: 拆分必须切出父区间的一个前缀或后缀分段"
            )
        parent.alive = False
        parent.children = (first, second)
        for cid, (lo, hi) in ((first, first_range), (second, second_range)):
            self.leases[cid] = LeaseNode(
                lease_id=cid,
                slot=parent.slot,
                lo=lo,
                hi=hi,
                parent=parent.lease_id,
            )

    def _apply_revoke(self, ev: Event) -> None:
        node = self.leases.get(ev.lease or "")
        if node is None:
            raise ReplayError(f"{ev.id}: 撤回目标 {ev.lease!r} 不存在")
        subtree = self._subtree(node.lease_id)
        if not any(n.alive for n in subtree):
            raise ReplayError(
                f"{ev.id}: 租约 {node.lease_id} 及其后代均已撤回，重复撤回非法"
            )
        for n in subtree:
            n.alive = False

    def _subtree(self, lease_id: str) -> list[LeaseNode]:
        node = self.leases[lease_id]
        out = [node]
        if node.children:
            for cid in node.children:
                out.extend(self._subtree(cid))
        return out

    def _apply_reuse(self, ev: Event) -> None:
        assert ev.page is not None
        self.generations[ev.page] = self.gen(ev.page) + 1

    def _apply_readopen(self, ev: Event) -> None:
        assert ev.lo is not None and ev.hi is not None and ev.readback is not None
        if ev.readback in self.readbacks:
            raise ReplayError(f"{ev.id}: 读回 {ev.readback!r} 重复申请")
        covers = self.alive_leases_covering(ev.lo, ev.hi)
        rb = Readback(
            readback_id=ev.readback,
            lo=ev.lo,
            hi=ev.hi,
            open_event=ev.id,
            gen_snapshot={p: self.gen(p) for p in range(ev.lo, ev.hi)},
        )
        if covers:
            # 多个独立租约双重覆盖时任一即可批准；按 id 取确定性的一个。
            rb.status = OPEN
            rb.granted_by = sorted(n.lease_id for n in covers)[0]
        else:
            rb.status = DENIED
        self.readbacks[ev.readback] = rb

    def _apply_retain(self, ev: Event) -> None:
        assert ev.readback is not None
        rb = self.readbacks.get(ev.readback)
        if rb is None:
            raise ReplayError(f"{ev.id}: 留存标记引用未知读回 {ev.readback!r}")
        if rb.status != OPEN:
            raise ReplayError(
                f"{ev.id}: 读回 {ev.readback!r} 状态为 {rb.status}，不能登记留存标记"
            )
        if ev.readback in self.retained:
            raise ReplayError(f"{ev.id}: 读回 {ev.readback!r} 已持有留存标记")
        self.retained.add(ev.readback)

    def _apply_release(self, ev: Event) -> None:
        assert ev.readback is not None
        if ev.readback not in self.retained:
            raise ReplayError(
                f"{ev.id}: 读回 {ev.readback!r} 没有可丢弃的留存标记"
            )
        self.retained.discard(ev.readback)

    def _apply_readclose(self, ev: Event) -> None:
        assert ev.readback is not None
        rb = self.readbacks.get(ev.readback)
        if rb is None:
            raise ReplayError(f"{ev.id}: 完结引用未知读回 {ev.readback!r}")
        if rb.status in (ACCEPTED, REJECTED):
            raise ReplayError(
                f"{ev.id}: 读回 {ev.readback!r} 已完结（{rb.status}），不能重复完结"
            )
        rb.close_event = ev.id
        if rb.status == DENIED:
            rb.status = REJECTED
            return
        same_generation = all(
            self.gen(page) == snap for page, snap in rb.gen_snapshot.items()
        )
        if same_generation and ev.readback in self.retained:
            rb.status = ACCEPTED
        else:
            rb.status = REJECTED


def replay_events(events: list[Event] | tuple[Event, ...], initial_generation: int = 0) -> ReplayState:
    """按给定顺序重放事件；非法则抛 :class:`ReplayError`。"""
    state = ReplayState(initial_generation=initial_generation)
    for ev in events:
        state.apply(ev)
    return state


def replay_case(case) -> ReplayState:
    """重放 CASE 的完整规范历史（含全部可选事件）。"""
    from .model import canonical_order

    return replay_events(canonical_order(case.events), case.initial_generation)
