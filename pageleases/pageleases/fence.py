"""fence：持久化栅栏的最便宜选点。

每个已声明栅栏点位于某个事件之后；在该点放置栅栏会强制其 ``force`` 事件在
对应断电点之前落盘。对每个允许故障点，栅栏能把幸存前缀推进到“自然幸存集合
∪ 被强制事件”（仍受规范次序前缀封闭约束）。

要求：``fence_targets`` 中的每个读回，在每个允许故障下都满足持久化边界，
并且至少存在一个能把该读回完结为 ACCEPTED 的合法历史（可选事件枚举）。

选点是规模不超过 18 的带权集合覆盖，直接枚举全部 2^n 子集，按
（总费用, 栅栏数量, id 元组字典序）决胜，结果规范且可复现。
"""

from __future__ import annotations

from itertools import combinations

from .inspect import enumerate_worlds
from .model import Case, FencePoint
from .replay import ACCEPTED


class FenceError(ValueError):
    """栅栏问题无解或声明不合法。"""


def _prefix_closed_ids(case: Case, seed: set[str]) -> list[str]:
    """把事件 id 集合补成对规范次序前缀封闭的幸存事件列表。

    取 seed 中最大的事件位置 k：位置 <=k 的必选事件全部幸存，可选事件仅在
    被显式包含（自然幸存或被栅栏强制）时幸存。
    """
    ordered = case.events
    positions = {ev.id: i for i, ev in enumerate(ordered)}
    if not seed:
        return []
    max_pos = max(positions[x] for x in seed)
    out: list[str] = []
    for i in range(max_pos + 1):
        ev = ordered[i]
        if ev.optional and ev.id not in seed:
            continue
        out.append(ev.id)
    return out


def _boundary_satisfied(case: Case, survived_ids: list[str], readback_id: str) -> bool:
    """故障边界检查：幸存前缀的每个合法世界里，目标读回都已 ACCEPTED 完结。

    这同时满足两项要求：(1) 完成工作流所需的 readopen/retain/readclose 都已
    持久化（边界）；(2) 至少存在一个能完成工作流的合法历史。
    """
    worlds, visible = enumerate_worlds(case, survived_ids)
    if not worlds:
        return False
    visible_open = {
        ev.readback for ev in visible if ev.kind == "readopen" and ev.readback == readback_id
    }
    if not visible_open:
        return False
    return all(
        (rb := world.state.readbacks.get(readback_id)) is not None
        and rb.status == ACCEPTED
        for world in worlds
    )


def _survived_with_fences(
    case: Case, natural: set[str], chosen_points: tuple[FencePoint, ...]
) -> list[str]:
    seed = set(natural)
    for point in chosen_points:
        seed.add(point.force)
    return _prefix_closed_ids(case, seed)


def solve_fences(case: Case) -> dict[str, object]:
    if not case.failpoints:
        raise FenceError(f"CASE {case.name}: 没有声明允许断电点，fence 无的放矢")
    if not case.fence_targets:
        raise FenceError(f"CASE {case.name}: 没有声明 fence_targets")

    points = case.fence_points
    n = len(points)

    # 先验证“全栅栏”下每个故障点都可行，否则整体无解。
    infeasible: list[str] = []
    for fp in case.failpoints:
        full_survived = _survived_with_fences(case, set(fp.survive), points)
        for rb_id in case.fence_targets:
            if not _boundary_satisfied(case, full_survived, rb_id):
                infeasible.append(f"{fp.name}/{rb_id}")
    if infeasible:
        raise FenceError(
            "即便放置全部栅栏，以下故障/读回组合仍不满足边界或无合法完成历史: "
            + ", ".join(infeasible)
        )

    def feasible(chosen: tuple[FencePoint, ...]) -> bool:
        for fp in case.failpoints:
            survived = _survived_with_fences(case, set(fp.survive), chosen)
            for rb_id in case.fence_targets:
                if not _boundary_satisfied(case, survived, rb_id):
                    return False
        return True

    best: tuple[FencePoint, ...] | None = None
    best_key: tuple[int, int, tuple[str, ...]] | None = None
    examined = 0
    for k in range(n + 1):
        for combo in combinations(points, k):
            examined += 1
            if not feasible(combo):
                continue
            key = (
                sum(p.cost for p in combo),
                len(combo),
                tuple(sorted(p.id for p in combo)),
            )
            if best_key is None or key < best_key:
                best_key = key
                best = combo

    assert best is not None  # 全栅栏可行已保证至少有解。
    chosen_ids = [p.id for p in best]
    detail = []
    for fp in case.failpoints:
        survived = _survived_with_fences(case, set(fp.survive), best)
        detail.append(
            {
                "failpoint": fp.name,
                "survived": survived,
                "targets": {
                    rb_id: _boundary_satisfied(case, survived, rb_id)
                    for rb_id in case.fence_targets
                },
            }
        )

    return {
        "case": case.name,
        "subsets_examined": examined,
        "baseline_without_fences_feasible": feasible(()),
        "selected": chosen_ids,
        "total_cost": best_key[0],
        "fence_count": best_key[1],
        "per_failpoint": detail,
    }
