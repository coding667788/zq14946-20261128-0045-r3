"""verify：从原事件复算并核对证书。

复算内容覆盖任务要求的四个方面：

1. 页区间覆盖：重放完整规范历史，导出全部租约节点的半开区间与存活状态；
2. 代次：逐页复算 ``reuse`` 后的页代次；
3. 提交：重放读回的获准/拒绝/完成状态以及留存标记；
4. 最短性：对每个检查点重新枚举可能世界与四态，并复算规范最短因果前缀，
   与证书中声明的前缀逐字节比较。
"""

from __future__ import annotations

import json
from pathlib import Path

from .inspect import inspect_case
from .model import Case
from .replay import ReplayError, replay_case

CERT_SCHEMA_VERSION = 1


def build_cert(case: Case) -> dict[str, object]:
    """由 CASE 重新生成一份完整证书（供 inspect --emit-cert 与测试夹具使用）。"""
    try:
        state = replay_case(case)
    except ReplayError as exc:
        full_history: dict[str, object] = {"legal": False, "error": str(exc)}
    else:
        full_history = {
            "legal": True,
            "applied": list(state.applied),
            "coverage": state.coverage_rows(),
            "generations": {
                str(page): state.gen(page)
                for page in sorted(set(state.generations) | _all_pages(state))
            },
            "readbacks": state.readback_rows(),
        }
    projection = inspect_case(case)
    checkpoints = []
    for cp in projection["checkpoints"]:
        checkpoints.append(
            {
                "checkpoint": cp["checkpoint"],
                "legal_worlds": cp["legal_worlds"],
                "readbacks": [
                    {
                        "readback": row["readback"],
                        "verdict": row["verdict"],
                        "visible": row["visible"],
                        "shortest_causal_prefix": row["shortest_causal_prefix"],
                    }
                    for row in cp["readbacks"]
                ],
            }
        )
    return {
        "tool": "pageleases",
        "schema_version": CERT_SCHEMA_VERSION,
        "case": case.name,
        "full_history": full_history,
        "checkpoints": checkpoints,
    }


def _all_pages(state) -> set[int]:
    pages: set[int] = set()
    for node in state.leases.values():
        pages.update(range(node.lo, node.hi))
    for rb in state.readbacks.values():
        pages.update(range(rb.lo, rb.hi))
    return pages


def load_cert(path: str | Path) -> dict[str, object]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cert = json.load(fh)
    if not isinstance(cert, dict):
        raise ValueError("证书根必须是 JSON 对象")
    if cert.get("tool") != "pageleases":
        raise ValueError("证书不是 pageleases 签发的格式（tool 字段不符）")
    return cert


def verify_cert(case: Case, cert: dict[str, object]) -> dict[str, object]:
    """复算 CASE 并与证书逐项比对，返回核对报告。"""
    mismatches: list[str] = []
    checks: list[str] = []

    if cert.get("case") != case.name:
        mismatches.append(f"证书 case={cert.get('case')!r} 与 CASE {case.name!r} 不符")
    if cert.get("schema_version") != CERT_SCHEMA_VERSION:
        mismatches.append(
            f"证书 schema_version={cert.get('schema_version')!r}，"
            f"期望 {CERT_SCHEMA_VERSION}"
        )

    expected_cert = build_cert(case)
    expected_full = expected_cert["full_history"]
    actual_full = cert.get("full_history")
    if not isinstance(actual_full, dict):
        mismatches.append("证书缺少 full_history 对象")
    else:
        if actual_full.get("legal") != expected_full["legal"]:
            mismatches.append(
                f"完整历史合法性：证书={actual_full.get('legal')!r}，"
                f"复算={expected_full['legal']!r}"
            )
        if expected_full["legal"]:
            for key in ("applied", "coverage", "readbacks"):
                if actual_full.get(key) != expected_full[key]:
                    mismatches.append(f"完整历史 {key} 与复算结果不一致")
                    checks.append(f"recomputed:{key}")
            actual_gen = {str(k): v for k, v in (actual_full.get("generations") or {}).items()}
            if actual_gen != expected_full["generations"]:
                mismatches.append("完整历史 generations（页代次）与复算结果不一致")
            checks.append("recomputed:coverage+generations+commits")

    actual_cps = cert.get("checkpoints")
    expected_cps = expected_cert["checkpoints"]
    if not isinstance(actual_cps, list) or len(actual_cps) != len(expected_cps):
        mismatches.append("证书 checkpoints 数量与 CASE 检查点不一致")
    else:
        for actual_cp, expected_cp in zip(actual_cps, expected_cps):
            cp_name = expected_cp["checkpoint"]
            if not isinstance(actual_cp, dict) or actual_cp.get("checkpoint") != cp_name:
                mismatches.append(f"检查点 {cp_name}: 名称/结构不符")
                continue
            if actual_cp.get("legal_worlds") != expected_cp["legal_worlds"]:
                mismatches.append(
                    f"检查点 {cp_name}: legal_worlds 证书="
                    f"{actual_cp.get('legal_worlds')!r}，复算={expected_cp['legal_worlds']}"
                )
            actual_rows = {
                r.get("readback"): r for r in actual_cp.get("readbacks", []) if isinstance(r, dict)
            }
            for row in expected_cp["readbacks"]:
                rb_id = row["readback"]
                actual_row = actual_rows.get(rb_id)
                if actual_row is None:
                    mismatches.append(f"检查点 {cp_name}: 缺少读回 {rb_id} 的证书条目")
                    continue
                if actual_row.get("verdict") != row["verdict"]:
                    mismatches.append(
                        f"检查点 {cp_name} 读回 {rb_id}: verdict 证书="
                        f"{actual_row.get('verdict')!r}，复算={row['verdict']!r}"
                    )
                if actual_row.get("shortest_causal_prefix") != row["shortest_causal_prefix"]:
                    mismatches.append(
                        f"检查点 {cp_name} 读回 {rb_id}: 最短因果前缀与复算不一致"
                    )
                else:
                    checks.append(f"{cp_name}/{rb_id}:shortest-ok")

    return {
        "case": case.name,
        "ok": not mismatches,
        "mismatches": mismatches,
        "checks": checks,
    }
