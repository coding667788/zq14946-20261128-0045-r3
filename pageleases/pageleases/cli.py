"""pageleases 命令行入口（仅使用 Python 3.12 标准库）。

用法：
    python -m pageleases inspect CASE [--json] [--emit-cert CERT]
    python -m pageleases verify  CASE CERT [--json]
    python -m pageleases fence   CASE [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .fence import FenceError, solve_fences
from .inspect import VERDICT_LABELS, inspect_case
from .model import CaseError, load_case
from .verify import build_cert, load_cert, verify_cert


def _emit_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False)


def render_inspect(report: dict[str, Any]) -> str:
    lines = [f"案件 {report['case']}：检查点投影"]
    for cp in report["checkpoints"]:
        lines.append(
            f"\n[检查点 {cp['checkpoint']}] 合法可能世界 {cp['legal_worlds']} 个；"
            f"可见事件 {len(cp['visible_events'])} 个"
        )
        lines.append("  可见: " + ", ".join(cp["visible_events"]))
        for row in cp["readbacks"]:
            lines.append(
                f"  读回 {row['readback']}: {row['label']}（{row['verdict']}）"
            )
            if row["verdict"] == "NOT_VISIBLE":
                lines.append("    （readopen 尚未持久化，不参与四态判定）")
                continue
            lines.append(
                "    规范最短因果前缀: "
                + " -> ".join(row["shortest_causal_prefix"])
            )
            ext = row["replayable_extension"]
            acc = ext["accept_witness"]
            rej = ext["reject_witness"]
            if acc:
                lines.append(
                    "    可重放扩展（准）: 可选="
                    + (",".join(acc["included_optional"]) or "<空>")
                    + "；后续="
                    + (",".join(acc["events"]) or "<空>")
                )
            if rej:
                lines.append(
                    "    可重放扩展（拒）: 可选="
                    + (",".join(rej["included_optional"]) or "<空>")
                    + "；后续="
                    + (",".join(rej["events"]) or "<空>")
                )
    return "\n".join(lines)


def render_verify(report: dict[str, Any]) -> str:
    head = f"案件 {report['case']}：verify {'通过' if report['ok'] else '失败'}"
    lines = [head]
    for item in report["checks"]:
        lines.append("  核对通过: " + item)
    for item in report["mismatches"]:
        lines.append("  不一致: " + item)
    return "\n".join(lines)


def render_fence(report: dict[str, Any]) -> str:
    lines = [
        f"案件 {report['case']}：栅栏选点",
        f"  枚举子集 {report['subsets_examined']} 个；"
        f"无栅栏基线可行: {report['baseline_without_fences_feasible']}",
        f"  最优栅栏: {', '.join(report['selected']) or '（空集）'}",
        f"  总费用 {report['total_cost']}，栅栏数量 {report['fence_count']}",
    ]
    for fp in report["per_failpoint"]:
        lines.append(f"  断电点 {fp['failpoint']}: 幸存 {len(fp['survived'])} 事件")
        for rb_id, ok in fp["targets"].items():
            lines.append(f"    读回 {rb_id}: 存在合法完成历史 = {ok}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pageleases",
        description="离线页租约保护检查器（纯模拟，无真实页表/进程/设备访问）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="枚举检查点状态投影与四态判定")
    p_inspect.add_argument("case_path", metavar="CASE")
    p_inspect.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    p_inspect.add_argument(
        "--emit-cert", metavar="CERT", help="把复算证书写入给定路径"
    )

    p_verify = sub.add_parser("verify", help="从原事件复算并核对证书")
    p_verify.add_argument("case_path", metavar="CASE")
    p_verify.add_argument("cert_path", metavar="CERT")
    p_verify.add_argument("--json", action="store_true")

    p_fence = sub.add_parser("fence", help="选取最便宜的持久化栅栏组合")
    p_fence.add_argument("case_path", metavar="CASE")
    p_fence.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        case = load_case(args.case_path)
    except (CaseError, OSError, json.JSONDecodeError) as exc:
        print(f"CASE 加载失败: {exc}", file=sys.stderr)
        return 2

    if args.command == "inspect":
        report = inspect_case(case)
        if args.emit_cert:
            cert = build_cert(case)
            with open(args.emit_cert, "w", encoding="utf-8") as fh:
                fh.write(_emit_json(cert))
        print(_emit_json(report) if args.json else render_inspect(report))
        return 0

    if args.command == "verify":
        try:
            cert = load_cert(args.cert_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"证书加载失败: {exc}", file=sys.stderr)
            return 2
        report = verify_cert(case, cert)
        print(_emit_json(report) if args.json else render_verify(report))
        return 0 if report["ok"] else 1

    if args.command == "fence":
        try:
            report = solve_fences(case)
        except FenceError as exc:
            print(f"栅栏无解: {exc}", file=sys.stderr)
            return 1
        print(_emit_json(report) if args.json else render_fence(report))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
