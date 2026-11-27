"""pageleases 单元测试（Windows Python 3.12，仅标准库 unittest）。

手算夹具 A/C 的预期四态、最短前缀与栅栏选点均在本文件中显式列出，
不依赖被测程序自身的输出作为期望值来源。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pageleases.cli import main  # noqa: E402
from pageleases.fence import FenceError, solve_fences  # noqa: E402
from pageleases.inspect import inspect_case  # noqa: E402
from pageleases.model import CaseError, load_case  # noqa: E402
from pageleases.replay import (  # noqa: E402
    ACCEPTED,
    DENIED,
    REJECTED,
    ReplayError,
    replay_case,
)
from pageleases.verify import build_cert, verify_cert  # noqa: E402

FIXTURES = ROOT / "fixtures"


def verdict_map(case_path: str) -> dict[str, list[tuple[str, str]]]:
    case = load_case(case_path)
    report = inspect_case(case)
    return {
        cp["checkpoint"]: [
            (row["readback"], row["verdict"]) for row in cp["readbacks"]
        ]
        for cp in report["checkpoints"]
    }


class FixtureAHandCalculation(unittest.TestCase):
    """夹具 A：租约拆成两支后分别撤回；可选 release 制造歧义。"""

    def setUp(self) -> None:
        self.case = load_case(FIXTURES / "fixtureA_split_revoke.json")
        self.report = inspect_case(self.case)
        self.cps = {cp["checkpoint"]: cp for cp in self.report["checkpoints"]}

    def test_world_counts(self) -> None:
        self.assertEqual(self.cps["cp_mid"]["legal_worlds"], 2)
        self.assertEqual(self.cps["cp_end"]["legal_worlds"], 1)

    def test_midpoint_verdicts(self) -> None:
        rows = {r["readback"]: r for r in self.cps["cp_mid"]["readbacks"]}
        self.assertEqual(rows["RB1"]["verdict"], "AMBIGUOUS")
        self.assertEqual(rows["RB2"]["verdict"], "MUST_REJECT")
        # 歧义必须同时给出准/拒两个可重放扩展。
        self.assertIsNotNone(rows["RB1"]["replayable_extension"]["accept_witness"])
        self.assertIsNotNone(rows["RB1"]["replayable_extension"]["reject_witness"])

    def test_end_verdicts(self) -> None:
        rows = {r["readback"]: r for r in self.cps["cp_end"]["readbacks"]}
        self.assertEqual(rows["RB1"]["verdict"], "MUST_REJECT")
        self.assertEqual(rows["RB2"]["verdict"], "MUST_REJECT")

    def test_shortest_causal_prefix_minimality(self) -> None:
        # RB1 在 cp_mid 为歧义。最短前缀对规范次序前缀封闭：e5(seq5) 落盘
        # 意味着 e4(seq4) 也必然落盘，因此前缀含 e4；但不含任何更晚的撤回/完结。
        rows = {r["readback"]: r for r in self.cps["cp_mid"]["readbacks"]}
        prefix = rows["RB1"]["shortest_causal_prefix"]
        self.assertEqual(
            prefix, ["e1_grant", "e2_split", "e3_open1", "e4_open2", "e5_retain1"]
        )
        ordered_ids = [ev.id for ev in self.case.events]
        positions = [ordered_ids.index(x) for x in prefix]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(max(positions), ordered_ids.index("e5_retain1"))
        # cp_end 上 RB1 必拒，最短前缀必须包含导致拒绝的 release+close。
        end_rows = {r["readback"]: r for r in self.cps["cp_end"]["readbacks"]}
        self.assertIn("e9_close1", end_rows["RB1"]["shortest_causal_prefix"])
        self.assertNotIn("e10_close2", end_rows["RB1"]["shortest_causal_prefix"])

    def test_split_tree_and_dual_revoke(self) -> None:
        state = replay_case(self.case)
        parent = state.leases["L1"]
        self.assertFalse(parent.alive)
        # children 按区间从左到右记录：L1a 是前缀分段 [100,105)。
        self.assertEqual(parent.children, ("L1a", "L1::sibling::e2_split"))
        self.assertFalse(state.leases["L1a"].alive)
        self.assertFalse(state.leases["L1::sibling::e2_split"].alive)


class FixtureBHandCalculation(unittest.TestCase):
    """夹具 B：页复用后旧读者持回执但代次不符，必拒；新读者同槽名必准。"""

    def setUp(self) -> None:
        self.case = load_case(FIXTURES / "fixtureB_reuse_generation.json")
        self.report = inspect_case(self.case)
        self.cps = {cp["checkpoint"]: cp for cp in self.report["checkpoints"]}

    def test_generation_increment_and_rejection(self) -> None:
        state = replay_case(self.case)
        self.assertEqual(state.gen(500), 1)
        self.assertEqual(state.readbacks["RB1"].status, REJECTED)
        self.assertEqual(state.readbacks["RB2"].status, ACCEPTED)
        # 槽名复用：两代读回都挂在同一槽 slotB。
        self.assertEqual(state.leases["LB1"].slot, "slotB")

    def test_verdicts(self) -> None:
        before = {r["readback"]: r for r in self.cps["cp_before_reuse"]["readbacks"]}
        end = {r["readback"]: r for r in self.cps["cp_end"]["readbacks"]}
        # 复用是必选事件：任何合法扩展中旧读回都不可能接受 → 必拒。
        self.assertEqual(before["RB1"]["verdict"], "MUST_REJECT")
        self.assertEqual(before["RB2"]["verdict"], "NOT_VISIBLE")
        self.assertEqual(end["RB1"]["verdict"], "MUST_REJECT")
        self.assertEqual(end["RB2"]["verdict"], "MUST_ACCEPT")


class FixtureCHandCalculation(unittest.TestCase):
    """夹具 C：双重覆盖只撤回一个根，另一独立租约继续批准。"""

    def setUp(self) -> None:
        self.case = load_case(FIXTURES / "fixtureC_double_cover.json")
        self.report = inspect_case(self.case)
        self.cps = {cp["checkpoint"]: cp for cp in self.report["checkpoints"]}

    def test_double_cover_and_single_root_revoke(self) -> None:
        state = replay_case(self.case)
        self.assertFalse(state.leases["LX"].alive)
        self.assertTrue(state.leases["LY"].alive)
        # RB1 在双重覆盖下由字典序最小的 LX 批准，但 LY 仍独立留存。
        self.assertEqual(state.readbacks["RB1"].granted_by, "LX")
        self.assertEqual(state.readbacks["RB1"].status, ACCEPTED)
        # 撤回 LX 后新读者 RB2 由 LY 批准。
        self.assertEqual(state.readbacks["RB2"].granted_by, "LY")
        self.assertEqual(state.readbacks["RB2"].status, ACCEPTED)

    def test_verdicts(self) -> None:
        after = {r["readback"]: r for r in self.cps["cp_after_revoke"]["readbacks"]}
        self.assertEqual(after["RB1"]["verdict"], "MUST_ACCEPT")
        self.assertEqual(after["RB2"]["verdict"], "NOT_VISIBLE")
        end = {r["readback"]: r for r in self.cps["cp_end"]["readbacks"]}
        self.assertEqual(end["RB1"]["verdict"], "MUST_ACCEPT")
        self.assertEqual(end["RB2"]["verdict"], "MUST_ACCEPT")

    def test_natural_history_needs_no_fence(self) -> None:
        result = solve_fences(self.case)
        self.assertEqual(result["selected"], [])
        self.assertEqual(result["total_cost"], 0)
        self.assertTrue(result["baseline_without_fences_feasible"])


class FixtureDNoLegalHistory(unittest.TestCase):
    def test_no_legal_world(self) -> None:
        case = load_case(FIXTURES / "fixtureD_no_legal_history.json")
        report = inspect_case(case)
        cp = report["checkpoints"][0]
        self.assertEqual(cp["legal_worlds"], 0)
        self.assertEqual(cp["readbacks"][0]["verdict"], "NO_LEGAL")

    def test_replay_raises(self) -> None:
        case = load_case(FIXTURES / "fixtureD_no_legal_history.json")
        with self.assertRaises(ReplayError):
            replay_case(case)


class FixtureEFenceChoice(unittest.TestCase):
    def setUp(self) -> None:
        self.case = load_case(FIXTURES / "fixtureE_fence_choice.json")
        self.result = solve_fences(self.case)

    def test_baseline_infeasible_and_optimal_choice(self) -> None:
        self.assertFalse(self.result["baseline_without_fences_feasible"])
        self.assertEqual(self.result["selected"], ["F1", "F2"])
        self.assertEqual(self.result["total_cost"], 7)
        self.assertEqual(self.result["fence_count"], 2)
        for fp in self.result["per_failpoint"]:
            self.assertTrue(all(fp["targets"].values()))

    def test_tie_break_by_cost_count_id(self) -> None:
        # 直接断言决胜：F3(9) 单点不可能覆盖两个 close；F1+F2(7) 优于任何含 F3 组合。
        self.assertEqual(self.result["subsets_examined"], 8)
        self.assertNotIn("F3", self.result["selected"])

    def test_infeasible_when_target_impossible(self) -> None:
        # 删掉所有能强制 p7_close2 的栅栏点 → 全栅栏也无法满足 RB2 边界。
        doc = json.loads((FIXTURES / "fixtureE_fence_choice.json").read_text(encoding="utf-8"))
        doc["fence_points"] = [p for p in doc["fence_points"] if p["force"] != "p7_close2"]
        from pageleases.model import case_from_dict

        broken = case_from_dict(doc)
        with self.assertRaises(FenceError):
            solve_fences(broken)


class VerifyCertFlow(unittest.TestCase):
    def test_build_and_verify_roundtrip(self) -> None:
        for name in (
            "fixtureA_split_revoke.json",
            "fixtureB_reuse_generation.json",
            "fixtureC_double_cover.json",
        ):
            with self.subTest(fixture=name):
                case = load_case(FIXTURES / name)
                cert = build_cert(case)
                report = verify_cert(case, cert)
                self.assertTrue(report["ok"], report["mismatches"])

    def test_tampered_verdict_detected(self) -> None:
        case = load_case(FIXTURES / "fixtureA_split_revoke.json")
        cert = build_cert(case)
        cert["checkpoints"][0]["readbacks"][0]["verdict"] = "MUST_ACCEPT"
        report = verify_cert(case, cert)
        self.assertFalse(report["ok"])
        self.assertTrue(any("verdict" in m for m in report["mismatches"]))

    def test_tampered_shortest_prefix_detected(self) -> None:
        case = load_case(FIXTURES / "fixtureC_double_cover.json")
        cert = build_cert(case)
        cert["checkpoints"][1]["readbacks"][0]["shortest_causal_prefix"].append("c9_close_y")
        report = verify_cert(case, cert)
        self.assertFalse(report["ok"])
        self.assertTrue(any("最短因果前缀" in m for m in report["mismatches"]))

    def test_tampered_coverage_detected(self) -> None:
        case = load_case(FIXTURES / "fixtureC_double_cover.json")
        cert = build_cert(case)
        cert["full_history"]["coverage"][0]["alive"] = not cert["full_history"]["coverage"][0]["alive"]
        report = verify_cert(case, cert)
        self.assertFalse(report["ok"])

    def test_tampered_generation_detected(self) -> None:
        case = load_case(FIXTURES / "fixtureB_reuse_generation.json")
        cert = build_cert(case)
        cert["full_history"]["generations"]["500"] = 99
        report = verify_cert(case, cert)
        self.assertFalse(report["ok"])
        self.assertTrue(any("代次" in m for m in report["mismatches"]))


class ModelValidation(unittest.TestCase):
    def test_bad_range_rejected(self) -> None:
        doc = {
            "name": "bad",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 10, "hi": 10, "slot": "s"}
            ],
        }
        from pageleases.model import case_from_dict

        with self.assertRaises(CaseError):
            case_from_dict(doc)

    def test_event_cap_enforced(self) -> None:
        doc = {
            "name": "too_many",
            "events": [
                {"id": f"g{i}", "kind": "grant", "seq": i, "lo": 0, "hi": 1, "slot": "s"}
                for i in range(21)
            ],
        }
        from pageleases.model import MAX_EVENTS, case_from_dict

        self.assertEqual(MAX_EVENTS, 20)
        with self.assertRaises(CaseError):
            case_from_dict(doc)

    def test_fence_point_cap_enforced(self) -> None:
        events = [
            {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 2, "slot": "s", "lease": "L"},
            {"id": "o", "kind": "readopen", "seq": 2, "readback": "R", "lo": 0, "hi": 1},
            {"id": "t", "kind": "retain", "seq": 3, "readback": "R"},
            {"id": "c", "kind": "readclose", "seq": 4, "readback": "R"},
        ]
        doc = {
            "name": "caps",
            "events": events,
            "failpoints": [{"name": "fp", "survive": ["g"]}],
            "fence_targets": ["R"],
            "fence_points": [
                {"id": f"F{i}", "cost": 1, "force": "c"} for i in range(19)
            ],
        }
        from pageleases.model import case_from_dict

        with self.assertRaises(CaseError):
            case_from_dict(doc)

    def test_large_page_numbers_supported(self) -> None:
        big = 1_000_000_000
        doc = {
            "name": "bigpages",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": big, "hi": big + 2,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 2, "readback": "R",
                 "lo": big, "hi": big + 1},
                {"id": "t", "kind": "retain", "seq": 3, "readback": "R"},
                {"id": "c", "kind": "readclose", "seq": 4, "readback": "R"},
            ],
            "checkpoints": [
                {"name": "end", "durable": ["g", "o", "t", "c"]}
            ],
        }
        from pageleases.model import case_from_dict

        case = case_from_dict(doc)
        state = replay_case(case)
        self.assertEqual(state.readbacks["R"].status, ACCEPTED)

    def test_persistence_boundary_must_be_prefix_closed(self) -> None:
        doc = {
            "name": "hole",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 1,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 2, "readback": "R",
                 "lo": 0, "hi": 1},
                {"id": "t", "kind": "retain", "seq": 3, "readback": "R"},
            ],
            # t 持久化但更早的必选 o 缺席 → 边界有洞。
            "checkpoints": [{"name": "bad", "durable": ["g", "t"]}],
        }
        from pageleases.model import case_from_dict

        with self.assertRaises(CaseError):
            case_from_dict(doc)

    def test_optional_event_may_be_absent_at_front(self) -> None:
        doc = {
            "name": "optfront",
            "events": [
                {"id": "x", "kind": "retain", "seq": 1, "readback": "R",
                 "optional": True},
                {"id": "g", "kind": "grant", "seq": 2, "lo": 0, "hi": 1,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 3, "readback": "R",
                 "lo": 0, "hi": 1},
            ],
            "checkpoints": [{"name": "cp", "durable": ["g", "o"]}],
        }
        from pageleases.model import case_from_dict

        case = case_from_dict(doc)  # 不抛异常即通过边界校验
        report = inspect_case(case)
        # 可选 retain 去留各产生一个合法世界（retain 在 readopen 之后才作用于读回）。
        self.assertEqual(report["checkpoints"][0]["legal_worlds"], 2)


class ReplayStateMachine(unittest.TestCase):
    def _case(self, doc: dict):
        from pageleases.model import case_from_dict

        return case_from_dict(doc)

    def test_double_close_rejected(self) -> None:
        doc = {
            "name": "dblclose",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 1,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 2, "readback": "R",
                 "lo": 0, "hi": 1},
                {"id": "t", "kind": "retain", "seq": 3, "readback": "R"},
                {"id": "c1", "kind": "readclose", "seq": 4, "readback": "R"},
                {"id": "c2", "kind": "readclose", "seq": 5, "readback": "R"},
            ],
        }
        with self.assertRaises(ReplayError):
            replay_case(self._case(doc))

    def test_retain_without_marker_close_rejects_then_no_double_close(self) -> None:
        doc = {
            "name": "nomarker",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 1,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 2, "readback": "R",
                 "lo": 0, "hi": 1},
                {"id": "c", "kind": "readclose", "seq": 3, "readback": "R"},
            ],
        }
        state = replay_case(self._case(doc))
        self.assertEqual(state.readbacks["R"].status, REJECTED)

    def test_revoke_takes_effect_for_new_reader_immediately(self) -> None:
        doc = {
            "name": "revokeimmediate",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 2,
                 "slot": "s", "lease": "L"},
                {"id": "r", "kind": "revoke", "seq": 2, "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 3, "readback": "R",
                 "lo": 0, "hi": 1},
            ],
        }
        state = replay_case(self._case(doc))
        self.assertEqual(state.readbacks["R"].status, DENIED)

    def test_fence_tie_break_prefers_lexicographic_ids(self) -> None:
        # 两个同费同效栅栏点，决胜应选 id 字典序更小的组合。
        doc = {
            "name": "fencetie",
            "events": [
                {"id": "g", "kind": "grant", "seq": 1, "lo": 0, "hi": 1,
                 "slot": "s", "lease": "L"},
                {"id": "o", "kind": "readopen", "seq": 2, "readback": "R",
                 "lo": 0, "hi": 1},
                {"id": "t", "kind": "retain", "seq": 3, "readback": "R"},
                {"id": "c", "kind": "readclose", "seq": 4, "readback": "R",
                 "optional": True},
            ],
            "failpoints": [{"name": "fp", "survive": ["g", "o", "t"]}],
            "fence_targets": ["R"],
            "fence_points": [
                {"id": "FZ", "cost": 5, "force": "c"},
                {"id": "FA", "cost": 5, "force": "c"},
            ],
        }
        case = self._case(doc)
        result = solve_fences(case)
        self.assertEqual(result["total_cost"], 5)
        self.assertEqual(result["fence_count"], 1)
        self.assertEqual(result["selected"], ["FA"])


class CliSmoke(unittest.TestCase):
    """通过 run.py 子进程验证退出码与隔离模式可用性。"""

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(ROOT / "run.py"), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_inspect_verify_fence_exit_codes(self) -> None:
        case_path = str(FIXTURES / "fixtureC_double_cover.json")
        with tempfile.TemporaryDirectory() as tmp:
            cert_path = str(Path(tmp) / "c.json")
            emit = self._run("inspect", case_path, "--emit-cert", cert_path)
            self.assertEqual(emit.returncode, 0, emit.stderr)
            ok = self._run("verify", case_path, cert_path)
            self.assertEqual(ok.returncode, 0, ok.stderr)
        fence = self._run("fence", str(FIXTURES / "fixtureE_fence_choice.json"))
        self.assertEqual(fence.returncode, 0, fence.stderr)
        self.assertIn("F1", fence.stdout)

    def test_verify_rejects_foreign_cert(self) -> None:
        case_path = str(FIXTURES / "fixtureA_split_revoke.json")
        with tempfile.TemporaryDirectory() as tmp:
            cert_path = Path(tmp) / "foreign.json"
            cert_path.write_text(json.dumps({"tool": "else"}), encoding="utf-8")
            proc = self._run("verify", case_path, str(cert_path))
            self.assertEqual(proc.returncode, 2)

    def test_missing_case_returns_two(self) -> None:
        proc = self._run("inspect", str(FIXTURES / "does_not_exist.json"))
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
