#!/usr/bin/env python3
"""Unit tests for check_pr_policy.py and ai_pr_audit.py."""

from __future__ import annotations

import io
import os
import pathlib
import sys
import unittest
import urllib.error
from unittest import mock

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ai_pr_audit  # noqa: E402
import check_pr_policy  # noqa: E402


VALID_GPU_BODY = """\
## Summary
Adds TP8 attention kernel for gfx1030.

## Scope
- [x] `libgfx1030` (RDNA2 / `gfx1030` kernels)

## Upstream / Fork Diff Impact
- [x] Changes are confined to `libgfx1030/` (or docs/CI), **or** changes outside `libgfx1030/` are explained below:

## Local & CI Verification
- [x] `ctest --preset fast` passes

## GPU Hardware Verification
- **Hardware & Topology:** 4x AMD Radeon PRO V620 (gfx1030), ROCm 10.2.0
- **`r2d_selftest`:** `r2d_selftest --case attn_paged`: 48/48 passed
- **`rad-kbench` / `--autodiagnose`:** 112/112 passed
- **Quality & Performance Delta:** +12% tok/s decode
"""

VALID_CI_BODY = """\
## Summary
Enforces CONTRIBUTING.md PR rules via GitHub Actions.

## Scope
- [x] `docker/` or CI workflows
- [x] Documentation

## Upstream / Fork Diff Impact
- [x] Changes are confined to `libgfx1030/` (or docs/CI), **or** changes outside `libgfx1030/` are explained below:

## Local & CI Verification
- [x] `ctest --preset fast` passes

## GPU Hardware Verification
- **Hardware & Topology:** N/A (CI and docs only)
- **`r2d_selftest`:** N/A
"""


def results_map(results: list[check_pr_policy.CheckResult]) -> dict[str, check_pr_policy.CheckResult]:
    return {r.name: r for r in results}


class CheckPrPolicyTests(unittest.TestCase):
    def test_valid_libgfx1030_pr_passes(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="libgfx1030: add tp8 attn kernel",
                body=VALID_GPU_BODY,
                labels=set(),
                changed_files=["libgfx1030/r2d_attn_paged_h256_gqa3_bs4.hip"],
            )
        )
        self.assertTrue(all(r.passed for r in res.values()), res)

    def test_valid_ci_docs_pr_with_na_gpu_passes(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: add PR policy workflow",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/pr-policy.yml", "CONTRIBUTING.md"],
            )
        )
        self.assertTrue(all(r.passed for r in res.values()), res)

    def test_pr21_like_fails_base_title_and_template(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="feat/gfx1030-tp8",
                title="[AI-generated, not human-verified] gfx1030: physical TP8 validation",
                body="This adds opt-in physical eight-card coverage.",
                labels=set(),
                changed_files=["libgfx1030/r2d_selftest.cpp"],
            )
        )
        self.assertFalse(res["base_branch"].passed)
        self.assertFalse(res["title_format"].passed)
        self.assertFalse(res["template_sections"].passed)
        self.assertFalse(res["gpu_verification"].passed)

    def test_upstream_base_always_rejected_even_with_stacked_label(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="upstream",
                title="ci: test",
                body=VALID_CI_BODY,
                labels={"stacked-pr"},
                changed_files=[".github/workflows/pr-policy.yml"],
            )
        )
        self.assertFalse(res["base_branch"].passed)

    def test_stacked_pr_with_label_passes(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="feat/gfx1030-tp8",
                title="libgfx1030: add tp8 attn regression",
                body=VALID_GPU_BODY,
                labels={"stacked-pr"},
                changed_files=["libgfx1030/r2d_selftest.cpp"],
            )
        )
        self.assertTrue(all(r.passed for r in res.values()), res)

    def test_core_diff_requires_upstream_impact_acknowledgment(self) -> None:
        # Unchecked legacy combined box fails when outside files change.
        unchecked_legacy = VALID_CI_BODY.replace("- [x] Changes are confined", "- [ ] Changes are confined")
        res_fail = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="core: expose config flag",
                body=unchecked_legacy,
                labels=set(),
                changed_files=["core/config.cpp"],
            )
        )
        self.assertFalse(res_fail["upstream_diff_impact"].passed)

        # Checked combined box passes even with no extra text.
        res_pass = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="core: expose config flag",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=["core/config.cpp"],
            )
        )
        self.assertTrue(res_pass["upstream_diff_impact"].passed)

    def test_hip_change_rejects_na_or_comment_only_gpu_verification(self) -> None:
        comment_body = VALID_CI_BODY.replace(
            "- **Hardware & Topology:** N/A (CI and docs only)",
            "- **Hardware & Topology:** <!-- e.g., 4x V620 -->",
        )
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="libgfx1030: tune kernel",
                body=comment_body,
                labels=set(),
                changed_files=["libgfx1030/r2d_foo.hip"],
            )
        )
        self.assertFalse(res["gpu_verification"].passed)

    def test_empty_summary_and_unchecked_scope_fail(self) -> None:
        bad_body = (
            VALID_CI_BODY.replace("Enforces CONTRIBUTING.md PR rules via GitHub Actions.", "<!-- TODO -->")
            .replace("- [x] `docker/` or CI workflows", "- [ ] `docker/` or CI workflows")
            .replace("- [x] Documentation", "- [ ] Documentation")
        )
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: test",
                body=bad_body,
                labels=set(),
                changed_files=[".github/workflows/pr-policy.yml"],
            )
        )
        self.assertFalse(res["template_sections"].passed)

    def test_nested_checkboxes_supported_for_scope_and_upstream_impact(self) -> None:
        nested_body = (
            VALID_CI_BODY.replace("- [x]", "- - [x]")
            .replace("- [ ]", "- - [ ]")
        )
        res_ok = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: update template checkboxes",
                body=nested_body,
                labels=set(),
                changed_files=[".github/PULL_REQUEST_TEMPLATE.md"],
            )
        )
        self.assertTrue(all(r.passed for r in res_ok.values()), res_ok)

        res_core_pass = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="core: expose config flag",
                body=nested_body,
                labels=set(),
                changed_files=["core/config.cpp"],
            )
        )
        self.assertTrue(res_core_pass["upstream_diff_impact"].passed)

    def test_workflow_runners_allows_expected_expressions(self) -> None:
        wf = """\
jobs:
  a:
    runs-on: ${{ vars.RADIANCE_RUNNER }}
  b:
    runs-on: ${{ vars.RADIANCE_RUNNER || 'ubuntu-latest' }}
  c:
    runs-on: ${{ vars.RADIANCE_IMAGE_RUNNER || vars.VLLM_RDNA_RUNNER || 'rdna-image-builder-vm' }}
  d:
    runs-on: "${{ vars.RADIANCE_RUNNER }}"
  e:
    runs-on: >-
      ${{ vars.RADIANCE_RUNNER }}
  f:
    runs-on: ${{ needs.choose-runner.outputs.runner }}
  g:
    runs-on: ${{ needs.choose-runner.outputs.runner || 'ubuntu-latest' }}
"""
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: allow runner vars",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/example.yml"],
                workflow_contents={".github/workflows/example.yml": wf},
            )
        )
        self.assertTrue(res["workflow_runners"].passed, res["workflow_runners"].details)

    def test_workflow_runners_rejects_disallowed_forms(self) -> None:
        wf = """\
jobs:
  hardcoded:
    runs-on: ubuntu-latest
  label_linux:
    runs-on: Linux
  list_literal:
    runs-on: [self-hosted, Linux]
  list_with_var:
    runs-on: [ubuntu-latest, ${{ vars.RADIANCE_RUNNER }}]
  tricky_or:
    runs-on: ${{ 'ubuntu-latest' || vars.RADIANCE_RUNNER }}
  multiline_seq:
    runs-on:
      - ubuntu-latest
  matrix_expr:
    runs-on: ${{ matrix.os }}
"""
        violations = check_pr_policy.find_disallowed_runs_on(wf)
        self.assertEqual(len(violations), 7, violations)

        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: bad runners",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/bad.yml"],
                workflow_contents={".github/workflows/bad.yml": wf},
            )
        )
        self.assertFalse(res["workflow_runners"].passed)
        self.assertIn("ubuntu-latest", res["workflow_runners"].details)
        self.assertIn("matrix.os", res["workflow_runners"].details)

    def test_workflow_runners_ignores_comments_and_run_blocks_but_checks_after_if_block(self) -> None:
        wf = """\
jobs:
  safe:
    # runs-on: ubuntu-latest
    runs-on: ${{ vars.RADIANCE_RUNNER }} # comment with ubuntu-latest
    steps:
      - name: Print example
        run: |
          echo "runs-on: ubuntu-latest"
          runs-on: ubuntu-latest
  sneaky:
    if: >-
      github.event_name == 'push'
    runs-on: ubuntu-latest
"""
        violations = check_pr_policy.find_disallowed_runs_on(wf)
        self.assertEqual(len(violations), 1, violations)
        self.assertEqual(violations[0][0], 13)
        self.assertEqual(violations[0][1], "ubuntu-latest")

    def test_workflow_runners_skips_deleted_workflow_file(self) -> None:
        res = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: delete old workflow",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/deleted.yml"],
                workflow_contents={},
            )
        )
        self.assertTrue(res["workflow_runners"].passed, res["workflow_runners"].details)

    def test_workflow_runners_allows_ubuntu_latest_only_in_selector(self) -> None:
        wf_ok = """\
jobs:
  select:
    runs-on: ubuntu-latest
"""
        wf_bad = """\
jobs:
  select:
    runs-on: Linux
"""
        res_selector_ok = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: update selector",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/select-runner.yml"],
                workflow_contents={".github/workflows/select-runner.yml": wf_ok},
            )
        )
        self.assertTrue(res_selector_ok["workflow_runners"].passed, res_selector_ok["workflow_runners"].details)

        res_selector_bad = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: bad selector",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/select-runner.yml"],
                workflow_contents={".github/workflows/select-runner.yml": wf_bad},
            )
        )
        self.assertFalse(res_selector_bad["workflow_runners"].passed)

        res_other_bad = results_map(
            check_pr_policy.evaluate_pr(
                base="gfx1030",
                title="ci: bad workflow",
                body=VALID_CI_BODY,
                labels=set(),
                changed_files=[".github/workflows/other.yml"],
                workflow_contents={".github/workflows/other.yml": wf_ok},
            )
        )
        self.assertFalse(res_other_bad["workflow_runners"].passed)

    def test_all_repo_workflows_use_allowed_runner_vars(self) -> None:
        workflows_dir = SCRIPTS_DIR.parents[2] / ".github" / "workflows"
        wf_files = sorted(
            list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml"))
        )
        self.assertTrue(wf_files, f"No workflow files found in {workflows_dir}")
        for wf_path in wf_files:
            violations = check_pr_policy.find_disallowed_runs_on(
                wf_path.read_text(encoding="utf-8"),
                allow_ubuntu_latest=(wf_path.name == "select-runner.yml"),
            )
            self.assertEqual(violations, [], f"{wf_path}: {violations}")


class AiPrAuditTests(unittest.TestCase):
    def test_parse_audit_json_variants(self) -> None:
        raw = ai_pr_audit.parse_audit_json('{"pass": false, "summary": "Missing info", "issues": ["Fix X"]}')
        self.assertFalse(raw["pass"])
        self.assertEqual(raw["issues"], ["Fix X"])

        fenced = ai_pr_audit.parse_audit_json('```json\n{"pass": true, "summary": "Looks good", "issues": []}\n```')
        self.assertTrue(fenced["pass"])
        self.assertEqual(fenced["summary"], "Looks good")

        bad = ai_pr_audit.parse_audit_json("not json at all")
        self.assertTrue(bad["pass"])
        self.assertEqual(bad["issues"], [])

    def test_run_audit_skips_when_token_missing(self) -> None:
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": ""}, clear=False):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = ai_pr_audit.run_audit()
        self.assertEqual(rc, 0)
        self.assertIn("skipped", buf.getvalue())

    def test_run_audit_skips_on_http_403_and_429(self) -> None:
        for code in (403, 429):
            err = urllib.error.HTTPError("https://example.invalid", code, "err", {}, None)
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_TOKEN": "dummy",
                    "PR_BASE": "gfx1030",
                    "PR_TITLE": "ci: test",
                    "PR_BODY": VALID_CI_BODY,
                    "CHANGED_FILES": ".github/workflows/pr-policy.yml",
                },
                clear=False,
            ), mock.patch("urllib.request.urlopen", side_effect=err):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = ai_pr_audit.run_audit()
            self.assertEqual(rc, 0)
            self.assertIn(f"HTTP {code}", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
