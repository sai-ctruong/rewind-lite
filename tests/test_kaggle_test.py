"""Test runner test cuối (scripts.kaggle_test) và phần đóng gói của nó."""
import json
import shutil
from pathlib import Path

import pytest

from evaluation import final_test_freeze as ft
from scripts import kaggle_rq1 as rq1
from scripts import kaggle_test as kt
from scripts import make_kaggle_bundle as mb
from tests.test_final_test_freeze import frozen, make_root


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _cmd(name, tmp_path):
    roots = {"siglip2": tmp_path / "i1", "multilingual": tmp_path / "i2"}
    from functools import partial
    return partial(rq1.benchmark_command, split="all", prefix=kt.PREFIX)(
        name, python="py", device="cuda", results_dir=tmp_path / "r", index_roots=roots)


def test_final_commands_run_dev_and_test_together_and_write_final_reports(tmp_path):
    for name in rq1.CONDITIONS:
        cmd = _cmd(name, tmp_path)
        assert _arg(cmd, "--split") == "all"
        assert Path(_arg(cmd, "--output")).name == f"final-{name}.json"
        assert _arg(cmd, "--labels").endswith("corpus_v3_labels_single_review.json")   # nhãn đã review


def test_rq1_and_rq3_commands_are_still_dev_only(tmp_path):
    """Thêm tham số split/prefix cho test cuối không được làm đổi mặc định của RQ1/RQ3."""
    roots = {"siglip2": tmp_path / "i1", "multilingual": tmp_path / "i2"}
    for name in rq1.CONDITIONS:
        cmd = rq1.benchmark_command(name, python="py", device="cuda", results_dir=tmp_path,
                                    index_roots=roots)
        assert _arg(cmd, "--split") == "dev" and Path(_arg(cmd, "--output")).name == f"dev-{name}.json"
    cmp = rq1.compare_command("vi", "en-machine", python="py", results_dir=tmp_path)
    assert _arg(cmp, "--split") == "dev" and _arg(cmp, "--group-by") == "category"


def test_final_compare_uses_the_test_split_without_subgroups(tmp_path):
    from functools import partial
    cmp = partial(rq1.compare_command, split="test", prefix=kt.PREFIX, group_by=None)(
        "vi", "multilingual-vi", python="py", results_dir=tmp_path)
    assert _arg(cmp, "--split") == "test" and "--group-by" not in cmp
    assert Path(cmp[3]).name == "final-vi.json" and Path(cmp[4]).name == "final-multilingual-vi.json"


# ------------------------------------------------------------------ preflight
def test_preflight_requires_confirmation_then_a_freeze_then_a_match(tmp_path):
    root = make_root(tmp_path)
    results = tmp_path / "results"
    assert "--confirm-final-test-run" in kt.preflight(results, confirmed=False, root=root)
    assert "chưa chốt" in kt.preflight(results, confirmed=True, root=root)
    frozen(root)
    (root / "evaluation/a.py").write_text("x = 'đổi sau khi chốt'\n", encoding="utf-8")
    assert "không khớp bản đã chốt" in kt.preflight(results, confirmed=True, root=root)
    assert not results.exists()                                  # chưa tạo gì khi bị chặn


def test_preflight_ok_copies_the_freeze_next_to_the_results(tmp_path):
    root = make_root(tmp_path)
    frozen(root)
    results = tmp_path / "results"
    assert kt.preflight(results, confirmed=True, root=root) is None
    copied = json.loads((results / "test_freeze.json").read_text(encoding="utf-8"))
    assert copied["status"] == "FROZEN" and copied["conditions"] == list(rq1.CONDITIONS)


def test_preflight_does_not_need_the_plan_doc_on_kaggle(tmp_path):
    root = make_root(tmp_path)
    frozen(root)
    (root / ft.PLAN_DOC).unlink()            # docs/ không nằm trong gói code Kaggle
    assert kt.preflight(tmp_path / "r", confirmed=True, root=root) is None


def test_preflight_refuses_after_the_run_was_recorded(tmp_path):
    root = make_root(tmp_path)
    freeze = frozen(root)
    freeze["status"] = "RUN_RECORDED"
    (root / ft.FREEZE_FILE).write_text(json.dumps(freeze), encoding="utf-8")
    assert "không chạy lại" in kt.preflight(tmp_path / "r", confirmed=True, root=root)


# ------------------------------------------------------------------ main
def test_dry_run_is_always_allowed_and_prints_every_condition(capsys):
    assert kt.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for name in rq1.CONDITIONS:
        assert f"[{name}]" in out
    assert out.count("--split all") == 4 and "--split test" in out


@pytest.mark.parametrize("flag", [["--only", "vi"], ["--only=vi"], ["--allow-cpu"]])
def test_real_run_refuses_partial_or_cpu_runs(flag, capsys):
    assert kt.main(flag + ["--confirm-final-test-run"]) == 2
    assert "không dùng" in capsys.readouterr().err


def test_abbreviated_flags_cannot_bypass_the_guards(capsys):
    with pytest.raises(SystemExit):
        kt.main(["--on", "vi"])                                  # allow_abbrev=False: lỗi, không thành --only


def test_real_run_without_confirmation_stops_before_touching_videos(monkeypatch, capsys):
    monkeypatch.setattr(rq1, "environment_report", lambda: {
        "python": "3", "torch": "x", "transformers": "x", "gpu": "T4", "cuda_available": True})
    monkeypatch.setattr(rq1, "stage_videos", lambda *a, **k: pytest.fail("không được đụng video"))
    assert kt.main([]) == 3
    assert "--confirm-final-test-run" in capsys.readouterr().err


# ------------------------------------------------------------------ đóng gói
def test_default_notebooks_never_run_the_final_test():
    for kind in ("rq1", "rq3"):
        text = json.dumps(mb.notebook(kind))
        assert "kaggle_test" not in text and "confirm-final-test-run" not in text


def test_final_notebook_runs_the_runner_with_the_confirmation_flag():
    nb = mb.notebook("final")
    assert len(nb["cells"]) == 3
    assert "scripts/kaggle_test.py --confirm-final-test-run" in "".join(nb["cells"][1]["source"])
    json.dumps(nb)                                              # tuần tự hóa được


def test_bundle_refuses_final_test_without_a_matching_freeze(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ft, "load_freeze", lambda root: (_ for _ in ()).throw(FileNotFoundError("chưa chốt: x")))
    assert mb.main(["--out-dir", str(tmp_path), "--skip-videos", "--final-test"]) == 1
    assert "chưa chốt" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())                         # không tạo gói


def test_bundle_final_requires_runner_freeze_and_module():
    assert set(mb.REQUIRED_FINAL_TEST) == {"scripts/kaggle_test.py", "evaluation/final_test_freeze.py",
                                           "data/annotations/test_freeze.json"}
