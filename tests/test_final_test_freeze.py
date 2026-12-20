"""Test công cụ chốt cấu hình cho test cuối (evaluation.final_test_freeze)."""
import json
from pathlib import Path

import pytest

from evaluation import final_test_freeze as ft
from scripts import kaggle_rq1 as rq1

REAL_ROOT = Path(__file__).resolve().parents[1]
COND = list(ft.CONDITIONS)


def _write(path: Path, text: str, *, newline: str = "\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _write(root / ft.MANIFEST, json.dumps({"videos": []}))
    _write(root / ft.LABELS, json.dumps([
        {"query_id": "q-dev-1", "split": "dev"}, {"query_id": "q-test-2", "split": "test"},
        {"query_id": "q-test-1", "split": "test"}]))
    _write(root / ft.ABSENT, json.dumps([{"query_id": "a-dev-1", "split": "dev"}]))
    _write(root / ft.TRANSLATIONS, json.dumps({"translations": {}}))
    _write(root / ft.PLAN_DOC, "# kế hoạch\nmột\n")
    _write(root / "evaluation/a.py", "x = 1\n")
    _write(root / "retrieval/b.py", "y = 2\n")
    _write(root / "scripts/c.py", "z = 3\n")
    _write(root / "evaluation/__pycache__/ignored.py", "garbage\n")
    return root


def frozen(root: Path) -> dict:
    freeze = ft.build_freeze(root, now="2026-12-21T00:00:00+0700")
    (root / ft.FREEZE_FILE).write_text(json.dumps(freeze), encoding="utf-8")
    return freeze


def make_report(root: Path, freeze: dict, *, split="all", device="cuda", status="MEASURED_INTERNAL_LABELS",
                test_ids=None, labels_sha=None, outcomes=(1, 1, 1, 0)) -> dict:
    ids = freeze["test_queries"]["positive"] if test_ids is None else test_ids
    rows = [{"query_id": "q-dev-1", "split": "dev", "hit@1": outcomes[0], "hit@5": outcomes[1]}]
    rows += [{"query_id": q, "split": "test", "hit@1": 0, "hit@5": 1} for q in ids]
    temporal = [{"query_id": "q-dev-1", "r@5_tiou_0.3": outcomes[2], "r@1_tiou_0.5": outcomes[3]}]
    temporal += [{"query_id": q, "r@5_tiou_0.3": 0, "r@1_tiou_0.5": 0} for q in ids]
    return {"status": status,
            "input_sha256": {"manifest": freeze["inputs"][ft.MANIFEST],
                             "labels": labels_sha or freeze["inputs"][ft.LABELS],
                             "absent": freeze["inputs"][ft.ABSENT]},
            "config": {"split": split, "device": device, "excluded_query_ids": []},
            "keyframe": {"per_query": rows}, "temporal": {"per_query": temporal}}


def put_reports(root: Path, freeze: dict, folder: Path, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    for name in COND:
        (folder / f"{ft.REPORT_PREFIX}-{name}.json").write_text(
            json.dumps(make_report(root, freeze, **kw)), encoding="utf-8")


# ------------------------------------------------------------------ hằng số khớp script chạy
def test_constants_match_the_kaggle_runner():
    assert (ft.MANIFEST, ft.LABELS, ft.ABSENT, ft.TRANSLATIONS) == (
        rq1.MANIFEST, rq1.LABELS, rq1.ABSENT, rq1.TRANSLATIONS)
    assert tuple(rq1.CONDITIONS) == ft.CONDITIONS


def test_real_dataset_has_test_queries_and_no_dev_leak():
    ids = ft.split_test_query_ids(REAL_ROOT)
    assert ids["positive"] and all(q.startswith("v3-") for q in ids["positive"])
    assert not any(q.startswith("v2-vi") for q in ids["positive"])      # dev không lẫn vào test


def test_if_the_real_repo_is_frozen_nothing_has_drifted():
    """Sau khi chốt, bất kỳ sửa mã/nhãn nào cũng làm test này đỏ (đó là mục đích)."""
    path = REAL_ROOT / ft.FREEZE_FILE
    if not path.exists():
        pytest.skip("chưa chốt")
    freeze = json.loads(path.read_text(encoding="utf-8"))
    if freeze["status"] == "RUN_RECORDED":
        return
    assert ft.verify(REAL_ROOT, freeze) == []


# ------------------------------------------------------------------ chốt và kiểm tra
def test_freeze_records_inputs_code_plan_and_sorted_test_ids(tmp_path):
    root = make_root(tmp_path)
    freeze = ft.build_freeze(root, now="t")
    assert freeze["status"] == "FROZEN" and freeze["run"] is None and freeze["split"] == "all"
    assert freeze["conditions"] == COND
    assert set(freeze["inputs"]) == set(ft.INPUT_FILES)
    assert set(freeze["code"]) == {"evaluation/a.py", "retrieval/b.py", "scripts/c.py"}   # bỏ __pycache__
    assert freeze["test_queries"] == {"positive": ["q-test-1", "q-test-2"], "absent": []}
    assert ft.verify(root, freeze) == []


def test_freeze_needs_a_plan_and_some_test_queries(tmp_path):
    root = make_root(tmp_path)
    (root / ft.PLAN_DOC).unlink()
    with pytest.raises(FileNotFoundError):
        ft.build_freeze(root)
    root = make_root(tmp_path / "x")
    _write(root / ft.LABELS, json.dumps([{"query_id": "q", "split": "dev"}]))
    with pytest.raises(ValueError, match="không có truy vấn test"):
        ft.build_freeze(root)


@pytest.mark.parametrize("mutate,expected", [
    (lambda r: _write(r / ft.LABELS, json.dumps([{"query_id": "q-test-1", "split": "test"}])),
     "file đầu vào đã đổi"),
    (lambda r: _write(r / ft.TRANSLATIONS, json.dumps({"translations": {"q": "x"}})),
     "file đầu vào đã đổi"),
    (lambda r: _write(r / "evaluation/a.py", "x = 99\n"), "mã nguồn đã đổi"),
    (lambda r: _write(r / "scripts/new.py", "n = 1\n"), "mã nguồn mới"),
    (lambda r: (r / "retrieval/b.py").unlink(), "mã nguồn bị xóa"),
    (lambda r: _write(r / ft.PLAN_DOC, "# kế hoạch\nhai\n"), "đã đổi sau khi chốt"),
])
def test_any_drift_after_the_freeze_is_reported(tmp_path, mutate, expected):
    root = make_root(tmp_path)
    freeze = ft.build_freeze(root, now="t")
    mutate(root)
    assert any(expected in p for p in ft.verify(root, freeze))


def test_plan_drift_is_ignored_only_when_asked(tmp_path):
    root = make_root(tmp_path)
    freeze = ft.build_freeze(root, now="t")
    _write(root / ft.PLAN_DOC, "# đã sửa\n")
    assert ft.verify(root, freeze, check_plan=False) == []     # trên Kaggle không có docs/
    assert ft.verify(root, freeze, check_plan=True)


def test_line_endings_do_not_change_the_hash(tmp_path):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    _write(lf, "a = 1\nb = 2\n")
    _write(crlf, "a = 1\nb = 2\n", newline="\r\n")
    assert ft.sha256_file(lf, normalize_newlines=True) == ft.sha256_file(crlf, normalize_newlines=True)
    assert ft.sha256_file(lf) != ft.sha256_file(crlf)           # file dữ liệu thì so từng byte


def test_existing_final_report_blocks_a_second_run(tmp_path):
    root = make_root(tmp_path)
    freeze = ft.build_freeze(root, now="t")
    _write(root / ft.RESULTS_DIR / "final-vi.json", "{}")
    assert any("đã có báo cáo test cuối" in p for p in ft.verify(root, freeze))


# ------------------------------------------------------------------ ghi nhận và khóa
def test_record_locks_the_freeze_and_reports_dev_reproduction(tmp_path):
    root = make_root(tmp_path)
    freeze = frozen(root)
    # báo cáo RQ1 cũ: dev tái lập đúng cho 3 điều kiện, lệch 1 truy vấn ở điều kiện 'vi'
    for name in COND:
        old = make_report(root, freeze, outcomes=(0, 1, 1, 0) if name == "vi" else (1, 1, 1, 0))
        path = root / ft.RQ1_DEV_REPORTS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(old), encoding="utf-8")
    reports = tmp_path / "unzipped"
    put_reports(root, freeze, reports)
    recorded = ft.record(root, reports, now="2026-12-22T00:00:00+0700")
    assert recorded["status"] == "RUN_RECORDED"
    assert set(recorded["run"]["reports"]) == set(COND)
    assert recorded["run"]["dev_reproduction"]["vi"]["n_different_outcomes"] == 1
    assert recorded["run"]["dev_reproduction"]["en-machine"]["n_different_outcomes"] == 0
    on_disk = json.loads((root / ft.FREEZE_FILE).read_text(encoding="utf-8"))
    assert on_disk["status"] == "RUN_RECORDED"
    # đã khóa: không ghi nhận lần hai, không còn "check" sạch
    with pytest.raises(ValueError, match="test đã được chạy"):
        ft.record(root, reports)
    assert any("test đã được chạy" in p for p in ft.verify(root, on_disk))


@pytest.mark.parametrize("kw,expected", [
    ({"split": "dev"}, "cần 'all'"),
    ({"device": "cpu"}, "cần cuda"),
    ({"status": "EXPLORATORY_DEV"}, "trạng thái"),
    ({"labels_sha": "0" * 64}, "checksum labels khác"),
    ({"test_ids": ["q-test-1"]}, "truy vấn test không khớp"),
])
def test_record_rejects_reports_that_do_not_match_the_freeze(tmp_path, kw, expected):
    root = make_root(tmp_path)
    freeze = frozen(root)
    reports = tmp_path / "unzipped"
    put_reports(root, freeze, reports, **kw)
    with pytest.raises(ValueError, match=expected):
        ft.record(root, reports)
    assert json.loads((root / ft.FREEZE_FILE).read_text(encoding="utf-8"))["status"] == "FROZEN"


def test_record_rejects_a_missing_condition_and_code_drift(tmp_path):
    root = make_root(tmp_path)
    freeze = frozen(root)
    reports = tmp_path / "unzipped"
    put_reports(root, freeze, reports)
    (reports / "final-multilingual-vi.json").unlink()
    with pytest.raises(ValueError, match="thiếu báo cáo final-multilingual-vi.json"):
        ft.record(root, reports)
    put_reports(root, freeze, reports)
    _write(root / "evaluation/a.py", "x = 2\n")
    with pytest.raises(ValueError, match="mã nguồn đã đổi"):
        ft.record(root, reports)


# ------------------------------------------------------------------ dòng lệnh
def test_cli_refuses_to_freeze_twice(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    monkeypatch.setattr(ft, "ROOT", root)
    assert ft.main(["freeze"]) == 0
    assert ft.main(["check"]) == 0
    assert ft.main(["freeze"]) == 2
    assert "không chốt lại" in capsys.readouterr().err
    _write(root / "evaluation/a.py", "x = 5\n")
    assert ft.main(["check"]) == 1


def test_cli_check_without_a_freeze_explains_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ft, "ROOT", make_root(tmp_path))
    assert ft.main(["check"]) == 2
    assert "chưa chốt" in capsys.readouterr().err
