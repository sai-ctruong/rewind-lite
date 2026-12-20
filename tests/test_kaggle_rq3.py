"""Test bộ chạy RQ3 trên Kaggle (scripts.kaggle_rq3) và phần đóng gói tương ứng."""
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts import kaggle_rq1 as rq1
from scripts import kaggle_rq3 as rq3
from scripts import make_kaggle_bundle as mb

ROOT = Path(__file__).resolve().parents[1]


def _args(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _cmd(name, tmp_path):
    roots = {"siglip2": tmp_path / "i1", "multilingual": tmp_path / "i2"}
    return rq3.benchmark_command(name, python="py", device="cuda", results_dir=tmp_path / "r",
                                 index_roots=roots)


def test_eight_conditions_two_encoders_by_four_query_forms():
    assert list(rq3.CONDITIONS) == [
        "vi", "vi-nfd", "vi-nodiac", "vi-seg",
        "multilingual-vi", "multilingual-vi-nfd", "multilingual-vi-nodiac", "multilingual-vi-seg"]
    assert len(rq3.COMPARISONS) == 6
    # mỗi biến thể chỉ so với câu gốc CÙNG encoder, không so chéo encoder (đó là câu hỏi của RQ1)
    for base, variant in rq3.COMPARISONS:
        assert variant.startswith(base) and variant != base
    assert {b for b, _ in rq3.COMPARISONS} == {"vi", "multilingual-vi"}


def test_every_command_is_dev_only_on_reviewed_labels_and_never_uses_translations(tmp_path):
    for name in rq3.CONDITIONS:
        cmd = _cmd(name, tmp_path)
        assert _args(cmd, "--split") == "dev"
        assert _args(cmd, "--labels") == rq1.LABELS and _args(cmd, "--absent") == rq1.ABSENT
        assert _args(cmd, "--query-source") == "vi" and "--translations" not in cmd


def test_variant_flags_model_and_index_follow_the_condition(tmp_path):
    raw, nfd = _cmd("vi", tmp_path), _cmd("vi-nfd", tmp_path)
    assert "--query-variant" not in raw
    assert _args(nfd, "--query-variant") == "nfd"
    assert _args(nfd, "--query-variants-file") == rq3.VARIANTS_FILE
    for name, variant in (("vi-nodiac", "nodiac"), ("multilingual-vi-seg", "seg")):
        assert _args(_cmd(name, tmp_path), "--query-variant") == variant
    siglip = [_cmd(n, tmp_path) for n in ("vi", "vi-nfd", "vi-nodiac", "vi-seg")]
    multi = [_cmd(n, tmp_path) for n in rq3.CONDITIONS if n.startswith("multilingual")]
    assert all("--model-id" not in c for c in siglip)
    assert {_args(c, "--model-id") for c in multi} == {rq1.MULTILINGUAL_MODEL}
    assert {_args(c, "--revision") for c in multi} == {rq1.MULTILINGUAL_REVISION}
    assert len({_args(c, "--index-root") for c in siglip}) == 1       # dùng chung index, dựng một lần
    assert len({_args(c, "--index-root") for c in multi}) == 1
    assert _args(siglip[0], "--index-root") != _args(multi[0], "--index-root")


def test_dry_run_prints_plan_and_executes_nothing(monkeypatch, capsys, tmp_path):
    def boom(*a, **k):
        raise AssertionError("dry-run không được chạy lệnh nào")
    monkeypatch.setattr(rq1, "environment_report", lambda: {
        "python": "3", "torch": "x", "transformers": "y", "cuda_available": True, "gpu": "T4"})
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    assert rq3.main(["--dry-run", "--results-dir", str(tmp_path / "r")]) == 0
    out = capsys.readouterr().out
    assert out.count("evaluation.corpus_v2_benchmark") == 8
    assert out.count("evaluation.compare_runs") == 6
    assert out.count("--query-variant ") == 6


def test_unknown_condition_is_rejected_and_cpu_needs_permission(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        rq3.main(["--only", "vi-lowercase", "--dry-run"])
    monkeypatch.setattr(rq1, "environment_report", lambda: {
        "python": "3", "torch": "x", "transformers": "y", "cuda_available": False, "gpu": None})
    assert rq3.main([]) == 2 and "GPU" in capsys.readouterr().err


def test_rq3_results_do_not_overwrite_rq1_results_on_kaggle():
    """Cùng phiên Kaggle chạy RQ1 rồi RQ3: thư mục kết quả và file zip phải khác nhau."""
    source = (ROOT / "scripts" / "kaggle_rq1.py").read_text(encoding="utf-8")
    assert 'f"results-{tag}"' in source and 'f"{tag}-results.zip"' in source


# ----------------------------------------------------------------------- bundle
def test_bundle_requires_the_rq3_files_and_ships_them_without_videos(tmp_path):
    needed = {"scripts/kaggle_rq3.py", "evaluation/vi_preprocess.py",
              "data/annotations/corpus_v3_queries_vi_variants.json"}
    assert needed <= set(mb.REQUIRED)
    out = tmp_path / "code.zip"
    files = mb.build_code_zip(ROOT, out)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert needed <= names and names == set(files)
    assert not any(n.endswith((".mp4", ".pyc")) for n in names)


def test_rq3_notebook_is_valid_and_runs_the_rq3_script():
    nb = mb.notebook("rq3")
    json.loads(json.dumps(nb))
    assert len(nb["cells"]) == 3
    sources = ["".join(c["source"]) for c in nb["cells"]]
    compile(sources[0], "setup", "exec")
    compile(sources[2], "show", "exec")
    assert "scripts/kaggle_rq3.py" in sources[1] and "USE_TF=0" in sources[1]
    assert "results-rq3" in sources[2]
    assert mb.notebook()["cells"][1] == mb.notebook("rq1")["cells"][1]       # RQ1 không đổi
    assert "kaggle_rq1.py" in "".join(mb.notebook("rq1")["cells"][1]["source"])
