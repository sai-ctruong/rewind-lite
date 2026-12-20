"""Test bộ công cụ chạy thí nghiệm RQ1 trên Kaggle (scripts.kaggle_rq1, make_kaggle_bundle)."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts import kaggle_rq1 as kr
from scripts import make_kaggle_bundle as mb

ROOT = Path(__file__).resolve().parents[1]


def _args(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def _cmd(name, tmp_path):
    roots = {"siglip2": tmp_path / "i1", "multilingual": tmp_path / "i2"}
    return kr.benchmark_command(name, python="py", device="cuda", results_dir=tmp_path / "r",
                                index_roots=roots)


# ------------------------------------------------------------------ lệnh benchmark
def test_every_command_runs_dev_only_never_test(tmp_path):
    for name in kr.CONDITIONS:
        cmd = _cmd(name, tmp_path)
        assert _args(cmd, "--split") == "dev"          # test chỉ chạy một lần, thủ công
        assert _args(cmd, "--device") == "cuda"
        # nhãn đã review, không phải nhãn gốc chưa kiểm chứng
        assert _args(cmd, "--labels").endswith("corpus_v3_labels_single_review.json")
        assert _args(cmd, "--absent").endswith("corpus_v3_absent_single_review.json")
        assert _args(cmd, "--translations").endswith("corpus_v3_queries_en_single_review.json")


def test_real_label_and_translation_files_exist_and_are_consistent():
    """Chạy trên Kaggle tốn thời gian: bắt lỗi nhãn/bản dịch lệch nhau ngay tại máy local."""
    from evaluation.translate_queries import collect_queries, load_translations

    labels = json.loads((ROOT / kr.LABELS).read_text(encoding="utf-8"))
    absent = json.loads((ROOT / kr.ABSENT).read_text(encoding="utf-8"))
    queries = collect_queries(labels, absent)
    for field in ("en-machine", "en-reviewed"):
        texts, info = load_translations(ROOT / kr.TRANSLATIONS, queries, field)
        assert len(texts) == len(queries) == info["n_queries"]
    # file dịch không được chứa câu của nhãn đã bị loại
    translated = json.loads((ROOT / kr.TRANSLATIONS).read_text(encoding="utf-8"))
    assert set(translated["translations"]) == set(queries)


def test_conditions_map_to_the_right_query_source_model_and_index(tmp_path):
    vi, machine = _cmd("vi", tmp_path), _cmd("en-machine", tmp_path)
    reviewed, multi = _cmd("en-reviewed", tmp_path), _cmd("multilingual-vi", tmp_path)
    assert [_args(c, "--query-source") for c in (vi, machine, reviewed, multi)] == [
        "vi", "en-machine", "en-reviewed", "vi"]
    for c in (vi, machine, reviewed):
        assert "--model-id" not in c                    # mặc định SigLIP2
    assert _args(multi, "--model-id") == "google/siglip-base-patch16-256-multilingual"
    assert _args(multi, "--revision") == "8952a4eafcde3cb7ab46b1dd629b33f8784ca9c6"
    # ba điều kiện SigLIP2 dùng chung index; đa ngữ PHẢI dùng index riêng
    assert _args(vi, "--index-root") == _args(machine, "--index-root") == _args(
        reviewed, "--index-root")
    assert _args(multi, "--index-root") != _args(vi, "--index-root")


def test_compare_command_and_planned_comparisons(tmp_path):
    cmd = kr.compare_command("vi", "en-machine", python="py", results_dir=tmp_path)
    assert cmd[:3] == ["py", "-m", "evaluation.compare_runs"]
    assert _args(cmd, "--split") == "dev"
    assert ("vi", "multilingual-vi") in kr.COMPARISONS


# ------------------------------------------------------------------------ video
def _manifest(tmp_path, names=("video_1.mp4", "video_2.mp4")):
    src = tmp_path / "input" / "nested" / "deeper"
    src.mkdir(parents=True)
    videos = []
    for i, name in enumerate(names):
        data = f"fake-video-{i}".encode()
        (src / name).write_bytes(data)
        videos.append({"video_id": name[:-4], "path": f"data/videos/corpus_v2/{name}",
                       "sha256": hashlib.sha256(data).hexdigest()})
    return {"videos": videos}, tmp_path / "input"


def test_stage_videos_finds_nested_files_verifies_checksum_and_is_idempotent(tmp_path):
    manifest, search = _manifest(tmp_path)
    dest = tmp_path / "dest"
    assert kr.stage_videos([search], dest, manifest) == {
        "copied": 2, "already_present": 0, "total": 2}
    assert kr.stage_videos([search], dest, manifest)["already_present"] == 2


def test_stage_videos_missing_and_corrupt_are_errors(tmp_path):
    manifest, search = _manifest(tmp_path)
    (search / "nested" / "deeper" / "video_2.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="video_2.mp4"):
        kr.stage_videos([search], tmp_path / "dest", manifest)
    (search / "nested" / "deeper" / "video_2.mp4").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        kr.stage_videos([search], tmp_path / "dest2", manifest)
    assert not (tmp_path / "dest2" / "video_2.mp4").exists()   # không để lại file hỏng


def test_stage_videos_replaces_a_wrong_existing_file(tmp_path):
    manifest, search = _manifest(tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "video_1.mp4").write_bytes(b"stale")
    assert kr.stage_videos([search], dest, manifest)["copied"] == 2
    assert (dest / "video_1.mp4").read_bytes() == b"fake-video-0"


# ------------------------------------------------------------------------- main
def test_dry_run_prints_plan_and_executes_nothing(monkeypatch, capsys, tmp_path):
    def boom(*a, **k):
        raise AssertionError("dry-run không được chạy lệnh nào")
    monkeypatch.setattr(kr, "environment_report", lambda: {   # platform.platform() tự gọi subprocess
        "python": "3", "torch": "x", "transformers": "y", "cuda_available": True, "gpu": "T4"})
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    assert kr.main(["--dry-run", "--results-dir", str(tmp_path / "r")]) == 0
    out = capsys.readouterr().out
    assert out.count("evaluation.corpus_v2_benchmark") == 4
    assert out.count("evaluation.compare_runs") == 4
    assert "siglip-base-patch16-256-multilingual" in out


def test_refuses_to_run_on_cpu_without_explicit_permission(monkeypatch, capsys):
    monkeypatch.setattr(kr, "environment_report", lambda: {
        "python": "3", "torch": "x", "transformers": "y", "cuda_available": False, "gpu": None})
    assert kr.main([]) == 2
    assert "GPU" in capsys.readouterr().err


def test_unknown_condition_is_rejected():
    with pytest.raises(SystemExit):
        kr.main(["--only", "nonsense", "--dry-run"])


def test_child_processes_never_import_tensorflow():
    """Lỗi thật trên Kaggle: TensorFlow có sẵn + protobuf lệch phiên bản làm sập transformers."""
    env = kr.child_env({"PATH": "x", "USE_TF": "1"})      # kể cả khi môi trường ngoài đòi dùng TF
    assert env["USE_TORCH"] == "1" and env["USE_TF"] == "0" and env["PATH"] == "x"
    assert env["PYTHONUTF8"] == "1"


def test_setup_cell_does_not_pin_protobuf_and_run_cell_disables_tensorflow():
    assert "protobuf" not in mb.SETUP_CELL.split("subprocess.run", 1)[1]
    assert "USE_TF=0" in mb.RUN_CELL and "USE_TORCH=1" in mb.RUN_CELL


def test_environment_report_has_the_fields_the_report_needs():
    info = kr.environment_report()
    assert {"python", "torch", "transformers", "cuda_available", "gpu"} <= set(info)


# ----------------------------------------------------------------------- bundle
def test_select_files_never_ships_videos_bytecode_or_secrets():
    kept = mb.select_files([
        "evaluation/x.py", "data/annotations/a.json", "docs/readme.md", "tests/test_a.py",
        "Videos/video_1.mp4", "data/videos/corpus_v2/v.mp4", "artifacts/idx/x.pkl",
        "evaluation/__pycache__/x.cpython-311.pyc", ".env", "scripts/.env", "x/clip.mp4",
        ".venv/Lib/x.py"])
    assert kept == ["data/annotations/a.json", "evaluation/x.py"]


def test_real_code_zip_has_everything_needed_and_no_videos(tmp_path):
    out = tmp_path / "code.zip"
    files = mb.build_code_zip(ROOT, out)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert set(mb.REQUIRED) <= names and names == set(files)
    assert not any(n.endswith((".mp4", ".pyc")) or n.startswith(("docs/", "tests/", ".venv/"))
                   for n in names)
    assert out.stat().st_size < 20e6          # chỉ mã nguồn, vài MB


def test_videos_zip_is_stored_without_recompression(tmp_path):
    for i in range(3):
        (tmp_path / f"video_{i}.mp4").write_bytes(b"x" * 100)
    out = tmp_path / "v.zip"
    assert mb.build_videos_zip(tmp_path, out) == 3
    with zipfile.ZipFile(out) as archive:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist())
    with pytest.raises(FileNotFoundError):
        mb.build_videos_zip(tmp_path / "empty", tmp_path / "x.zip")


# --------------------------------------------------------------------- notebook
def test_notebook_is_valid_json_with_three_cells_that_compile():
    nb = mb.notebook()
    json.loads(json.dumps(nb))
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 3
    sources = ["".join(c["source"]) for c in nb["cells"]]
    compile(sources[0], "setup", "exec")
    compile(sources[2], "show", "exec")
    assert "!cd /kaggle/working/rewind-lite" in sources[1]
    assert "kaggle_rq1.py" in sources[1]


def _run_setup_cell(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd))
    source = mb.SETUP_CELL.replace("/kaggle/working/rewind-lite", (tmp_path / "work").as_posix()
                                   ).replace("/kaggle/input", (tmp_path / "input").as_posix())
    exec(compile(source, "setup", "exec"), {})
    return calls


def _fake_code_tree(root):
    for rel in ("evaluation/corpus_v2_benchmark.py", "scripts/kaggle_rq1.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# fake", encoding="utf-8")


def test_setup_cell_handles_kaggle_auto_extracted_dataset(tmp_path, monkeypatch):
    _fake_code_tree(tmp_path / "input" / "my-dataset" / "rewind-lite-code")
    calls = _run_setup_cell(tmp_path, monkeypatch)
    assert (tmp_path / "work" / "scripts" / "kaggle_rq1.py").exists()
    assert any("transformers==4.57.3" in c for c in calls[0])


def test_setup_cell_handles_dataset_left_as_zip(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    _fake_code_tree(tree)
    (tmp_path / "input" / "ds").mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "input" / "ds" / "rewind-lite-code.zip", "w") as z:
        for path in tree.rglob("*.py"):
            z.write(path, path.relative_to(tree))
    _run_setup_cell(tmp_path, monkeypatch)
    assert (tmp_path / "work" / "evaluation" / "corpus_v2_benchmark.py").exists()


def test_setup_cell_gives_a_clear_error_when_code_dataset_is_missing(tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    with pytest.raises(AssertionError, match="Add Input"):
        _run_setup_cell(tmp_path, monkeypatch)
