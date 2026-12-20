"""Chốt cấu hình trước khi chạy split `test` MỘT lần duy nhất, và ghi lại việc đã chạy.

Vì sao cần: `test` chỉ có ý nghĩa nếu không ai chọn gì dựa trên nó. Công cụ này làm cho việc đó kiểm
tra được, không chỉ là lời hứa:

    python -m evaluation.final_test_freeze freeze            # chốt: ghi checksum nhãn, bản dịch, mã nguồn, kế hoạch
    python -m evaluation.final_test_freeze check             # còn khớp bản đã chốt không? (chạy trước khi đóng gói)
    python -m evaluation.final_test_freeze record --reports DIR   # sau khi có kết quả: xác minh rồi KHÓA

Sau `record`, `freeze` và `check` đều từ chối (test đã chạy). Công cụ không ngăn được ai đó cố tình
chạy lại trên Kaggle; nó chỉ bảo đảm rằng một lần chạy sai cấu hình, hoặc chạy lần hai, để lại dấu vết
và bị phát hiện. Kế hoạch và quy tắc: docs/test-run-plan.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
FREEZE_FILE = "data/annotations/test_freeze.json"
PLAN_DOC = "docs/test-run-plan.md"
RESULTS_DIR = "docs/benchmark-results"
REPORT_PREFIX = "final"          # báo cáo test cuối: final-<điều kiện>.json
SCHEMA = 1

# Phải trùng scripts/kaggle_rq1.py (test_final_test_freeze.py kiểm tra điều này).
MANIFEST = "data/annotations/corpus_v2_manifest.json"
LABELS = "data/annotations/corpus_v3_labels_single_review.json"
ABSENT = "data/annotations/corpus_v3_absent_single_review.json"
TRANSLATIONS = "data/annotations/corpus_v3_queries_en_single_review.json"
INPUT_FILES = (MANIFEST, LABELS, ABSENT, TRANSLATIONS)
CODE_DIRS = ("evaluation", "retrieval", "ingestion", "ui", "scripts")
CONDITIONS = ("vi", "en-machine", "en-reviewed", "multilingual-vi")
# Điều kiện dùng để kiểm tra "dev có tái lập đúng như RQ1 không" (báo cáo RQ1 đã có trong repo).
RQ1_DEV_REPORTS = {name: f"{RESULTS_DIR}/rq1-kaggle-t4-reviewed-dev-{name}.json"
                   for name in CONDITIONS}


def sha256_file(path: Path, *, normalize_newlines: bool = False) -> str:
    data = path.read_bytes()
    if normalize_newlines:           # Windows (CRLF) và Kaggle (LF) phải cho cùng checksum
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def input_hashes(root: Path) -> dict[str, str]:
    return {name: sha256_file(root / name) for name in INPUT_FILES}


def code_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for directory in CODE_DIRS:
        for path in sorted((root / directory).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            out[path.relative_to(root).as_posix()] = sha256_file(path, normalize_newlines=True)
    return out


def split_test_query_ids(root: Path) -> dict[str, list[str]]:
    labels = json.loads((root / LABELS).read_text(encoding="utf-8"))
    absent = json.loads((root / ABSENT).read_text(encoding="utf-8"))
    return {"positive": sorted(r["query_id"] for r in labels if r.get("split") == "test"),
            "absent": sorted(r["query_id"] for r in absent if r.get("split") == "test")}


def existing_final_reports(root: Path) -> list[str]:
    folder = root / RESULTS_DIR
    return sorted(p.name for p in folder.glob(f"{REPORT_PREFIX}-*.json")) if folder.is_dir() else []


def build_freeze(root: Path, *, now: str | None = None) -> dict:
    plan = root / PLAN_DOC
    if not plan.is_file():
        raise FileNotFoundError(f"chưa có kế hoạch {PLAN_DOC}: phải viết và đọc lại trước khi chốt")
    queries = split_test_query_ids(root)
    if not queries["positive"]:
        raise ValueError("file nhãn không có truy vấn test nào để chạy")
    return {"schema": SCHEMA, "status": "FROZEN",
            "frozen_at": now or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "split": "all", "conditions": list(CONDITIONS),
            "plan": {"path": PLAN_DOC, "sha256": sha256_file(plan, normalize_newlines=True)},
            "inputs": input_hashes(root), "code": code_hashes(root),
            "test_queries": queries, "run": None}


def verify(root: Path, freeze: Mapping, *, check_plan: bool = True) -> list[str]:
    """Trả về danh sách vấn đề (rỗng nghĩa là mọi thứ còn đúng như lúc chốt)."""
    problems: list[str] = []
    if freeze.get("schema") != SCHEMA:
        problems.append(f"phiên bản file chốt {freeze.get('schema')!r} không được hỗ trợ")
    if freeze.get("status") != "FROZEN":
        problems.append(f"trạng thái là {freeze.get('status')!r}: test đã được chạy và ghi nhận, "
                        "không chạy lại")
    reports = existing_final_reports(root)
    if reports:
        problems.append(f"đã có báo cáo test cuối trong {RESULTS_DIR}: {reports[:3]}")
    for name, digest in input_hashes(root).items():
        if freeze["inputs"].get(name) != digest:
            problems.append(f"file đầu vào đã đổi sau khi chốt: {name}")
    frozen_code = freeze["code"]
    current_code = code_hashes(root)
    for name in sorted(set(frozen_code) | set(current_code)):
        if name not in current_code:
            problems.append(f"mã nguồn bị xóa sau khi chốt: {name}")
        elif name not in frozen_code:
            problems.append(f"mã nguồn mới sau khi chốt: {name}")
        elif frozen_code[name] != current_code[name]:
            problems.append(f"mã nguồn đã đổi sau khi chốt: {name}")
    if split_test_query_ids(root) != freeze["test_queries"]:
        problems.append("danh sách truy vấn test đã đổi sau khi chốt")
    if check_plan:
        plan = root / PLAN_DOC
        if not plan.is_file():
            problems.append(f"không còn {PLAN_DOC}")
        elif sha256_file(plan, normalize_newlines=True) != freeze["plan"]["sha256"]:
            problems.append(f"{PLAN_DOC} đã đổi sau khi chốt (ghi kết quả vào tài liệu khác, "
                            "không sửa kế hoạch)")
    return problems


def load_freeze(root: Path) -> dict:
    path = root / FREEZE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"chưa chốt: không có {FREEZE_FILE} (chạy `freeze` sau khi duyệt "
                                f"{PLAN_DOC})")
    return json.loads(path.read_text(encoding="utf-8"))


def _dev_reproduction(root: Path, name: str, final: Mapping) -> dict | None:
    """So kết quả dev trong báo cáo cuối với báo cáo RQ1 cùng điều kiện (cùng nhãn, cùng GPU loại)."""
    path = root / RQ1_DEV_REPORTS[name]
    if not path.is_file():
        return None
    old = json.loads(path.read_text(encoding="utf-8"))

    def outcomes(report: Mapping) -> dict[str, tuple]:
        temporal = {r["query_id"]: r for r in report["temporal"]["per_query"]}
        return {r["query_id"]: (r["hit@1"], r["hit@5"],
                                temporal[r["query_id"]]["r@5_tiou_0.3"],
                                temporal[r["query_id"]]["r@1_tiou_0.5"])
                for r in report["keyframe"]["per_query"] if r["split"] == "dev"}
    a, b = outcomes(old), outcomes(final)
    return {"n_dev_queries": len(b), "n_same_ids": len(set(a) & set(b)),
            "n_different_outcomes": sum(a[q] != b[q] for q in set(a) & set(b))}


def check_reports(root: Path, freeze: Mapping, reports_dir: Path) -> tuple[dict, list[str]]:
    """Xác minh báo cáo test cuối khớp bản đã chốt. Trả về (tóm tắt, vấn đề)."""
    problems: list[str] = []
    summary: dict = {"reports": {}, "dev_reproduction": {}}
    expected_test = set(freeze["test_queries"]["positive"])
    for name in freeze["conditions"]:
        path = reports_dir / f"{REPORT_PREFIX}-{name}.json"
        if not path.is_file():
            problems.append(f"thiếu báo cáo {path.name}")
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        summary["reports"][name] = sha256_file(path)
        config = report.get("config", {})
        if config.get("split") != "all":
            problems.append(f"{path.name}: split {config.get('split')!r}, cần 'all'")
        for key, digest in report.get("input_sha256", {}).items():
            frozen = {"manifest": MANIFEST, "labels": LABELS, "absent": ABSENT}[key]
            if freeze["inputs"].get(frozen) != digest:
                problems.append(f"{path.name}: checksum {key} khác bản đã chốt")
        if config.get("excluded_query_ids"):
            problems.append(f"{path.name}: có truy vấn bị loại {config['excluded_query_ids']}")
        got = {r["query_id"] for r in report["keyframe"]["per_query"] if r["split"] == "test"}
        if got != expected_test:
            problems.append(f"{path.name}: truy vấn test không khớp bản đã chốt "
                            f"(thiếu {sorted(expected_test - got)}, thừa {sorted(got - expected_test)})")
        if report.get("status") != "MEASURED_INTERNAL_LABELS":
            problems.append(f"{path.name}: trạng thái {report.get('status')!r}")
        if config.get("device") != "cuda":
            problems.append(f"{path.name}: chạy trên {config.get('device')!r}, cần cuda")
        repro = _dev_reproduction(root, name, report)
        if repro is not None:
            summary["dev_reproduction"][name] = repro
    return summary, problems


def record(root: Path, reports_dir: Path, *, now: str | None = None) -> dict:
    freeze = load_freeze(root)
    problems = verify(root, freeze, check_plan=True)
    # báo cáo final-* vừa chép vào repo không được tính là "đã chạy" trước khi ghi nhận
    problems = [p for p in problems if not p.startswith("đã có báo cáo test cuối")]
    summary, report_problems = check_reports(root, freeze, reports_dir)
    problems += report_problems
    if problems:
        raise ValueError("; ".join(problems))
    freeze["status"] = "RUN_RECORDED"
    freeze["run"] = {"recorded_at": now or time.strftime("%Y-%m-%dT%H:%M:%S%z"), **summary}
    (root / FREEZE_FILE).write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    return freeze


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze", help="chốt cấu hình (chỉ làm được khi chưa có file chốt)")
    sub.add_parser("check", help="kiểm tra còn khớp bản đã chốt")
    rec = sub.add_parser("record", help="xác minh báo cáo test cuối rồi khóa")
    rec.add_argument("--reports", type=Path, required=True,
                     help="thư mục chứa final-<điều kiện>.json đã giải nén")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.command == "freeze":
            target = ROOT / FREEZE_FILE
            if target.exists():
                raise ValueError(f"đã có {FREEZE_FILE}; không chốt lại. Nếu thật sự phải làm lại "
                                 "(chưa chạy test), xóa file đó thủ công và ghi lý do vào kế hoạch")
            reports = existing_final_reports(ROOT)
            if reports:
                raise ValueError(f"đã có báo cáo test cuối trong {RESULTS_DIR}: {reports[:3]}")
            freeze = build_freeze(ROOT)
            target.write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
            print(f"Đã chốt {FREEZE_FILE}: {len(freeze['inputs'])} file đầu vào, "
                  f"{len(freeze['code'])} file mã, {len(freeze['test_queries']['positive'])} "
                  f"truy vấn test, điều kiện {freeze['conditions']}")
        elif args.command == "check":
            problems = verify(ROOT, load_freeze(ROOT))
            if problems:
                print("KHÔNG KHỚP bản đã chốt:", file=sys.stderr)
                for problem in problems:
                    print(f"  - {problem}", file=sys.stderr)
                return 1
            print("OK: đầu vào, mã nguồn, danh sách truy vấn test và kế hoạch khớp bản đã chốt.")
        else:
            freeze = record(ROOT, args.reports.resolve())
            print("Đã ghi nhận và khóa. Tái lập dev so với RQ1:")
            for name, info in freeze["run"]["dev_reproduction"].items():
                print(f"  {name}: {info['n_different_outcomes']} khác / {info['n_same_ids']} truy vấn dev")
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
