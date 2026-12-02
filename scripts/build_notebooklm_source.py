"""Google NotebookLM 업로드용 순수 프로덕션 소스 코드 단일 텍스트 파일 빌더."""

import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "NOTEBOOKLM_FULL_SOURCE.txt"

# 테스트 코드(tests/)나 프롬프트 문서를 제외한 순수 프로덕션 소스 파일 목록
SOURCE_FILES: List[str] = [
    "data_gen.py",
    "src/__init__.py",
    "src/config.py",
    "src/data_pipeline.py",
    "src/baseline.py",
    "src/regression_models.py",
    "src/classification_models.py",
    "src/visualization.py",
    "main.py",
]


def build_bundle(output_path: Path = OUTPUT_FILE) -> Path:
    """순수 프로덕션 소스 파일 전체(2단 주석 포함)를 단일 UTF-8 텍스트 파일로 결합한다."""
    sections: List[str] = [
        "=" * 80,
        "PROJECT: codyssey-a5-01 (금융 신용 점수 회귀 & 연체 위험 분류 ML 파이프라인)",
        f"INCLUDED PRODUCTION SOURCE FILES: {len(SOURCE_FILES)} files",
        "NOTE: 테스트 코드 및 가이드 문서 제외, 2단 주석 포함 순수 프로덕션 소스 코드 통합본",
        "=" * 80,
        "",
    ]

    for rel_path in SOURCE_FILES:
        file_path = PROJECT_ROOT / rel_path
        if not file_path.exists():
            raise FileNotFoundError(f"소스 파일을 찾을 수 없습니다: {file_path}")
        content = file_path.read_text(encoding="utf-8")
        sections.extend(
            [
                "#" * 80,
                f"# FILE: {rel_path}",
                "#" * 80,
                content.rstrip(),
                "",
                "",
            ]
        )

    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


def main() -> None:
    """CLI 엔트리포인트."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    out = build_bundle()
    size_kb = out.stat().st_size / 1024.0
    print(f"NotebookLM 소스 통합 완료: {out.name} ({len(SOURCE_FILES)}개 파일, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
