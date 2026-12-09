"""사진 판별 서버만 따로 시험 (에이전트 없이)

사용법 (adk_agent의 가상환경으로):
    ..\\adk_agent\\.venv\\Scripts\\python test_vision.py 사진1.jpg 사진2.jpg ...
    폴더를 주면 그 안의 jpg/jpeg/png/webp를 모두 시험

1) identify_file로 바로 판별  2) MCP 도구(identify_item)와 같은 길: 사진 ID로 저장 후 판별
"""
import json
import shutil
import sys
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import server                                                  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def files(args):
    for a in args:
        p = Path(a)
        if p.is_dir():
            yield from sorted(x for x in p.iterdir() if x.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            yield p


if __name__ == "__main__":
    paths = list(files(sys.argv[1:]))
    if not paths:
        raise SystemExit("사진 파일이나 폴더를 넣어 주세요.")
    server.IMAGE_DIR.mkdir(exist_ok=True)
    for p in paths:
        image_id = uuid.uuid4().hex + p.suffix.lower()            # 에이전트가 할 일과 같게 ID로 저장
        saved = server.IMAGE_DIR / image_id
        shutil.copy(p, saved)
        try:
            result = server.identify_item(image_id)
        finally:
            saved.unlink(missing_ok=True)                         # 판단이 끝나면 지움
        print(f"== {p.name}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
