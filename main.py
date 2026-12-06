"""
PyCharm 실행용 진입점 — 이 파일을 열고 ▶ Run 하면 전체 분석이 순서대로 실행된다.

[데이터 위치] 아래 둘 중 한 곳에 두면 자동으로 찾는다.
  1) 프로젝트의 data/ 폴더
  2) 프로젝트 바로 위 폴더 (예: Downloads/match_0.json, Downloads/timeline_0.json,
     Downloads/puuid_challengers.txt, Downloads/Lol-.../output_2026/mid_tci_minute_level_2026.csv.gz)

[실행 옵션]  python main.py            # 전체 (미드 21k 학습 포함, 약 10~20분)
             python main.py --quick    # 30게임 4개 라인만 (약 1분)
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
from common import MID21K_PATH, find_raw  # noqa: E402


def run(*args):
    t0 = time.time()
    print(f"\n{'=' * 70}\n▶ python {' '.join(args)}\n{'=' * 70}", flush=True)
    subprocess.run([sys.executable, *args], cwd=SRC, check=True)
    print(f"  (완료: {time.time() - t0:.0f}초)")


def main():
    quick = "--quick" in sys.argv
    print("match_0.json      :", find_raw("match_0.json"))
    print("timeline_0.json   :", find_raw("timeline_0.json"))
    print("puuid_challengers :", find_raw("puuid_challengers.txt"))
    print("미드 21k 데이터    :", MID21K_PATH)
    if not all(find_raw(n) for n in ("match_0.json", "timeline_0.json", "puuid_challengers.txt")):
        sys.exit("30게임 원본 파일을 찾지 못했습니다. 위 docstring 의 데이터 위치를 확인하세요.")
    use_mid = (MID21K_PATH is not None) and not quick
    if not use_mid:
        print("\n[안내] 미드 21k 단계는 건너뜁니다 (results/ 의 기존 결과는 그대로 유지).")

    run("extract_features.py")                  # 1. 4개 라인 피처 추출
    run("select_target.py")                     # 2. 타겟 선정
    run("train_models.py", "sample30")          # 3-1. 30게임 4개 라인 모델 비교
    if use_mid:
        run("train_models.py", "mid21k")        # 3-2. 미드 21k 모델 비교 (가장 오래 걸림)
        run("train_models.py", "transfer")      # 3-3. 외부 검증
        run("model_examples.py")                # 3-4. 모델 작동 예제 수치
    run("figures.py")                           # 그림
    run("tci_application.py")                   # 4. TCI 활용 분석
    print("\n모든 단계 완료 → results/ 와 figures/ 를 확인하세요.")


if __name__ == "__main__":
    main()
