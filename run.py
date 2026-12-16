#@title 가격 변화율 예측과 상태별 행동 가치 학습 재현
#@markdown 검증 구간별 지표를 계산해 local/report.html과 local/results.json에 저장합니다.
import argparse  # 실행할 실험과 화면 열기를 선택합니다.
import json  # 반올림하지 않은 수치도 기록합니다.
from pathlib import Path  # 실행 위치와 관계없이 같은 폴더를 사용합니다.
import subprocess  # 초기 실험은 원래의 모듈 경로에서 독립 실행합니다.
import sys  # 현재 가상환경을 공유합니다.
import webbrowser  # 선택한 경우에만 HTML을 엽니다.

from src.experiment import run  # 네 가지 예측과 계좌 상태를 연결합니다.
from src.report import render  # 결과만 받아 오프라인 보고서를 만듭니다.

ROOT = Path(__file__).resolve().parent  # 프로젝트의 루트입니다.
OUT = ROOT / 'local'  # 새 계산 결과는 배포된 예시와 분리합니다.


def main():  # 두 계열의 실험을 한 번에 실행합니다.
    parser = argparse.ArgumentParser(description='ETH 4시간봉 모의 실험 재현')  # 도움말을 제공합니다.
    parser.add_argument('--main-only', action='store_true', help='3-A~3-D와 평균값 대조만 실행')  # 초기 비교를 건너뛸 수 있습니다.
    parser.add_argument('--open', action='store_true', help='완성된 HTML 열기')  # 자동 실행기가 쓰는 옵션입니다.
    parser.add_argument('--no-open', action='store_true', help='브라우저를 열지 않음')  # 서버 없는 환경의 검사에 사용합니다.
    args = parser.parse_args()  # 명령줄에서 요청한 조건을 읽습니다.
    print('입력 자료를 검증하고 체결·손익·손실 폭·추가 보유 가치를 학습합니다.', flush=True)  # 모델 학습 시작을 표시합니다.
    result = run()  # 두 검증 기간에 같은 모델을 적용합니다.
    OUT.mkdir(exist_ok=True)  # 출력 경로를 만듭니다.
    if not args.main_only:  # 과거의 가격 변화율 예측도 재현합니다.
        command = [sys.executable, '-B', '-X', 'utf8', 'src/baselines.py', '--summary']  # 원본의 독립 실행 방식을 유지합니다.
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, encoding='utf-8', check=True)  # 이번 실행 결과만 수집합니다.
        table, summary = proc.stdout.rstrip().rsplit('\n', 1)  # 마지막 줄의 JSON과 표시용 표를 구분합니다.
        print(table)  # 터미널에서도 결과를 확인할 수 있습니다.
        result['baselines'] = json.loads(summary)  # 같은 실행에서 계산한 초기 실험 지표만 읽습니다.
    for period in result['periods']:  # 최종 정책의 수치를 한 줄로 비교합니다.
        row = period['policies']['ABCD']  # 네 모델을 모두 사용한 계좌입니다.
        print(f"{period['name']} · 진입 {row['fills']}회 · 누적 {row['return_pct']:+.2f}% · 최대 낙폭 상한 {row['dd_pct']:.2f}%")  # 표시에만 반올림을 적용합니다.
    page = OUT / 'report.html'  # 결과 화면의 위치입니다.
    html = render(result)  # 입력과 결과를 모두 확인한 뒤 작성합니다.
    (OUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')  # 정량 비교를 위한 원값입니다.
    page.write_text(html, encoding='utf-8')  # 브라우저만으로 다시 열 수 있습니다.
    print('결과 보고서', page)  # 자동으로 열리지 않을 때의 위치를 알려 줍니다.
    if args.open and not args.no_open:  # 화면 실행을 선택한 경우입니다.
        webbrowser.open(page.as_uri())  # 로컬 파일을 열고 서버는 남기지 않습니다.


if __name__ == '__main__':  # 다른 모듈이 가져올 때에는 학습하지 않습니다.
    main()  # 실험을 시작합니다.
