#@title 시계열 실험 재현 검사
#@markdown 과거 시세로 다시 학습한 뒤 기간 경계, 모의 거래 수, 손익 및 보고서를 확인합니다.
import json  # 별도로 실행한 초기 실험의 수치를 읽습니다.
from pathlib import Path  # 실행 위치에 의존하지 않도록 기준 경로를 만듭니다.
import subprocess  # 초기 가격 예측은 원래의 실행 경로를 사용합니다.
import sys  # 현재 가상환경을 재사용합니다.
import unittest  # 외부 테스트 패키지 없이 실행합니다.

from src.experiment import LOOKAHEAD, run, select_period  # 최종 실험과 기간 분리 규칙을 검사합니다.
from src.inputs import load_inputs  # 네 CSV의 무결성을 확인합니다.
from src.report import render  # 같은 결과로 화면을 구성합니다.


class Reproduction(unittest.TestCase):  # 실험 결과의 서로 다른 단위를 분리해 검증합니다.
    @classmethod  # 모든 검사에서 한 번의 재학습 결과를 공유합니다.
    def setUpClass(cls):  # 파일에 저장한 수치를 불러오지 않고 계산합니다.
        cls.result = run()  # 두 검증 기간에 동일한 모델을 적용합니다.
        cls.periods = cls.result['periods']  # 시점 순으로 결과를 확인합니다.

    def test_boundaries(self):  # 결과가 종료 경계에 걸리는 후보를 제외합니다.
        bars, funding = load_inputs()  # SHA-256과 시간 간격도 대조합니다.
        self.assertEqual((len(bars), sum(map(len, funding.values()))), (15156, 7578))  # 전체 입력 수입니다.
        sample = [(n, None) for n in range(3)]  # 시작 전, 유효 구간, 종료 경계에 닿는 경우입니다.
        rows = select_period(sample, bars, bars[1].time, bars[2 + LOOKAHEAD].time)  # 종료 시각은 포함하지 않습니다.
        self.assertEqual(rows, [sample[1]])  # 결과까지 기간 안에 있는 후보만 남습니다.

    def test_training(self):  # 체결 표본과 보유 경로를 구분합니다.
        stats = self.result['training']  # 2023년까지의 학습 정보입니다.
        self.assertEqual((stats['candidates'], stats['fills']), (17156, 2011))  # 체결 후보 개수입니다.
        self.assertEqual((stats['trajectories'], stats['transitions']), (2910, 32010))  # 보유 상태 표본입니다.
        self.assertEqual(self.result['matched_attempts_2023'], 261)  # 비교군은 개발 기간의 주문 수만 맞춥니다.

    def test_candidate_metrics(self):  # 모의 계좌의 실제 진입과 전체 후보의 체결을 구분합니다.
        observed = [(p['candidates'], p['filled'], round(p['brier'], 4), round(p['mae'], 2), round(p['coverage'], 2)) for p in self.periods]  # 보고서의 표시 정밀도로 비교합니다.
        self.assertEqual(observed, [(8744, 1054, 0.0604, 3.18, 84.06), (3608, 331, 0.0580, 2.76, 78.55)])  # 두 기간에 동일한 지표를 확인합니다.

    def test_account_results(self):  # 주문 수, 실제 모의 진입, 보유한 봉 수, 누적 수익률과 낙폭 상한을 대조합니다.
        first = [(222, 130, 780, -1.91, 29.30), (222, 130, 780, 12.42, 17.98), (350, 197, 199, 27.54, 9.72), (505, 319, 322, 2.57, 14.66)]  # 2024~2025년의 원래 기록입니다.
        second = [(101, 41, 246, 8.09, 8.72), (101, 41, 246, 7.05, 8.50), (133, 59, 60, 1.05, 6.01), (175, 86, 87, 3.70, 7.01)]  # 2026년 2~11월의 원래 기록입니다.
        for period, expected in zip(self.periods, [first, second]):  # 적용한 판단 단계를 늘리며 대조합니다.
            rows = [period['policies'][key] for key in ('AB', 'ABC', 'ABCD', 'mean')]  # 평균값 비교군도 확인합니다.
            self.assertEqual([(r['attempts'], r['fills'], r['held4'], round(r['return_pct'], 2), round(r['dd_pct'], 2)) for r in rows], expected)  # 수익률과 낙폭 상한은 % 단위입니다.

    def test_equity_and_report(self):  # 청산 원장과 잔고 그래프의 일치를 확인합니다.
        for period in self.periods:  # 각 기간마다 잔고 100에서 시작합니다.
            final = period['policies']['ABCD']  # 최종 구성만 그래프로 제공합니다.
            points = period['equity']  # 시작점과 종료점도 포함합니다.
            self.assertEqual(len(points), final['fills'] + 2)  # 진입한 건마다 청산 기록이 있어야 합니다.
            self.assertTrue(all(a[0] < b[0] for a, b in zip(points, points[1:])))  # 경계와 청산 시각은 시간순입니다.
            self.assertAlmostEqual(points[-2][1] - 100, final['return_pct'])  # 마지막 청산 후 잔고가 수익률과 일치합니다.
        page = render(self.result)  # 재학습한 결과로 브라우저용 화면을 만듭니다.
        self.assertEqual(page.count('<svg '), 2)  # 두 기간의 그래프가 모두 포함됩니다.
        self.assertNotIn('<script', page)  # 보고서를 여는 데 자바스크립트가 필요하지 않습니다.

    def test_price_baselines(self):  # 초기의 다음 가격 변화율 예측도 다시 학습합니다.
        cmd = [sys.executable, '-B', '-X', 'utf8', 'src/baselines.py', '--summary']  # 현재 환경에서 같은 패키지를 사용합니다.
        output = subprocess.check_output(cmd, cwd=Path(__file__).resolve().parent, encoding='utf8')  # 초기 실험의 요약을 받습니다.
        rows = json.loads(output.splitlines()[-1])  # 마지막 줄의 수치만 읽습니다.
        actual = [(rows[k]['entries'], round(rows[k]['mae_pp'], 4), round(rows[k]['return_pct'], 2)) for k in ('1', '2-A', '2-B')]  # 구성별 결과입니다.
        self.assertEqual(actual, [(639, 0.9714, -77.94), (213, 0.9694, 9.87), (159, 0.9690, 56.47)])  # 가격 예측 오차와 계좌 수익률을 따로 비교합니다.


if __name__ == '__main__':  # 직접 실행할 때만 검사를 시작합니다.
    unittest.main()  # 하나라도 다르면 실패 상태를 반환합니다.
