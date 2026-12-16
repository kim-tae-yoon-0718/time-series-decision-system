#@title 실험 1·2-A·2-B — 4시간 뒤 가격 변화율 예측과 모의 거래 비교
#@markdown 공개 시세와 펀딩 자료만 사용합니다. 원래 실험 세 편을 차례로 실행해 비교표와 JSON을 local/baselines 아래에 저장합니다.
import sys  # 상위 실행기에서 요청한 출력 형식을 구분합니다.
import json  # 실험별 집계 결과를 읽고 포트폴리오 비교표를 저장합니다.
from contextlib import redirect_stdout  # 세부 모델 비교 기록을 별도 파일에 보관합니다.
from datetime import datetime, timezone  # 실행마다 독립된 UTC 폴더를 만듭니다.
from pathlib import Path  # 현재 작업 위치와 무관하게 저장소의 자료를 찾습니다.
from statistics import fmean  # 평가 기간 가격 변화율의 절대 오차를 평균합니다.
from types import SimpleNamespace  # 원본 명령행 도구 세 개의 입력값을 묶습니다.

import experiment_01 as indicator  # RSI·슈퍼트렌드 계열 후보를 개발 구간에서 비교합니다.
import price_ablation as price  # 이전 고가·저가에서 떨어진 거리와 상대 거래량을 만듭니다.
import volume_sensitivity as volume  # 두 모델의 개발 구간 보유 빈도를 최대한 맞춰 비교합니다.

ROOT = Path(__file__).resolve().parents[1]  # 프로젝트 루트 폴더입니다.
MARKET = ROOT / 'data/BINANCE_ETHUSDT_PERP_4h_2020_2025.csv'  # 원래 사용한 4시간봉입니다.
FUNDING = ROOT / 'data/BINANCE_ETHUSDT_PERP_funding_2020_2025.csv'  # 계약 보유 중 발생한 펀딩입니다.


def summarize(rows, size, threshold, account):  # 예측 오차와 모의 계좌 결과를 구분합니다.
    train = indicator.interval(rows, 2020, 2024)  # 정답이 2023년 안에 관측된 표본만 학습합니다.
    test = indicator.interval(rows, 2024, 2026)  # 2024~2025년 안에 진입하고 결과를 알 수 있는 시점입니다.
    predicted = indicator.predict('lightgbm', train, test, size)  # 각 실험과 같은 특성 수로 평가 구간의 변화율을 재계산합니다.
    mae = 100 * fmean(abs(r.target - p) for r, p in zip(test, predicted, strict=True))  # 단위를 퍼센트포인트로 변환합니다.
    return {  # 예측 문턱과 그 문턱으로 얻은 원본 계좌 결과를 함께 기록합니다.
        'validation_bars': len(test), 'mae_pp': mae, 'threshold': threshold,  # 예측 자체의 평가 기준입니다.
        'entries': account['directional_entries'], 'exposure_bars': account['exposure_bars'],  # 진입한 횟수와 보유한 봉 수입니다.
        'mdd_upper_pct': account['mdd_intrabar_upper_pct'], 'return_pct': account['return_pct'],  # 봉 안의 보수적 낙폭 상한과 비용 반영 수익률입니다.
    }  # 명목 1배 결과만 비교표에 넣습니다.


def main():  # 세 실험을 정해진 순서로 실행합니다.
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')  # 같은 날 여러 번 돌려도 이전 기록을 유지합니다.
    out = ROOT / 'local' / 'baselines' / stamp  # 코드와 실행 결과를 분리합니다.
    out.mkdir(parents=True, exist_ok=False)  # 기존 실행을 덮어쓰지 않습니다.
    primary = out / 'experiment_01_primary.json'  # 실험 1에서 선택한 지표 조합을 남깁니다.
    comparison = out / 'price_ablation.json'  # 개발 구간에서 선택한 모델별 원래 문턱을 보존합니다.
    sensitivity = out / 'volume_sensitivity.json'  # 같은 문턱 비교와 보유 빈도 비교를 모두 보존합니다.
    inputs = dict(input=MARKET, funding_input=FUNDING)  # 세 실험에 같은 시세와 펀딩 자료를 사용합니다.
    print('실험 1·2-A·2-B를 학습하고 과거 시세를 재생합니다.', flush=True)  # 학습이 시작되었음을 알립니다.
    with (out / 'details.txt').open('x', encoding='utf-8') as details, redirect_stdout(details):  # 원본 실행기의 추가 결과를 분리합니다.
        indicator.run(SimpleNamespace(**inputs, output=primary, model='lightgbm', fee_bps=5.0, slippage_bps=0.0))  # 원래 실험의 편도 수수료 0.05%와 슬리피지 0을 사용합니다.
        price.run(SimpleNamespace(**inputs, primary=primary, output=comparison))  # 확정 봉 가격과 거래량 모델을 학습합니다.
        volume.run(SimpleNamespace(**inputs, comparison=comparison, output=sensitivity))  # 2022~2023년의 보유 빈도를 기준으로 진입 문턱을 정합니다.
    first = json.loads(primary.read_text(encoding='utf-8'))  # 최초 지표 실험의 원본 학습 범위를 유지합니다.
    matched = json.loads(sensitivity.read_text(encoding='utf-8'))['comparisons']['matched_development_coverage']  # 포트폴리오의 2-A와 2-B는 이 조건의 결과입니다.
    bars = indicator.read_bars(MARKET)  # 가격 변화율 MAE 계산용 시세를 읽습니다.
    prices, _ = price.market_features(bars)  # 고가·저가 거리 네 개와 거래량 특성 두 개를 사용합니다.
    winner = first['winner']  # 2022년과 2023년의 모의 성과를 기준으로 정한 지표 조합입니다.
    results = {'1': summarize(indicator.feature_rows(bars), indicator.FEATURES[winner['feature_set']], winner['threshold'], first['windows']['validation_2024_2025']['1x'])}  # 지표 실험에 쓰인 원래 표본 그대로입니다.
    for name, key in [('2-A', 'R3_price'), ('2-B', 'R4_price_volume')]:  # 가격만 사용한 실험과 거래량을 추가한 실험입니다.
        trial = matched[key]  # 개발 구간 보유 빈도를 맞춘 비교 조건입니다.
        results[name] = summarize(prices, price.SIZES[key], trial['threshold'], trial['validation']['1x'])  # 모의 계좌 규모를 1배로 통일합니다.
    (out / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')  # 재검산에 필요한 반올림 전 수치를 보존합니다.
    print('2024~2025년 모의 재생 · 명목 1배 · 편도 수수료 0.05%와 펀딩 반영')  # 과거 모의 결과임을 밝힙니다.
    print('실험    MAE(%p)    진입(회)    보유(봉)    낙폭 상한    누적 수익률')  # 숫자 열과 단위를 안내합니다.
    for name, r in results.items():  # 포트폴리오 실험 순서대로 비교합니다.
        print(f"{name:<5} {r['mae_pp']:>8.4f} {r['entries']:>10} {r['exposure_bars']:>11} {r['mdd_upper_pct']:>11.2f}% {r['return_pct']:>12.2f}%")  # 가독성을 위해 화면만 반올림합니다.
    print('2-A와 2-B는 개발 기간의 보유 빈도를 맞춘 탐색적 비교입니다. 검증 기간의 보유 횟수는 달라질 수 있습니다.')  # 해당 문턱을 검증 기간에 다시 고르지 않습니다.
    if '--summary' in sys.argv:  # 전체 보고서 실행기에는 이번 수치만 JSON으로 전달합니다.
        print(json.dumps(results, allow_nan=False))  # 파일명이나 화면 언어에 의존하지 않습니다.
    else:  # 개별 실행에서는 결과 위치를 표시합니다.
        print('결과 폴더', out.relative_to(ROOT))  # 실행별 요약과 원본 지표의 경로입니다.


if __name__ == '__main__':  # 다른 코드가 이 모듈을 가져올 때는 계산을 시작하지 않습니다.
    main()  # 저장소의 공개 자료만 사용해 오프라인으로 실행합니다.
