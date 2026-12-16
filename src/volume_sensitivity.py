#@title 가격 돌파와 거래량 모델의 동일 경계·개발 노출 비교
#@markdown 동일 예측 경계와 개발 구간의 보유 빈도를 맞춘 경계에서 두 모델의 검증기간 수익·낙폭·노출을 비교한다.
import argparse  # 입력과 출력 경로를 읽는다.
import hashlib  # 실행 파일과 원자료의 지문을 보존한다.
import json  # 고정한 실험 조건과 성과를 저장한다.
from bisect import bisect_right  # 엄격한 부등식으로 경계 이상 노출 수를 계산한다.
from pathlib import Path  # 파일을 다룬다.
import experiment_01 as base  # 최초 실험에서 검증한 체결·비용 모형을 쓴다.
import price_ablation as ab  # 가격 및 거래량 모형, 개발용 예측을 재현한다.


def count_at(sorted_abs, cut):  # 경계보다 절댓값이 큰 예측의 개수를 센다.
    return len(sorted_abs) - bisect_right(sorted_abs, cut)  # 경계와 같은 예측값은 제외한다.


def nearest_coverage(sorted_abs, wanted):  # 개발 자료에서만 보유 봉 수가 가장 비슷한 경계를 선택한다.
    candidates = [0.0, *sorted(set(sorted_abs))]  # 관측된 크기의 동률도 함께 처리한다.
    return min(candidates, key=lambda t: (abs(count_at(sorted_abs, t) - wanted), -t))  # 같은 차이면 더 높은 경계를 택한다.


def metrics(rows, predictions, cut, funding):  # 같은 수수료와 펀딩으로 고정 정책을 비교한다.
    choices, _ = ab.sides(rows, predictions, cut, "none")  # 숏 입장 필터는 양쪽 모두 끈다.
    outcome = ab.state_path_metrics(rows, choices, (1, 2), funding)  # 레버리지별 순손익과 낙폭이다.
    outcome["coverage_pct"] = 100 * sum(bool(s) for s in choices) / len(choices)  # 실제 보유 비율을 표시한다.
    return outcome  # 방향 진입·보유량과 함께 확인할 수 있다.


def run(args):  # 후속 비교의 고정 경계를 만든 뒤 평가한다.
    if args.output.exists():  # 기존 결과를 보호한다.
        raise FileExistsError(args.output)  # 새 실행 파일 경로가 필요하다.
    source = json.loads(args.comparison.read_text(encoding="utf-8"))  # 기존의 확정된 R4 정책을 읽는다.
    cut = source["development_locks"]["R4_price_volume"]["threshold"]  # R4의 개발 시점에서 선택했던 경계를 사용한다.
    rows, _ = ab.market_features(base.read_bars(args.input))  # 같은 워밍업·같은 학습 정답이다.
    funding = base.read_funding(args.funding_input)  # 같은 펀딩 현금흐름이다.
    folds = {f: ab.build_development(rows, n) for f, n in ab.SIZES.items()}  # 2022·2023년 개발용 독립 점수를 생성한다.
    absolute = {}  # 모델별 개발 예측 크기를 담는다.
    for family, fold_list in folds.items():  # 각각의 연도에서 나온 과거까지의 예측을 모은다.
        absolute[family] = sorted(abs(v) for _, _, scores in fold_list for v in scores)  # 경계를 위한 누적 분포를 만든다.
    target = count_at(absolute["R4_price_volume"], cut)  # R4의 실제 개발 구간 노출 수다.
    matched = nearest_coverage(absolute["R3_price"], target)  # 같은 수를 목표로 과거 자료만 보고 R3 경계를 정한다.
    plans = {  # 최종 재생을 보기 전에 두 비교 조건을 고정한다.
        "same_score_threshold": {"R3_price": cut, "R4_price_volume": cut},  # 두 모형에 같은 절대 수익 경계를 적용한다.
        "matched_development_coverage": {"R3_price": matched, "R4_price_volume": cut},  # 개발 노출 비율을 맞춘다.
    }  # 검증 기간의 거래 수로 경계를 맞추지 않는다.
    train = base.interval(rows, 2020, 2024)  # 네 해의 전체 학습 구간이다.
    test = base.interval(rows, 2024, 2026)  # 기존 후속 연구가 이미 열어 본 평가 구간이다.
    forecasts = {f: base.predict("lightgbm", train, test, n) for f, n in ab.SIZES.items()}  # 고정한 두 입력의 모델을 재학습한다.
    results = {}  # 두 검증 비교를 쌓는다.
    for label, pair in plans.items():  # 미리 고정한 두 가지 비교에 한해서만 평가한다.
        results[label] = {}  # 단일 비교의 산출값을 정리한다.
        for family, threshold in pair.items():  # 각 쪽의 개발·검증 노출을 함께 기록한다.
            values = absolute[family]  # 두 개발 연도의 전체 예측 분포다.
            hold = metrics(test, forecasts[family], threshold, funding)  # 실제 검증기간의 모의 성과를 집계한다.
            results[label][family] = {  # 경계와 개발 구간의 빈도를 명시한다.
                "threshold": threshold,  # 소수 단위 기대수익 경계다.
                "development_exposed_bars": count_at(values, threshold),  # 두 개발 연도에서 노출한 봉 수다.
                "development_bars": len(values),  # 개발 봉의 전체 분모다.
                "validation": hold,  # 검증 기간의 실제 노출·성과다.
            }  # 입력별 비교 기록의 끝이다.
    out = {  # 후속 분석에 대한 출처와 한계를 기록한다.
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.input, args.funding_input, args.comparison, Path(base.__file__), Path(ab.__file__), Path(__file__))},  # 의존 파일의 지문이다.
        "design": "Sensitivity requested after first R4 validation result. Match count of exposed bars in concatenated 2022–23 out-of-fold predictions. No use of 2024–25 to tune thresholds. Identical LightGBM configuration across both feature sets.",  # 설계와 해석 범위다.
        "validation_bars": len(test),  # 각 정책의 동일한 검증 기회다.
        "comparisons": results,  # 동일 절댓값·동일 개발 노출 비교 결과다.
    }  # 결과 기록의 끝이다.
    with args.output.open("x", encoding="utf-8") as dest:  # 새 파일에 한 번만 생성한다.
        json.dump(out, dest, ensure_ascii=False, indent=2, allow_nan=False)  # 수치와 분모를 보존한다.
    for label, pair in results.items():  # 두 비교의 주요 수치를 화면에 정리한다.
        for family, item in pair.items():  # 가격·가격+거래량 결과를 각각 꺼낸다.
            score = item["validation"]  # 검증 계좌 결과다.
            print(label, family, "기준", item["threshold"], "노출봉", score["1x"]["exposure_bars"], "1x 수익률·MDD", round(score["1x"]["return_pct"], 2), round(score["1x"]["mdd_intrabar_upper_pct"], 2))  # 고정 정책을 사람이 확인한다.


if __name__ == "__main__":  # 직접 실행한 경우에만 계산한다.
    parser = argparse.ArgumentParser(description="거래량 추가 효과의 경계·노출 민감도 검사")  # 명령행 설명이다.
    parser.add_argument("--input", required=True, type=Path)  # 시장 시세 파일이다.
    parser.add_argument("--funding-input", required=True, type=Path)  # 실제 펀딩률·가격 파일이다.
    parser.add_argument("--comparison", required=True, type=Path)  # 고정한 실험 설정 기록이다.
    parser.add_argument("--output", required=True, type=Path)  # 새 결과 경로다.
    run(parser.parse_args())  # 지정한 입력을 사용해 비교한다.
