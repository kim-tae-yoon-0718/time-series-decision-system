#@title ETH 4시간봉 가격 돌파·거래량·숏 진입 필터 비교
#@markdown 2020~2023년 안에서 후보를 선택하고 고정한 뒤 2024~2025년의 탐색적 재생 결과를 모델별로 기록한다.
import argparse  # 입력 데이터와 결과 경로를 해석한다.
import hashlib  # 재현에 필요한 파일 지문을 계산한다.
import json  # 비교표와 후보 선택 이력을 저장한다.
from dataclasses import replace  # 같은 시점과 정답을 유지하며 입력 표현만 바꾼다.
from datetime import datetime, timezone  # 실제 평가 구간을 UTC로 표시한다.
from pathlib import Path  # 파일 경로를 다룬다.
from statistics import fmean  # 거래량 기준값과 개발 폴드 점수를 계산한다.
import experiment_01 as base  # 기존 학습기·현금흐름·거래비용 계산을 그대로 쓴다.


SIZES = {"R3_price": 4, "R4_price_volume": 6}  # 두 입력 구성이 읽는 특성 수다.
GATES = ("none", "ema24", "rsi14", "ema24_rsi14")  # 숏 진입 때만 적용할 사전 고정 조건이다.
COST = 5.0 / 10000  # 원 차트의 편도 5bp 수수료, 기본 슬리피지 0bp다.


def market_features(bars):  # 가격·거래량·숏 필터 및 동일 시작점 지표 모델의 표본을 만든다.
    indicator_samples = base.feature_rows(bars)  # 기존 지표와 동일한 정답·체결 시점을 불러온다.
    source = {r.entry.time: r for r in indicator_samples}  # 다음 봉 시작 시각으로 원 표본을 찾는다.
    prices, indicators = [], []  # 가격 계열과 기존 지표 계열의 정렬된 자료다.
    ema = bars[0].close  # EMA는 첫 종가에서 시작해 이후 과거 방향으로 갱신한다.
    alpha = 2.0 / (24 + 1)  # 24봉 지수평균의 평활 계수다.
    for i, bar in enumerate(bars):  # 확정된 봉을 과거에서 미래로 한 번씩 읽는다.
        ema += alpha * (bar.close - ema)  # 현재 종가가 확정된 직후 쓸 수 있는 평균이다.
        if i < 24 or i + 2 >= len(bars):  # 이전 24봉과 두 실행 시가가 있어야 한다.
            continue  # 준비 기간과 끝부분을 제외한다.
        old = source[bars[i + 1].time]  # 정확히 같은 실행 시점의 기존 표본을 불러온다.
        history = bars[i - 24:i]  # 현재 봉을 제외해 과거 범위·거래량 기준을 만든다.
        values = []  # 나열 순서에 따라 가격만 또는 가격과 거래량을 선택한다.
        for length in (6, 24):  # 하루와 나흘 길이의 공통 공개 비교창이다.
            window = history[-length:]  # 해당 기간의 확정 봉을 뽑는다.
            values.append(bar.close / max(b.high for b in window) - 1)  # 직전 구간 고가 대비 종가 거리다.
            values.append(bar.close / min(b.low for b in window) - 1)  # 직전 구간 저가 대비 종가 거리다.
        average_volume = fmean(b.volume for b in history)  # 이전 24봉의 평균 거래량이다.
        ratio = bar.volume / average_volume if average_volume else 1.0  # 전 기간 거래량 0이면 중립값을 쓴다.
        values.extend((ratio, float(ratio >= 2.0)))  # 상대 거래량과 두 배 이상 급증 여부를 넣는다.
        values.extend((float(bar.close < ema), float(old.features[0] > -0.20)))  # EMA24 하회와 RSI14>40을 계산한다.
        prices.append(replace(old, features=tuple(values)))  # 뒤의 두 값은 숏 진입 필터 전용이다.
        indicators.append(old)  # 같은 워밍업을 적용한 이전 모델의 평가 자료다.
    return prices, indicators  # 두 정책을 동일 시점에서 대조할 수 있다.


def sides(rows, forecasts, threshold, gate):  # 연속 예측을 실행 가능한 상태 경로로 바꾼다.
    position = 0  # 각 평가 구간은 빈 계좌에서 출발한다.
    result = []  # 시가마다 선택된 방향을 순서대로 저장한다.
    rejected = 0  # 숏 후보가 실제로 거부된 의사결정 봉 수다.
    need_ema, need_rsi = "ema24" in gate, "rsi14" in gate  # 조건 조합을 분리한다.
    for row, value in zip(rows, forecasts):  # 해당 시점에 사용 가능한 입력과 모델 점수를 읽는다.
        wanted = int(value > threshold) - int(value < -threshold)  # 모델의 기본 방향 결정을 만든다.
        if gate != "none" and wanted == -1 and position != -1:  # 기존 숏 보유 중에는 필터를 다시 검사하지 않는다.
            ema_pass, rsi_pass = row.features[6:8]  # 주문 직전에 이미 확정된 필터 값이다.
            if (need_ema and not ema_pass) or (need_rsi and not rsi_pass):  # 선택한 조건을 하나라도 통과하지 못했는지 본다.
                wanted = 0  # 롱 청산은 진행하고 새 숏 진입만 보류한다.
                rejected += 1  # 차단된 봉 수를 기록한다.
        position = wanted  # 이 정책의 다음 판단에 적용할 실제 보유 방향이다.
        result.append(position)  # 시뮬레이터에 넘기는 목표 방향이다.
    return result, rejected  # 방향 경로와 필터의 작동 횟수를 돌려준다.


def state_path_metrics(rows, choice, levels, funding, fee=COST):  # 같은 방향 경로를 각 레버리지에서 평가한다.
    return {f"{lev}x": base.simulate(rows, choice, 0, lev, fee, funding) for lev in levels}  # 공통 시뮬레이터를 사용한다.


def build_development(rows, size):  # 시계열 순서상 과거 자료만 사용해 내부 검증 예측을 만든다.
    folds = []  # 두 연도의 독립 예측을 담는다.
    for year in (2022, 2023):  # 이전 실험과 같은 개발 검증 연도다.
        train = base.interval(rows, 2020, year)  # 해당 연도 전에 완결된 정답을 사용한다.
        evaluation = base.interval(rows, year, year + 1)  # 해당 연도 자체의 평가 자료다.
        score = base.predict("lightgbm", train, evaluation, size)  # 사전 고정한 구조의 모델을 적합한다.
        folds.append((year, evaluation, score))  # 임계값·필터 비교에서 동일한 예측을 재사용한다.
    return folds  # 모든 후보가 공유할 개발 재생값이다.


def development_trial(folds, family, threshold, gate, funding):  # 한 후보를 개발 기간 안에서만 채점한다.
    metrics = {}  # 각 개발 연도의 거래 성과를 저장한다.
    for year, rows, forecasts in folds:  # 2022년과 2023년을 따로 평가한다.
        choices, rejected = sides(rows, forecasts, threshold, gate)  # 해당 조건의 진입 정책을 재생한다.
        period = state_path_metrics(rows, choices, (1, 2), funding)  # 두 노출에 같은 비용을 적용한다.
        period["short_rejected_bars"] = rejected  # 숏 진입 보류 횟수를 구분한다.
        metrics[str(year)] = period  # 개발 연도별 증거를 남긴다.
    return {  # 평가 항목과 고정 모델 정보를 묶는다.
        "family": family,  # 가격 또는 가격·거래량 특징이다.
        "threshold": threshold,  # 이 후보의 무포지션 수익률 경계다.
        "short_gate": gate,  # 신규 숏에 적용할 조건이다.
        "development_1x_mean_net_pct": fmean(y["1x"]["return_pct"] for y in metrics.values()),  # 두 개발 연도 평균 순수익률이다.
        "development_folds": metrics,  # 원래 개발 폴드의 손익·비용·낙폭이다.
    }  # 하나의 후보 기록이다.


def best(trials):  # 개발 구간의 점수만 사용하는 선택 규칙이다.
    return max(trials, key=lambda item: item["development_1x_mean_net_pct"])  # 동점은 원래 순서의 단순 후보를 우선한다.


def policy(config):  # 복잡한 행별 기록을 제거한 고정 정책 요약이다.
    return {name: config[name] for name in ("family", "threshold", "short_gate", "development_1x_mean_net_pct")}  # 선택 근거와 설정을 남긴다.


def window_result(rows, forecasts, chosen, funding):  # 고정 후보의 계좌 경로를 재평가한다.
    choices, rejected = sides(rows, forecasts, chosen["threshold"], chosen["short_gate"])  # 모델 자신의 이전 결정으로 재생한다.
    metrics = state_path_metrics(rows, choices, (1, 2), funding)  # 기본 수수료와 펀딩으로 평가한다.
    metrics["stress_extra_2bps"] = state_path_metrics(rows, choices, (1, 2), funding, COST + 0.0002)  # 후보 재선택 없이 추가 편도 2bp를 시험한다.
    metrics["short_rejected_bars"] = rejected  # 신규 숏을 취소한 판단 시점을 센다.
    metrics["positive_return_both"] = all(metrics[k]["return_pct"] > 0 for k in ("1x", "2x"))  # 양 레버리지 흑자 여부다.
    metrics["mdd_1x_below_15"] = metrics["1x"]["mdd_intrabar_upper_pct"] < 15  # 1배의 보수적 낙폭 기준 통과 여부다.
    metrics["mdd_2x_at_most_25_reference"] = metrics["2x"]["mdd_intrabar_upper_pct"] <= 25  # 25% 내외 비교용 엄격한 참조선이다.
    return metrics  # 성과와 조건 충족 여부를 넘긴다.


def run(args):  # 개발 선택 이후 마지막에만 2024~2025년 자료를 연다.
    if args.output.exists():  # 이미 생성한 결과를 덮어쓰지 않는다.
        raise FileExistsError(args.output)  # 경로가 충돌한 실행을 중단한다.
    import lightgbm  # 실제 실험의 모델 버전을 기록한다.
    bars = base.read_bars(args.input)  # 이전과 동일한 검증 절차로 시장 자료를 가져온다.
    funding = base.read_funding(args.funding_input)  # 실제 펀딩률·해당 마크가격을 불러온다.
    primary = json.loads(args.primary.read_text(encoding="utf-8"))  # 최초 실험에서 고정한 지표 후보를 읽는다.
    prices, indicators = market_features(bars)  # 모델별 표본 시작점과 정답을 통일한다.
    folds = {key: build_development(prices, size) for key, size in SIZES.items()}  # 개발 후보만 먼저 학습한다.
    family_trials, locks = {}, {}  # 실험별 후보와 고정값을 담는다.
    for family, predictions in folds.items():  # 가격 모델과 가격·거래량 모델을 각각 선택한다.
        trials = [development_trial(predictions, family, t, "none", funding) for t in base.THRESHOLDS]  # 같은 경계 3개를 비교한다.
        family_trials[family] = trials  # 채택과 기각 결과를 모두 보존한다.
        locks[family] = best(trials)  # 각 모델 계열에서 개발 우승자를 고정한다.
    parent = best(list(locks.values()))  # 개발 구간에서 더 나은 입력 표현을 숏 필터 실험의 고정 기준으로 삼는다.
    parent_family, cut = parent["family"], parent["threshold"]  # 이후 입력과 경계값을 바꾸지 않는다.
    gate_trials = [development_trial(folds[parent_family], parent_family, cut, gate, funding) for gate in GATES]  # 필터 유무만 바꿔 네 가지를 비교한다.
    family_trials["R5_short_entry_gate"] = gate_trials  # 모든 숏 필터 개발 결과를 기록한다.
    locks["R5_short_entry_gate"] = best(gate_trials)  # 무필터 포함 개발 점수 최상위를 고정한다.
    champion = best(list(locks.values()))  # 검증 기간에 접근하기 전 후속 실험 전체 우승자를 고정한다.
    original = primary["winner"]  # 최초 지표 모델의 기존 경계와 입력 조합이다.
    reference = {"family": "R1_locked_indicator", "threshold": original["threshold"], "short_gate": "none"}  # 이전 우승자 설정을 가져온다.
    dev_reference = build_development(indicators, base.FEATURES[original["feature_set"]])  # 동일 워밍업 지표 비교 모델을 재학습한다.
    ref_trial = development_trial(dev_reference, reference["family"], reference["threshold"], "none", funding)  # 이전 우승자 고정 경계를 공통 표본에서 채점한다.
    summaries = {"R1_locked_indicator": ref_trial, **locks}  # 개발 선정 후보를 이름별로 관리한다.
    families = {**SIZES, "R1_locked_indicator": base.FEATURES[original["feature_set"]]}  # 필요한 세 최종 재학습의 입력 크기다.
    cache = {}  # 한 번 학습한 예측을 숏 필터 후보와 공유한다.
    for family, size in families.items():  # 각 입력별 LightGBM을 동일한 범위로 재학습한다.
        rows = indicators if family == "R1_locked_indicator" else prices  # 원래 계열에 맞는 입력을 사용한다.
        train, test = base.interval(rows, 2020, 2024), base.interval(rows, 2024, 2026)  # 이전과 같은 엄격한 시점 경계다.
        values = base.predict("lightgbm", train, train + test, size)  # 고정 모델로 적합도와 탐색적 검증 기간을 예측한다.
        cache[family] = {"train": (train, values[:len(train)]), "validation": (test, values[len(train):])}  # 구간별 점수를 보관한다.
    reports = {}  # 고정 후보의 비교 성과를 담는다.
    for name, chosen in summaries.items():  # 선정 후 수익률을 보고 모델을 다시 고르지 않는다.
        reports[name] = {w: window_result(rows, scores, chosen, funding) for w, (rows, scores) in cache[chosen["family"]].items()}  # 두 구간의 리플레이 결과다.
    check_rows, _ = cache[parent_family]["validation"]  # 공통 비교 기간을 선택한다.
    benchmark = {}  # 계속 롱 또는 계속 관망할 때의 성과를 계산한다.
    for name, side in (("long", 1), ("flat", 0)):  # 동일 비용·펀딩·초기 자본을 적용한다.
        benchmark[name] = state_path_metrics(check_rows, [side]*len(check_rows), (1, 2), funding)  # 실제 평가 기간에 두 노출을 재생한다.
    results = {  # 재현 정보와 후보 평가를 담는다.
        "lightgbm_version": lightgbm.__version__,  # 실제 모델 버전이다.
        "inputs_sha256": {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.input, args.funding_input, args.primary, Path(base.__file__), Path(__file__))},  # 원본과 실행 코드 지문이다.
        "validation_status": "Exploratory. R1 validation had already been inspected before R3-R5 were proposed. All R3-R5 choices locked on 2022/23 development folds.",  # 비교의 시간상 한계를 명시한다.
        "labels": "next executable open to following open return; fully closed 4H features only",  # 예측 대상과 시점이다.
        "policy_specs": "R3 signed close distance to prior 6/24 high/low; R4 adds current/prior24 mean volume and ratio>=2; R5 applies EMA24 close-below and/or RSI14>40 only when opening short.",  # 공개 실험용 고정 규칙이다.
        "risk_cost_model": "5bp fee, 0 primary slippage, exact funding rates with documented mark proxies. Conservative intrabar MDD upper bound; no exchange margin/rounding. State persists within each window.",  # 계좌 모형 가정이다.
        "rsi_reference_features": original["feature_set"],  # 공통 워밍업에서 다시 훈련한 지표 기준 모델이다.
        "development_trials": family_trials,  # 탈락한 후보의 개발 점수도 모두 공개한다.
        "development_locks": {name: policy(row) for name, row in summaries.items()},  # 계열별 선택과 이력을 고정한다.
        "development_champion_among_R3_R5": policy(champion),  # 후보가 선정된 근거는 개발 구간 점수다.
        "validation_period": [datetime.fromtimestamp(t, timezone.utc).isoformat() for t in (check_rows[0].entry.time, check_rows[-1].end_time)],  # 평가 시작·종료 시각이다.
        "validation_bars": len(check_rows),  # 각 후보가 공유한 판단 기회 수다.
        "model_comparisons": reports,  # 같은 표본으로 비교한 적합·검증 지표다.
        "validation_benchmarks": benchmark,  # 고정 기준선의 실제 성과다.
    }  # 연구 결과의 끝이다.
    with args.output.open("x", encoding="utf-8") as writer:  # 기존 실험 기록을 보호한다.
        json.dump(results, writer, ensure_ascii=False, indent=2, allow_nan=False)  # 수치 결과를 그대로 보존한다.
    for name, perf in reports.items():  # 검증 성과를 사람이 확인할 수 있게 보여준다.
        v = perf["validation"]  # 2024~2025년 탐색적 재생을 꺼낸다.
        print(name, "개발 점수", round(summaries[name]["development_1x_mean_net_pct"], 2), "1x·2x 순수익률", [round(v[k]["return_pct"], 2) for k in ("1x", "2x")], "MDD 상한", [round(v[k]["mdd_intrabar_upper_pct"], 2) for k in ("1x", "2x")])  # 주요 비교 지표를 요약한다.


if __name__ == "__main__":  # 직접 실행한 경우만 모델을 학습한다.
    parser = argparse.ArgumentParser(description="ETH 4시간봉 가격 돌파·거래량·숏 필터 후속 연구")  # 실행 옵션의 의미를 붙인다.
    parser.add_argument("--input", required=True, type=Path)  # 시세 CSV를 받는다.
    parser.add_argument("--funding-input", required=True, type=Path)  # 펀딩 CSV를 받는다.
    parser.add_argument("--primary", required=True, type=Path)  # 최초 실험의 고정 선택 결과를 받는다.
    parser.add_argument("--output", required=True, type=Path)  # 새 결과 파일을 지정한다.
    run(parser.parse_args())  # 사전 고정 실험을 한 차례 실행한다.
