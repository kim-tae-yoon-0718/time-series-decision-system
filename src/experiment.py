#@title 시계열 ML 실험 3-A~3-D 재현
#@markdown 고정된 과거 구간에서 모델을 학습하고 서로 겹치지 않는 두 기간에 같은 정책을 적용합니다.
from datetime import datetime, timezone  # 연도와 월의 경계를 UTC로 통일합니다.
from statistics import median  # 개발 구간의 주문 횟수가 같은 기준값 중 중앙값을 고릅니다.

import lightgbm as lgb  # 조건부 손실 분포의 80분위수를 학습합니다.
import numpy as np  # 시점별 롱·숏 후보 쌍을 같은 행에 배치합니다.

from . import core as c  # 원 실험의 데이터 처리와 모델링 함수를 공유합니다.
from .inputs import load_inputs  # 검증된 가격과 펀딩 자료를 읽습니다.

GATE = 0.0025  # 원래 개발 구간에서 고정한 주문 선별 기준입니다.
LOOKAHEAD = c.TTL - 1 + c.HORIZON  # 마지막 체결 기회부터 최대 보유 후 청산 시가까지 14칸이 필요합니다.


def utc(year, month=1):  # UTC 자정으로 비교 구간의 경계를 만듭니다.
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())  # 가격 파일과 같은 초 단위로 반환합니다.


def label_time(seconds):  # 그래프에 쓸 시각을 만듭니다.
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()  # 시간대가 있는 문자열로 저장합니다.


def select_period(rows, bars, begin, end):  # 거래 결과가 경계를 넘어가는 후보는 제외합니다.
    return [(i, pair) for i, pair in rows if i + LOOKAHEAD < len(bars) and begin <= bars[i].time and bars[i + LOOKAHEAD].time < end]  # 종료 시각은 포함하지 않습니다.


def fit(rows, bars, funding, cutoff):  # 각 모델의 정답까지 학습 구간 안에 있는 사례만 허용합니다.
    train = [row for row in rows if bars[row[0] + c.TTL + c.HOLD - 1].time < cutoff]  # 3-A~C의 정답은 6개 구간 보유를 기준으로 만듭니다.
    a, b, params = c.fit_entry(train)  # 모든 후보에서 체결을, 가상 체결 후보에서 순손익률을 학습합니다.
    filled = [item for _, pair in train for item in pair if item[1][0]]  # 조건부 예측의 학습 대상을 고릅니다.
    x = np.array([item[0] for item in filled])  # 주문 시점에 알 수 있는 특성만 사용합니다.
    y = np.array([loss(item) for item in filled])  # 주문마다 보유 중 가장 큰 손실을 구합니다.
    risk = lgb.train(dict(params, objective='quantile', alpha=0.80), lgb.Dataset(x, label=y), num_boost_round=100)  # 3-C 손실 상한 예측을 학습합니다.
    cap = float(np.median(risk.predict(x, num_threads=1)))  # 수량을 줄이기 시작할 기준은 학습 자료로만 계산합니다.
    d, counts = c.fit_exit([bar for bar in bars if bar.time < cutoff], funding)  # 3-D 보유 가치 모델 11개를 역순으로 훈련합니다.
    stats = dict(candidates=2 * len(train), fills=len(filled), trajectories=counts['paired_long_short_trajectories'], transitions=counts['counterfactual_hold_transitions'])  # 훈련 표본의 단위를 구분합니다.
    stats.update(fill_rate=len(filled) / (2 * len(train)), mean_net=float(np.mean([item[1][2][-1] for item in filled])), cap=cap)  # 비교에 쓸 기준값입니다.
    return (a, b, risk, d), stats  # 모델과 학습 통계를 분리합니다.


def loss(item):  # 6구간 모의 경로의 최대 손실률입니다.
    return max(0.0, -min(item[1][2]))  # 이익 구간만 있다면 손실은 0입니다.


def predict(models, rows):  # 행마다 두 방향의 후보를 채점합니다.
    x = np.array([item[0] for _, pair in rows for item in pair])  # [첫 시점 롱, 첫 시점 숏, 다음 시점 롱, ...] 순서입니다.
    return tuple(model.predict(x, num_threads=1).reshape(-1, 2) for model in models[:3])  # A, B, C 각각을 시점 × 방향으로 반환합니다.


def path(i, item, bars, funding, market, heads):  # 단일 후보의 체결 및 보유·청산을 4시간 단위로 재생합니다.
    features, label, _ = item  # 주문 전 특성과 원래 체결 여부를 분리합니다.
    side = int(features[0])  # 롱은 1이고 숏은 -1입니다.
    stop = round(bars[i - 1].close * (1 + side * features[1]), 2)  # 직전 종가와 거리로 후보 주문 가격을 복원합니다.
    j = next((k for k in range(i, i + c.TTL) if (bars[k].high >= stop if side > 0 else bars[k].low <= stop)), None)  # 최초 체결 봉을 찾습니다.
    if (j is not None) != bool(label[0]):  # 3-A와 3-D의 체결 판정이 같은지 확인합니다.
        raise ValueError('체결 판정 불일치')  # 결과가 다르면 중단합니다.
    if j is None:  # 미체결 주문도 유효 기간 동안 다음 주문을 막습니다.
        return False, i + c.TTL, (0.0,), 0  # 손익과 보유 구간 수는 0입니다.
    anchor = max(bars[j].open, stop) if side > 0 else min(bars[j].open, stop)  # 시가가 주문 가격을 넘으면 그 시가를 사용합니다.
    changes, peak, close_next = -c.FEE, 0.0, False  # 진입 수수료를 먼저 차감합니다.
    marks = [changes]  # 봉 안에서의 평가 잔고 경로도 기록합니다.
    for k in range(j, j + c.HORIZON + 1):  # 최대 12구간의 보유와 청산 시점을 확인합니다.
        bar = bars[k]  # 이번 4시간봉입니다.
        if k > j:  # 진입 이전의 펀딩은 부과하지 않습니다.
            for time, amount, _ in funding.get(bar.time - c.HOURS4, ()):  # 경계에 해당하는 펀딩만 적용합니다.
                if time != bar.time:  # 결제 시각이 다른 자료를 임의로 섞지 않습니다.
                    raise ValueError('펀딩 시각 불일치')  # 잘못된 과금 경로를 막습니다.
                marks.append(changes + side * (bar.open / anchor - 1))  # 결제 직전 평가손익입니다.
                changes -= side * amount / anchor  # 양 방향에 반대로 부과됩니다.
        if close_next:  # 직전 마감에서 정한 청산을 다음 봉의 시가에 처리합니다.
            gross = changes + side * (bar.open / anchor - 1)  # 청산 수수료 전 손익입니다.
            marks.extend((gross, gross - c.FEE * bar.open / anchor))  # 청산 비용을 차감합니다.
            return True, k + 1, tuple(marks), k - j  # 체결 여부, 다음 주문 시점, 경로와 보유 구간 수입니다.
        prices = (bar.high, bar.low) if side > 0 else (bar.low, bar.high)  # 유리한 가격 후 불리한 가격을 가정해 낙폭 상한을 계산합니다.
        marks.extend(changes + side * (price / anchor - 1) for price in (*prices, bar.close))  # 종가까지의 경로를 추가합니다.
        age = k - j + 1  # 진입 후 지난 4시간 구간 수입니다.
        peak = max(peak, side * (bar.close / anchor - 1))  # 완료된 봉의 종가만 사용합니다.
        state = c.vector(market[k], side, anchor, age, peak)  # 현재 보유 상태와 시장 특성을 결합합니다.
        close_next = age >= c.HORIZON or heads[age].predict(np.asarray([state]), num_threads=1)[0] <= 0  # 한 구간 더 보유할 가치가 양수일 때만 연장합니다.
    raise ValueError('최대 보유 구간 이후 미청산')  # 다음 구간으로 넘어간 주문이 없는지 확인합니다.


def make_paths(rows, bars, funding, market, heads=None):  # 동일한 후보를 두 가지 청산 규칙으로 평가합니다.
    if heads is None:  # 고정 6구간 청산 경로입니다.
        return [(i, [(*item[1], c.HOLD if item[1][0] else 0) for item in pair]) for i, pair in rows]  # 3-A~C에 사용한 표준 수수료 정답을 재사용합니다.
    return [(i, [path(i, item, bars, funding, market, heads) for item in pair]) for i, pair in rows]  # 3-D는 상태별로 청산을 다시 판단합니다.


def replay(paths, scores, gate, bars, risk=None, cap=None):  # 미체결 대기와 기존 포지션을 반영한 단일 계좌입니다.
    available = attempts = fills = held = 0  # 다음 주문 허용 시점과 횟수를 초기화합니다.
    cash, dd, equity = 1.0, c.Drawdown(), []  # 각 검증 기간은 현금 100%로 시작합니다.
    for n, ((i, options), side) in enumerate(zip(paths, scores.argmax(axis=1))):  # 같은 시점의 두 방향에서 높은 점수를 하나 선택합니다.
        if i < available or scores[n, side] < gate:  # 대기·보유 중이거나 점수가 기준에 못 미치면 건너뜁니다.
            continue  # 이미 열린 포지션에 추가 주문하지 않습니다.
        filled, available, marks, age = options[side]  # 선택한 경로가 끝날 때까지 계좌를 점유합니다.
        attempts += 1  # 미체결도 시도에 포함됩니다.
        if not filled:  # 기한이 지난 주문은 손익에 영향을 주지 않습니다.
            continue  # 다음 허용 시점에 다시 판단합니다.
        fills += 1  # 실제 모의 진입 건수입니다.
        held += age  # 한 구간은 4시간입니다.
        r = float(risk[n, side]) if risk is not None else 0  # 위험 모델을 끈 비교군에는 축소를 적용하지 않습니다.
        weight = c.STAKE * min(1.0, cap / r) if r > 0 else c.STAKE  # 예상 손실이 기준을 넘을 때만 비중을 줄입니다.
        for mark in marks:  # 고점 대비 낙폭에는 보유 중 가격 경로도 반영합니다.
            dd.mark(max(0.0, cash * (1 + weight * mark)))  # 청산 후 잔고만 보면 생기는 낙폭 과소평가를 피합니다.
        cash *= 1 + weight * marks[-1]  # 비용을 반영한 손익을 다음 주문의 잔고에 누적합니다.
        if cash <= 0:  # 가정한 자본 범위를 벗어나면 중단합니다.
            raise ValueError('계좌 잔고가 소진됐습니다.')  # 추가 거래를 만들지 않습니다.
        equity.append([label_time(bars[available - 1].time), cash * 100])  # 청산 직후의 잔고만 그래프로 표시합니다.
    return dict(attempts=attempts, fills=fills, held4=held, return_pct=100 * (cash - 1), dd_pct=100 * dd.value), equity  # 계좌 통계와 그래프를 분리합니다.


def calibrate(rows, bars, funding, market):  # 평균 순손익률로 대체한 비교군의 기준을 2023년에 맞춥니다.
    models, stats = fit(rows, bars, funding, utc(2023))  # 2022년 말까지의 결과만 학습합니다.
    dev = select_period(rows, bars, utc(2023), utc(2024))  # 2023년만 사용합니다.
    p, payoff, _ = predict(models, dev)  # 체결 확률과 조건부 순손익률을 구합니다.
    paths = make_paths(dev, bars, funding, market, models[3])  # 청산은 양쪽에 동일하게 적용합니다.
    target = replay(paths, p * payoff, GATE, bars)[0]['attempts']  # 기준 계좌의 주문 수입니다.
    constant = p * stats['mean_net']  # 주문별 손익 예측을 학습 평균으로 대체합니다.
    chosen = constant.argmax(axis=1)  # 비교군 방향을 미리 계산합니다.
    stream = [(i, pair[side][1], scores[side]) for (i, pair), side, scores in zip(paths, chosen, constant)]  # 주문 후 다음 허용 시점을 함께 기록합니다.
    def count(gate):  # 동일한 계좌 제약으로 주문 횟수만 계산합니다.
        available = attempts = 0  # 각 기준점마다 초기화합니다.
        for i, end, score in stream:  # 시간순으로 시도 여부를 계산합니다.
            if i >= available and score >= gate:  # 기존 주문이 종료된 뒤에만 새로 시도합니다.
                attempts += 1  # 발행한 주문 수를 늘립니다.
                available = end  # 계좌를 다음 판단 가능 시점까지 잠급니다.
        return attempts  # 수익률은 기준값 선택에 사용하지 않습니다.
    matching = [float(k) for k in np.unique(constant.max(axis=1)) if count(k) == target]  # 원 실험에서 같은 주문 수를 만든 후보입니다.
    if not matching or count(median(matching)) != target:  # 재현 조건이 맞는지 검사합니다.
        raise ValueError('2023년 비교군의 주문 수가 일치하지 않습니다.')  # 검증 기간에서 기준을 다시 고르지 않습니다.
    return median(matching), target  # 고정한 비교군 기준과 주문 수입니다.


def evaluate(rows, bars, funding, market, models, stats, gate, name, begin, end):  # 한 검증 기간에서 예측과 계좌 지표를 따로 계산합니다.
    subset = select_period(rows, bars, begin, end)  # 이 기간 안에서 정산 가능한 후보만 남깁니다.
    p, net, risk = predict(models, subset)  # 모델은 이 단계에서 갱신하지 않습니다.
    items = [item for _, pair in subset for item in pair]  # 후보별 모델 지표를 만듭니다.
    filled = np.array([item[1][0] for item in items])  # 과거에 조건부 주문만 걸었다면 체결됐을 후보입니다.
    actual = np.array([item[1][2][-1] for item in items])[filled]  # 가상 체결 건만 조건부 손익률을 갖습니다.
    observed = np.array([loss(item) for item in items])[filled]  # 같은 조건의 보유 중 최대 손실입니다.
    metrics = dict(name=name, candidates=len(items), filled=int(filled.sum()))  # 두 방향의 후보와 개별 체결을 구분합니다.
    metrics['brier_base'] = float(np.mean((stats['fill_rate'] - filled) ** 2))  # 학습 기간 체결 비율을 모두에게 적용합니다.
    metrics['brier'] = float(np.mean((p.ravel() - filled) ** 2))  # 각 체결 확률의 제곱오차를 평균합니다.
    metrics['mae_base'] = float(100 * np.abs(stats['mean_net'] - actual).mean())  # 학습 평균을 사용한 오차입니다.
    metrics['mae'] = float(100 * np.abs(net.ravel()[filled] - actual).mean())  # 조건부 순손익률 오차를 %p로 나타냅니다.
    metrics['coverage'] = float(100 * np.mean(observed <= risk.ravel()[filled]))  # 실제 최대 손실이 예측 범위 안에 든 비율입니다.
    fixed = make_paths(subset, bars, funding, market)  # 6구간 후 청산하는 정책입니다.
    dynamic = make_paths(subset, bars, funding, market, models[3])  # 보유 가치를 판단하는 정책입니다.
    ab, _ = replay(fixed, p * net, GATE, bars)  # 주문 선별만 적용합니다.
    abc, _ = replay(fixed, p * net, GATE, bars, risk, stats['cap'])  # 수량 조정까지 적용합니다.
    abcd, curve = replay(dynamic, p * net, GATE, bars, risk, stats['cap'])  # 청산 판단까지 적용한 결과입니다.
    mean, _ = replay(dynamic, p * stats['mean_net'], gate, bars, risk, stats['cap'])  # 학습 평균으로 바꾼 대조군입니다.
    metrics['policies'] = dict(AB=ab, ABC=abc, ABCD=abcd, mean=mean)  # 비교 표에 들어가는 네 계좌입니다.
    metrics['equity'] = [[label_time(begin), 100.0], *curve, [label_time(end), 100 + abcd['return_pct']]]  # 마지막 경계까지 잔고를 유지합니다.
    return metrics  # 표시용 반올림은 보고서에서 수행합니다.


def run():  # 학습과 검증을 순서대로 실행합니다.
    bars, funding = load_inputs()  # 마감된 고정 시세만 불러옵니다.
    rows, market = c.rows(bars, funding), c.market_rows(bars)  # 각 시점의 주문 후보와 상태 변수를 만듭니다.
    gate, target = calibrate(rows, bars, funding, market)  # 개발 구간에서 대조군의 시도 횟수를 맞춥니다.
    models, stats = fit(rows, bars, funding, utc(2024))  # 최종 학습을 2023년 말에 마칩니다.
    windows = [('2024–2025', utc(2024), utc(2026)), ('2026.02–11', utc(2026, 2), utc(2026, 12))]  # 두 기간은 별도 계좌입니다.
    periods = [evaluate(rows, bars, funding, market, models, stats, gate, *window) for window in windows]  # 같은 모델과 기준을 그대로 적용합니다.
    return dict(training=stats, mean_gate=gate, matched_attempts_2023=target, periods=periods)  # 재현에 필요한 전체 지표입니다.
