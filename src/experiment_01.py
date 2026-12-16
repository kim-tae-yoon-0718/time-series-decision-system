#@title ETH 4시간봉 RSI·슈퍼트렌드 수익률 학습과 독립 검증
#@markdown 공개 시세 CSV로 개발 기간의 후보를 고정한 뒤 2024~2025년을 한 번 평가하고, 수익률·낙폭·비용을 새 JSON 파일에 기록한다.
import argparse  # 실행 옵션을 해석한다.
import csv  # 시세 CSV를 읽는다.
import hashlib  # 원본 파일의 지문을 계산한다.
import json  # 결과를 구조화된 파일로 저장한다.
import math  # 수치 검증과 표준화를 수행한다.
import platform  # 재현을 위해 Python 버전을 남긴다.
from collections import defaultdict  # 각 봉 끝에서 결제할 펀딩 이벤트를 모은다.
from dataclasses import dataclass  # 봉과 예시 한 건의 자료 구조를 정의한다.
from datetime import datetime, timezone  # 모든 시각을 UTC에 맞춘다.
from pathlib import Path  # 파일 경로를 다룬다.
from statistics import fmean  # 평균을 계산한다.


@dataclass(frozen=True)  # 한 봉을 불변 자료로 저장한다.
class Bar:  # CSV의 4시간봉 한 건이다.
    time: int  # 봉 시작 Unix 초다.
    open: float  # 시가다.
    high: float  # 고가다.
    low: float  # 저가다.
    close: float  # 종가다.
    volume: float  # 거래량이다.


@dataclass(frozen=True)  # 시점이 확정된 학습·검증 자료를 만든다.
class Sample:  # 한 번의 판단과 그 뒤의 수익 구간을 묶는다.
    features: tuple  # 직전 확정 봉까지 계산한 입력이다.
    entry: Bar  # 판단 직후 시작하는 실행 봉이다.
    end_time: int  # 수익 관측이 끝나는 다음 시가 시각이다.
    end_price: float  # 실행 봉 다음의 시가다.
    target: float  # 두 시가 사이의 단순 수익률이다.


FEATURES = {"rsi": 1, "rsi_st": 3, "rsi_st_changes": 7}  # 누적해서 사용할 입력 개수다.
THRESHOLDS = (0.0, 0.0005, 0.0015)  # 개발 구간에서만 비교할 무거래 경계다.
HOURS4 = 4 * 3600  # 인접한 4시간봉 사이의 초다.


def year_start(year):  # 지정한 해의 UTC 시작 시각을 구한다.
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())  # 기계와 상관없이 같은 시간을 쓴다.


def timestamp(value):  # 숫자 시각 또는 ISO 표기를 UTC Unix 초로 바꾼다.
    if value.isdigit():  # Unix 초·밀리초·마이크로초 형식을 구분한다.
        raw = int(value)  # 숫자로 읽는다.
        for unit in (1_000_000, 1000, 1):  # 실제 연도 범위에 맞는 단위를 검출한다.
            if 900_000_000 <= raw // unit <= 4_000_000_000:  # 유효한 초 범위인지 본다.
                return raw // unit  # 초로 통일한다.
        raise ValueError(f"지원하지 않는 Unix 시각 {value}")  # 잘못된 값을 거부한다.
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))  # ISO 문자열을 해석한다.
    return int((dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp())  # 시간대 생략은 UTC로 해석한다.


def read_bars(path):  # 원본 시세를 검증하며 지정 기간만 읽는다.
    bars = []  # 검증된 봉을 담는다.
    with path.open(encoding="utf-8-sig", newline="") as source:  # BOM이 있는 UTF-8도 처리한다.
        for row in csv.DictReader(source):  # 헤더 기준으로 각 봉을 읽는다.
            t = timestamp(row["timestamp"].strip())  # UTC 봉 시작을 읽는다.
            if not year_start(2020) <= t < year_start(2026):  # 훈련·검증에 허용된 기간을 적용한다.
                continue  # 이후 실거래 기간 등을 가져오지 않는다.
            values = [float(row[name]) for name in ("open", "high", "low", "close", "volume")]  # 시세 필드를 변환한다.
            bar = Bar(t, *values)  # 자료 구조를 생성한다.
            if not all(map(math.isfinite, values)) or not (0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high) or bar.volume < 0:  # 비정상 가격·거래량을 검사한다.
                raise ValueError(f"잘못된 시세 {t}")  # 원본 보정을 요구한다.
            if t % HOURS4 != 0:  # 표준 UTC 4시간 경계 여부를 본다.
                raise ValueError(f"4시간 UTC 경계 불일치 {t}")  # 다른 봉 기준을 암묵적으로 섞지 않는다.
            bars.append(bar)  # 확정된 봉을 보관한다.
    bars.sort(key=lambda item: item.time)  # 시간순 처리와 중복 검사를 준비한다.
    if not bars or bars[0].time >= year_start(2021) or bars[-1].time != year_start(2026) - HOURS4:  # 요청한 학습·검증 연도의 최소 범위를 확인한다.
        raise ValueError("2020년부터 2025년 마지막 봉까지의 자료가 필요합니다.")  # 기간이 다르면 실패로 보고한다.
    for previous, current in zip(bars, bars[1:]):  # 전체 인접 봉을 비교한다.
        if current.time - previous.time != HOURS4:  # 누락 또는 중복을 검출한다.
            raise ValueError(f"4시간 연속성 오류 {previous.time} → {current.time}")  # 임의 보간 없이 중지한다.
    return bars  # 검증된 원본을 전달한다.


def read_funding(path):  # 거래소가 기록한 명목 수량당 펀딩 현금흐름을 준비한다.
    funding = defaultdict(list)  # 평가 봉의 시작 시각별로 이벤트를 모은다.
    seen = set()  # 같은 결제 슬롯의 중복을 확인한다.
    if path is None:  # 펀딩 파일을 생략한 비용 시나리오도 명시적으로 지원한다.
        return funding  # 해당 시나리오에는 현금흐름이 없다.
    with path.open(encoding="utf-8-sig", newline="") as source:  # 출처를 표시한 거래소 CSV를 연다.
        for item in csv.DictReader(source):  # 실제 결제 내역을 한 줄씩 읽는다.
            event_time = timestamp(item["timestamp"].strip())  # UTC Unix 초로 바꾼다.
            offset = event_time % HOURS4  # 4시간 경계에서 몇 초 지난 결제인지 찾는다.
            if offset <= 60:  # 경계 직후 거래소 기록 지연을 같은 결제 슬롯으로 취급한다.
                event_time -= offset  # 해당 시가에서 새 주문보다 기존 보유분의 정산을 먼저 한다.
            if not year_start(2020) <= event_time < year_start(2026):  # 연구 기간 외 이벤트를 제거한다.
                continue  # 미래 결제를 읽어와 쓰지 않는다.
            if event_time in seen:  # 한 번만 결제되어야 한다.
                raise ValueError(f"중복 펀딩 시각 {event_time}")  # 이중 차감 오류를 차단한다.
            seen.add(event_time)  # 처리한 거래소 지급 시각을 기록한다.
            mark = float(item["mark_price"])  # 실측 mark 또는 공급기가 표기한 마크 시가 대체값이다.
            rate = float(item["funding_rate"])  # 양수는 롱이 지급하는 비율이다.
            if not math.isfinite(rate) or not math.isfinite(mark) or mark <= 0:  # 무효 결제값을 거부한다.
                raise ValueError(f"잘못된 펀딩 자료 {event_time}")  # 자의적인 추정으로 대체하지 않는다.
            bar_time = (event_time - 1) // HOURS4 * HOURS4  # 경계 결제는 이전 보유 봉에 귀속시킨다.
            funding[bar_time].append((event_time, mark * rate, item["mark_price_source"]))  # 코인 한 개당 정산액과 출처를 묶는다.
    if not funding:  # 명시한 파일에 연구 기간의 결제 기록이 있는지 확인한다.
        raise ValueError("펀딩 파일에 2020~2025년 결제 내역이 없습니다.")  # 누락 파일로 실행하지 않는다.
    return funding  # 봉 구간별 결제 기록을 전달한다.


def feature_rows(bars):  # 표준 Wilder RSI(14)와 SuperTrend(10,3) 계열 입력을 만든다.
    gains, losses, ranges = [], [], []  # 초기 Wilder 평균용 값을 모은다.
    avg_up = avg_down = atr = upper = lower = 0.0  # 지표 상태를 초기화한다.
    direction = -1  # 첫 SuperTrend 밴드를 하락 방향으로 시작한다.
    history, samples = [], []  # 시점별 지표와 완성된 표본을 담는다.
    for i, bar in enumerate(bars):  # 최신 시점으로 한 봉씩 전진한다.
        prior = bars[i - 1].close if i else bar.close  # 직전 종가를 가져온다.
        delta = bar.close - prior  # 종가 변화량을 계산한다.
        gain, loss = max(0.0, delta), max(0.0, -delta)  # 상승·하락분을 나눈다.
        tr = max(bar.high - bar.low, abs(bar.high - prior), abs(bar.low - prior))  # 실제 범위를 계산한다.
        if i < 10:  # ATR 초기 구간에서만 원자료를 저장한다.
            ranges.append(tr)  # 초기 10개 범위를 쌓는다.
        if i == 9:  # ATR의 첫 유효 시점이다.
            atr = fmean(ranges)  # 첫 평균을 구한다.
        elif i >= 10:  # 이후 Wilder 평활을 적용한다.
            atr = (atr * 9 + tr) / 10  # ATR을 갱신한다.
        if 1 <= i <= 14:  # 최초 RSI용 종가 변화 14개를 모은다.
            gains.append(gain)  # 초기 상승분을 기록한다.
            losses.append(loss)  # 초기 하락분을 기록한다.
        if i == 14:  # 첫 RSI 평균을 초기화한다.
            avg_up, avg_down = fmean(gains), fmean(losses)  # 상승·하락 평균을 구한다.
        elif i > 14:  # 초기화 후에는 14봉 Wilder 평활을 쓴다.
            avg_up, avg_down = (13 * avg_up + gain) / 14, (13 * avg_down + loss) / 14  # RSI 상태를 갱신한다.
        if i >= 9:  # ATR이 준비된 때부터 슈퍼트렌드를 계산한다.
            middle = (bar.high + bar.low) / 2  # 봉의 중간값이다.
            raw_upper, raw_lower = middle + 3 * atr, middle - 3 * atr  # 원시 밴드를 만든다.
            upper = raw_upper if i == 9 or raw_upper < upper or prior > upper else upper  # 최종 상단을 갱신한다.
            lower = raw_lower if i == 9 or raw_lower > lower or prior < lower else lower  # 최종 하단을 갱신한다.
            if direction < 0 and bar.close > upper:  # 상승 전환선을 통과했는지 검사한다.
                direction = 1  # 상승 상태로 바꾼다.
            elif direction > 0 and bar.close < lower:  # 하락 전환선을 통과했는지 검사한다.
                direction = -1  # 하락 상태로 바꾼다.
        rsi = (avg_up - avg_down) / (avg_up + avg_down) if avg_up + avg_down else 0.0  # RSI를 -1~1로 나타낸다.
        distance = (bar.close - (lower if direction > 0 else upper)) / bar.close  # 해당 밴드까지의 부호 있는 상대 거리다.
        history.append((rsi, distance))  # 시점별 지표를 보관한다.
        if i < 17 or i + 2 >= len(bars):  # 3봉 변화량과 다음 두 시가가 모두 있는지 확인한다.
            continue  # 초기 준비 구간과 끝부분을 제외한다.
        features = (rsi, float(direction), distance, rsi-history[i-1][0], distance-history[i-1][1], rsi-history[i-3][0], distance-history[i-3][1])  # 현재 지표와 1·3봉 변화량을 묶는다.
        entry, end = bars[i+1], bars[i+2]  # 봉 확정 후 처음 접하는 시가와 다음 시가를 고른다.
        samples.append(Sample(features, entry, end.time, end.open, end.open / entry.open - 1))  # 예측 시점 이후 수익을 정답에만 넣는다.
    return samples  # 시간순 표본을 반환한다.


def ridge_predictions(train, test, size):  # 표준 라이브러리만으로 표준화 릿지 선형 모델을 적합한다.
    means = [fmean(row.features[j] for row in train) for j in range(size)]  # 학습 자료에서만 중심을 정한다.
    scales = [math.sqrt(fmean((row.features[j]-means[j])**2 for row in train)) or 1.0 for j in range(size)]  # 상수 열도 처리한다.
    target_mean = fmean(row.target for row in train)  # 규제하지 않을 절편을 얻는다.
    matrix = [[0.0] * (size+1) for _ in range(size)]  # 정규방정식의 확대행렬을 만든다.
    for row in train:  # 학습 행만 순회한다.
        x = [(row.features[j]-means[j])/scales[j] for j in range(size)]  # 행을 표준화한다.
        for j in range(size):  # 행렬의 행을 채운다.
            for k in range(size):  # 행렬의 열을 채운다.
                matrix[j][k] += x[j]*x[k]  # 특성 간 내적을 누적한다.
            matrix[j][-1] += x[j]*(row.target-target_mean)  # 정답과의 공분산 항을 누적한다.
    for j in range(size):  # L2 규제를 각 대각 성분에 더한다.
        matrix[j][j] += 0.1 * len(train)  # 표본당 규제 강도 0.1을 고정한다.
    for j in range(size):  # 가우스·조르당 소거로 계수를 계산한다.
        pivot = matrix[j][j]  # 양의 정부호 행렬의 피벗을 잡는다.
        matrix[j] = [v/pivot for v in matrix[j]]  # 피벗 행을 정규화한다.
        for k in range(size):  # 해당 변수의 나머지 항을 없앤다.
            if k != j:  # 피벗 외의 행에만 적용한다.
                factor = matrix[k][j]  # 소거 배수를 계산한다.
                matrix[k] = [v - factor*w for v,w in zip(matrix[k], matrix[j])]  # 행을 갱신한다.
    weights = [row[-1] for row in matrix]  # 표준화 공간의 회귀계수를 얻는다.
    return [target_mean + sum(weights[j]*(row.features[j]-means[j])/scales[j] for j in range(size)) for row in test]  # 학습에 쓴 변환으로 예측한다.


def predict(model, train, test, size):  # 고정한 모델로 시점별 기대수익을 예측한다.
    if model == "ridge":  # 경량 기본 구현을 요청한 경우다.
        return ridge_predictions(train, test, size)  # 동일한 분할을 사용한다.
    from lightgbm import LGBMRegressor  # 설치된 환경에서만 LightGBM을 불러온다.
    learner = LGBMRegressor(n_estimators=80, learning_rate=0.03, num_leaves=7, min_child_samples=60, reg_lambda=1, n_jobs=1, random_state=17, verbosity=-1)  # 작은 트리의 설정을 고정한다.
    learner.fit([r.features[:size] for r in train], [r.target for r in train])  # 학습 구간으로만 적합한다.
    return learner.predict([r.features[:size] for r in test]).tolist()  # 테스트 입력의 예측값을 반환한다.


def simulate(rows, predictions, threshold, leverage, cost, funding=None):  # 매 시가에 목표 노출을 조정하는 연구용 체결 모형이다.
    equity = peak = open_peak = 1.0  # 자본과 두 낙폭 계산용 고점을 초기화한다.
    holding = fees = worst = open_worst = 0.0  # 보유 수량과 누적 비용·낙폭을 초기화한다.
    entries = active = changes = previous_side = 0  # 방향 진입 수·보유 봉 수·주문 수를 센다.
    funding = funding or {}  # 펀딩 제외 시나리오를 빈 이벤트 집합으로 처리한다.
    net_funding = 0.0  # 수령은 양수, 지급은 음수로 누적한다.
    funding_count = proxy_count = 0  # 보유 중 정산 횟수와 대체 마크가격 사용 횟수를 센다.
    for row, forecast in zip(rows, predictions):  # 실제 시간 순서로 포지션을 재생한다.
        price = row.entry.open  # 현재 체결을 가정한 시가다.
        side = int(forecast > threshold) - int(forecast < -threshold)  # 기대수익이 경계를 넘는 방향만 보유한다.
        exposure = leverage*side  # 자본에 대한 목표 명목 노출을 구한다.
        prior_value = holding*price  # 직전 포지션을 현재 시가로 평가한다.
        difference = exposure*equity - prior_value  # 리밸런싱을 위한 거래 방향을 계산한다.
        sign = (difference > 0) - (difference < 0)  # 거래비용 차감 후 목표 수량의 방향이다.
        after = (equity + cost*sign*prior_value)/(1 + cost*sign*exposure)  # 비용 차감 후 자본 기준으로 정확히 목표 노출을 맞춘다.
        holding = exposure*after/price  # 다음 시가까지 고정할 계약 수량이다.
        fees += equity - after  # 초기 자본 단위의 비용을 누적한다.
        changes += abs(difference) > 1e-12  # 동일 방향의 수량 재조정도 체결 의도 1건으로 센다.
        entries += bool(side and side != previous_side)  # 신규 또는 반대 방향 전환을 진입 1건으로 센다.
        active += bool(side)  # 실제로 노출을 보유한 봉을 센다.
        previous_side = side  # 다음 봉의 판단에 방향을 전달한다.
        high_mark = after + holding*(row.entry.high-price)  # 고가 시점의 자본이다.
        low_mark = after + holding*(row.entry.low-price)  # 저가 시점의 자본이다.
        favorable, adverse = max(high_mark, low_mark), min(high_mark, low_mark)  # 방향에 맞는 유리·불리 평가액을 구한다.
        interior_credit = interior_debit = boundary_flow = 0.0  # 봉내 현금흐름과 봉 끝 지급을 구분한다.
        for event_time, unit_payment, source in funding.get(row.entry.time, ()):  # 보유한 구간에 귀속된 정산만 읽는다.
            flow = -holding * unit_payment  # 롱의 양수 비율은 지급, 숏은 수령한다.
            net_funding += flow  # 순수령액을 초기 자본 단위로 누적한다.
            funding_count += bool(holding)  # 현금흐름이 가능한 보유 슬롯만 센다.
            proxy_count += bool(holding) and source.endswith("_proxy")  # 4시간·1분 대체 마크가격의 사용 횟수를 센다.
            if event_time == row.end_time:  # 다음 시가에 보유 중이던 수량의 결제다.
                boundary_flow += flow  # 리밸런싱 전에 현금으로 반영한다.
            else:  # 봉 안의 결제 발생 시점도 지원한다.
                interior_credit += max(0.0, flow)  # 낙폭 상한용 최대 수령액이다.
                interior_debit += min(0.0, flow)  # 낙폭 상한용 최대 지급액이다.
        favorable += interior_credit  # 봉 안 현금흐름이 고점에 유리했을 경우를 반영한다.
        adverse += interior_debit  # 봉 안 지급이 저점보다 빨랐을 경우를 반영한다.
        peak = max(peak, favorable)  # 순서 불확실성 때문에 유리한 값이 먼저였다고 둔다.
        worst = max(worst, 1-adverse/peak)  # 보수적인 봉내 최대낙폭 상한을 기록한다.
        open_peak = max(open_peak, equity)  # 실제 시가 표본의 고점을 갱신한다.
        open_worst = max(open_worst, 1-after/open_peak)  # 시가 리밸런싱 직후 비용을 반영한다.
        equity = after + holding*(row.end_price-price) + interior_credit + interior_debit  # 다음 시가 결제 직전 자본이다.
        worst = max(worst, 1-equity/peak)  # 펀딩 수령이 손실을 가리기 전에 가격 변화를 반영한다.
        open_worst = max(open_worst, 1-equity/open_peak)  # 결제 직전 시가 낙폭을 반영한다.
        peak = max(peak, equity)  # 결제 시점 이전의 전체 고점이다.
        open_peak = max(open_peak, equity)  # 결제 시점 이전의 시가 고점이다.
        equity += boundary_flow  # 기존 포지션의 귀속 지급·수령 후 다음 주문으로 넘어간다.
        worst = max(worst, 1-equity/peak)  # 다음 시가로 갭이 생긴 경우도 반영한다.
        open_worst = max(open_worst, 1-equity/open_peak)  # 시가 기준 낙폭을 갱신한다.
        peak = max(peak, equity)  # 다음 시가에서의 새로운 전체 고점을 반영한다.
        open_peak = max(open_peak, equity)  # 다음 시가에서의 시가 고점을 반영한다.
        if adverse <= 0 or equity <= 0:  # 모의 자본이 소진되는 시점을 감지한다.
            return {  # 파산 이후 재투자를 멈춘 상태로 성과를 반환한다.
                "return_pct": -100.0,  # 모의 자본의 손실 한도를 표시한다.
                "mdd_intrabar_upper_pct": 100.0,  # 자본이 모두 소진됐음을 표시한다.
                "mdd_open_pct": None,  # 봉 안에서 중단된 계좌의 시가 낙폭은 미확정이다.
                "directional_entries": entries,  # 중단 전 방향 진입을 기록한다.
                "orders": changes,  # 그때까지의 주문을 기록한다.
                "exposure_bars": active,  # 노출이 있었던 봉 수를 남긴다.
                "cost_initial_pct": fees * 100,  # 초기 자본 대비 편도 비용의 누적값이다.
                "funding_net_initial_pct": net_funding * 100,  # 중단 전의 펀딩 순수령액이다.
                "funding_events_held": funding_count,  # 중단 전 정산된 보유 슬롯이다.
                "funding_proxy_events_held": proxy_count,  # 대체 시가를 쓴 보유 슬롯이다.
                "insolvent": True,  # 모의 파산 상태를 명시한다.
            }  # 파산 성과의 끝이다.
    close_cost = abs(holding*rows[-1].end_price)*cost  # 구간 마지막 시가에 잔여 노출을 정리한다.
    equity -= close_cost  # 마지막 청산 비용을 반영한다.
    return {  # 거래 구간이 정상 종료된 성과를 반환한다.
        "return_pct": (equity - 1) * 100,  # 최종 청산 후의 복리 순수익률이다.
        "mdd_intrabar_upper_pct": 100 * max(worst, 1 - equity / peak),  # 봉내 극값 순서의 보수적 상한이다.
        "mdd_open_pct": 100 * max(open_worst, 1 - equity / open_peak),  # 실제 관찰한 시가 평가 경로의 낙폭이다.
        "directional_entries": entries,  # 신규 진입 또는 반대 방향 전환 횟수다.
        "orders": changes + int(bool(holding)),  # 마지막 강제 정리를 주문 수에 포함한다.
        "exposure_bars": active,  # 실제 노출을 보유한 봉 수다.
        "cost_initial_pct": (fees + close_cost) * 100,  # 초기 자본 대비 전체 비용이다.
        "funding_net_initial_pct": net_funding * 100,  # 펀딩 순수령액을 초기 자본 백분율로 표시한다.
        "funding_events_held": funding_count,  # 보유한 상태의 펀딩 정산 수다.
        "funding_proxy_events_held": proxy_count,  # 대체 마크가격을 쓴 보유 슬롯 수다.
        "insolvent": False,  # 구간을 정상 완료했다.
    }  # 정상 성과의 끝이다.


def interval(samples, begin, end):  # 학습 정답이 다음 구간으로 넘어가지 않게 나눈다.
    return [r for r in samples if r.entry.time >= year_start(begin) and r.end_time < year_start(end)]  # 종료 시각도 배정된 구간 안에 있게 한다.


def run(args):  # 사전 고정된 개발·검증 절차를 수행한다.
    if args.output.exists():  # 실행 결과를 덮어쓰지 않는다.
        raise FileExistsError(args.output)  # 별도의 출력 경로를 쓰게 한다.
    if any(not math.isfinite(x) or not 0 <= x < 250 for x in (args.fee_bps, args.slippage_bps)):  # 비용 입력 단위를 검사한다.
        raise ValueError("비용 값은 각각 0 이상 250 미만의 bp여야 합니다.")  # 극단적인 입력을 거부한다.
    try:  # 설치 여부에 따라 사용할 모델을 정한다.
        import lightgbm  # 이 환경의 LightGBM을 확인한다.
        available = lightgbm.__version__  # 결과에 정확한 버전을 기록한다.
    except (ImportError, OSError):  # 라이브러리나 시스템 런타임 미설치를 처리한다.
        available = None  # 경량 모델 선택의 근거를 남긴다.
    model = ("lightgbm" if available else "ridge") if args.model == "auto" else args.model  # 모델을 한 번만 정한다.
    if model == "lightgbm" and not available:  # 명시적 요청과 다른 모델을 조용히 실행하지 않는다.
        raise ImportError("LightGBM 설치 후 실행하거나 --model ridge를 선택하세요.")  # 실행 방법을 설명한다.
    cost = (args.fee_bps + args.slippage_bps)/10000  # 편도 명목금액당 비용으로 바꾼다.
    bars = read_bars(args.input)  # 데이터 유효성을 확인한다.
    funding = read_funding(args.funding_input)  # 제출된 비용 파일을 후보 선택 전부터 동일하게 쓴다.
    samples = feature_rows(bars)  # 차트 입력을 생성한다.
    rankings = []  # 검증 자료 접근 전에 모든 후보의 개발 결과를 기록한다.
    for name, size in FEATURES.items():  # RSI만 쓰는 경우부터 변화량을 더하는 경우까지 비교한다.
        replays = []  # 개발 구간의 두 확장형 검증 폴드를 모은다.
        for year in (2022, 2023):  # 후보 선택은 2023년 안에서 끝낸다.
            history = interval(samples, 2020, year)  # 해당 연도 이전에 완결된 학습 자료다.
            future = interval(samples, year, year+1)  # 선택을 위한 내부 검증 연도다.
            replays.append((future, predict(model, history, future, size)))  # 각 폴드 모델을 따로 적합한다.
        for threshold in THRESHOLDS:  # 개발 시에만 경계값을 비교한다.
            folds = [simulate(r,p,threshold,1,cost,funding) for r,p in replays]  # 거래비용과 펀딩을 포함해 각각 재생한다.
            score = fmean(m["return_pct"] for m in folds)  # 두 개발 연도 순수익률의 평균을 선택 지표로 고정한다.
            rankings.append({"feature_set": name, "threshold": threshold, "score_pct": score, "folds_2022_2023": folds})  # 탈락한 후보까지 저장한다.
    winner = max(rankings, key=lambda item: item["score_pct"])  # 순위 동점이면 먼저 나열한 단순 후보를 쓴다.
    train, test = interval(samples,2020,2024), interval(samples,2024,2026)  # 최종 재학습·독립 검증 자료를 만든다.
    predictions = predict(model, train, train + test, FEATURES[winner["feature_set"]])  # 고정한 한 모델로 두 구간을 예측한다.
    windows = {}  # 개발 적합도와 기간 밖 성과를 구분한다.
    for name, rows, scores in (("train_2020_2023",train,predictions[:len(train)]),("validation_2024_2025",test,predictions[len(train):])):  # 구간을 각각 빈 계좌에서 시작한다.
        windows[name] = {  # 각 구간의 실제 시각과 기회를 기록한다.
            "bars": len(rows),  # 표본이 유효한 판단 기회 수다.
            "first_entry_utc": datetime.fromtimestamp(rows[0].entry.time, timezone.utc).isoformat(),  # 첫 체결 가능 시각이다.
            "last_exit_utc": datetime.fromtimestamp(rows[-1].end_time, timezone.utc).isoformat(),  # 마지막 청산 시각이다.
        }  # 구간 정보의 끝이다.
        for leverage in (1,2):  # 두 노출 수준에서 비용과 낙폭을 별도 계산한다.
            windows[name][f"{leverage}x"] = simulate(rows,scores,winner["threshold"],leverage,cost,funding)  # 자본 경로를 독립적으로 재생한다.
            windows[name][f"hold_long_{leverage}x"] = simulate(rows,[1.0]*len(rows),0,leverage,cost,funding)  # 같은 비용·노출의 상시 롱과 비교한다.
            windows[name][f"stress_extra_2bps_{leverage}x"] = simulate(rows,scores,winner["threshold"],leverage,cost+0.0002,funding)  # 이미 동결한 모델에만 추가 편도 2bp 비용을 부과한다.
        windows[name]["flat"] = simulate(rows,[0.0]*len(rows),0,1,cost,funding)  # 무거래 계좌의 수익·낙폭을 확인한다.
    output = {  # 재현에 필요한 실험 설정과 결과를 묶는다.
        "model": model,  # 실제 사용한 회귀 알고리즘이다.
        "lightgbm_version": available,  # 선택 당시 설치된 패키지 버전이다.
        "python": platform.python_version(),  # 실행 환경의 Python 버전이다.
        "data_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),  # 원본 CSV의 지문이다.
        "funding_sha256": hashlib.sha256(args.funding_input.read_bytes()).hexdigest() if args.funding_input else None,  # 결제 파일 사용 여부와 지문이다.
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),  # 실행한 코드의 지문이다.
        "bars_used": len(bars),  # 지표 계산에 사용한 전체 봉 수다.
        "fee_bps": args.fee_bps,  # 편도 수수료 가정이다.
        "slippage_bps": args.slippage_bps,  # 편도 슬리피지 가정이다.
        "selection": "mean net 1x return in 2022 and 2023 expanding development folds",  # 사전 고정 선택법이다.
        "features": list(FEATURES),  # 실제 비교한 세 입력 조합이다.
        "candidate_results": rankings,  # 선택되지 않은 후보의 개발 결과도 포함한다.
        "winner": {"feature_set": winner["feature_set"], "threshold": winner["threshold"]},  # 선택 결과를 요약한다.
        "windows": windows,  # 학습과 검증 구간의 실제 결과다.
        "assumptions": [  # 결과 해석에 필요한 체결·표본 가정을 밝힌다.
            "UTC 4H close features → next open execution → following open outcome; fills at open and proportional one-way fees + slippage.",  # 판단과 체결 시각이다.
            "Target -L/0/+L exposure, fractional quantity and rebalancing each bar; final flatten at window end. No maintenance margin, price ticks, or minimum order size.",  # 노출과 비용 범위다.
            "Funding applied only when funding_sha256 is set: signed inherited quantity times event rate and mark, before rebalancing at the same open. Events up to 60s after a 4H boundary are aligned to that slot.",  # 펀딩 시각과 부호 규약이다.
            "The funding supplier supplements missing event mark prices with official 4H or 1-minute mark-price open; proxy counts are reported for held positions.",  # 대체 결제가격의 출처를 명시한다.
            "Intrabar MDD is a conservative upper bound assuming favorable extreme first within every held bar; open MDD uses open marks and transaction costs.",  # 봉내 순서 가정이다.
            "This is indicator-to-market-return research. It does not train on the private reference actions or validate live execution.",  # 연구 목표를 명시한다.
            "Training window metrics are in-sample after refitting. Only the locked development winner is evaluated in 2024–2025. Acquisition timestamp is not evidence of historic model operation.",  # 평가 구간의 의미다.
        ],  # 가정 목록의 끝이다.
    }  # 결과 자료의 끝이다.
    with args.output.open("x",encoding="utf-8") as dest:  # 이전 실행 기록을 덮어쓰지 않는 새 파일이다.
        json.dump(output,dest,ensure_ascii=False,indent=2,allow_nan=False)  # 모든 후보와 실제 성과를 기록한다.
    print(f"모델 {model} / 선택 입력 {winner['feature_set']} / 경계 {winner['threshold']}")  # 선택된 모델을 표시한다.
    for window, metrics in windows.items():  # 사람이 확인할 요약을 출력한다.
        for lev in ("1x","2x"):  # 각 레버리지의 성과를 순서대로 출력한다.
            m = metrics[lev]  # 해당 지표를 꺼낸다.
            print(f"{window} {lev} 순수익률 {m['return_pct']:.2f}% / 봉내 MDD 상한 {m['mdd_intrabar_upper_pct']:.2f}% / 방향 진입 {m['directional_entries']}건")  # 핵심 검증 수치를 표시한다.


if __name__ == "__main__":  # 명령행에서 실행할 때만 연구를 수행한다.
    parser = argparse.ArgumentParser(description="ETH 4시간봉 1회차 후행 지표 개발·검증")  # 사용법을 정의한다.
    parser.add_argument("--input",type=Path,required=True,help="timestamp,open,high,low,close,volume UTF-8 CSV")  # 입력을 지정한다.
    parser.add_argument("--output",type=Path,required=True,help="새 결과 JSON 파일")  # 출력 위치를 지정한다.
    parser.add_argument("--funding-input",type=Path,help="timestamp,funding_rate,mark_price,mark_price_source CSV")  # 펀딩 포함 시나리오를 고른다.
    parser.add_argument("--model",choices=("auto","lightgbm","ridge"),default="auto")  # 모델을 고른다.
    parser.add_argument("--fee-bps",type=float,default=5.0)  # 명목금액 기준 편도 수수료 가정이다.
    parser.add_argument("--slippage-bps",type=float,default=2.0)  # 명목금액 기준 편도 슬리피지 가정이다.
    run(parser.parse_args())  # 사용자의 옵션으로 한 번 실행한다.
