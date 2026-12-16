#@title ETH 4시간봉에서 주문 체결·순손익·보유 가치를 학습하는 공통 함수
#@markdown 공개 과거 시세로 가상 주문과 보유 경로를 만듭니다. 이 모듈은 파일을 읽고 계산만 하며 거래소와 통신하지 않습니다.
import csv  # 가격과 펀딩 결제 자료를 열 이름으로 읽습니다.
import math  # 시세의 유효성과 보유 기간의 로그값을 계산합니다.
from collections import defaultdict  # 각 봉에 대응하는 펀딩 결제를 모읍니다.
from dataclasses import dataclass  # 확정된 4시간봉 한 건을 수정할 수 없는 형태로 만듭니다.
from datetime import datetime, timezone  # 학습·검증 구간의 시작을 UTC로 맞춥니다.

import lightgbm as lgb  # 체결, 체결 후 순손익과 보유 가치에 각각 다른 트리를 학습합니다.
import numpy as np  # 모의 주문의 입력과 결과를 배열로 묶습니다.


HOURS4 = 4 * 3600  # 인접한 4시간봉 사이의 초다.
(TTL, HOLD, LOOKBACK) = (3, 6, 42)  # 공개 돌파 창과 주문 만료·청산 기간을 고정한다.
(STAKE, FEE, STRESS) = (0.5, 0.0005, 0.0007)  # 두 정책의 자본 비중과 편도 표준·스트레스 비용이다.
(HORIZON, PENALTY) = (12, 0.25)  # 사전 고정 최대 보유 48시간, 편도 5bp, 음수 1봉 실현수익에 추가 25% 벌점이다.
ROUNDS = 32  # 고정 트리 예산으로 검증 결과를 이용한 모델 선택을 하지 않는다.
PARAMS = dict(  # 3-D의 보유 가치 모델은 각 보유 시점마다 같은 설정을 사용한다.
    objective='regression', num_leaves=4, max_depth=2,  # 추가 보유로 얻을 연속값을 작은 트리로 예측한다.
    min_data_in_leaf=80, learning_rate=0.05, lambda_l2=5.0,  # 작은 표본의 과대 반영을 줄인다.
    num_threads=1, deterministic=True, force_col_wise=True,  # 원래 실험과 같은 순서로 계산한다.
    seed=23, verbosity=-1,  # 고정한 난수 시드로 학습하고 불필요한 로그는 생략한다.
)  # 보유 가치 모델 설정을 마친다.
FEATURES = [  # 보유 가치 모델에서 vector 반환 순서에 맞춘 열 이름이다.
    'side', 'log_age_bars', 'signed_gain_from_entry', 'close_peak_pullback',  # 방향, 보유 기간, 진입가 대비 변화, 고점 대비 하락이다.
    'directional_body', 'range_to_close',  # 이번 봉의 몸통 방향과 상대 가격 범위다.
    'directional_return_1', 'directional_return_6', 'directional_return_24', 'relative_volume_24',  # 최근 가격 변화와 상대 거래량이다.
]  # 현재 마감까지 관측할 수 있는 열만 사용한다.


@dataclass(frozen=True)  # 한 봉을 불변 자료로 저장한다.
class Bar:  # CSV의 4시간봉 한 건이다.
    time: int  # 봉 시작 Unix 초다.
    open: float  # 시가다.
    high: float  # 고가다.
    low: float  # 저가다.
    close: float  # 종가다.
    volume: float  # 거래량이다.


def year_start(year):  # 지정한 해의 UTC 시작 시각을 구한다.
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())  # 기계와 상관없이 같은 시간을 쓴다.


def timestamp(value):  # 숫자 시각 또는 ISO 표기를 UTC Unix 초로 바꾼다.
    if value.isdigit():  # Unix 초·밀리초·마이크로초 형식을 구분한다.
        raw = int(value)  # 숫자로 읽는다.
        for unit in (1000000, 1000, 1):  # 실제 연도 범위에 맞는 단위를 검출한다.
            if 900000000 <= raw // unit <= 4000000000:  # 유효한 초 범위인지 본다.
                return raw // unit  # 초로 통일한다.
        raise ValueError(f'지원하지 않는 Unix 시각 {value}')  # 잘못된 값을 거부한다.
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))  # ISO 문자열을 해석한다.
    return int((dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp())  # 시간대 생략은 UTC로 해석한다.


def read_bars(path):  # 원본 시세를 검증하며 지정 기간만 읽는다.
    bars = []  # 검증된 봉을 담는다.
    with path.open(encoding='utf-8-sig', newline='') as source:  # BOM이 있는 UTF-8도 처리한다.
        for row in csv.DictReader(source):  # 헤더 기준으로 각 봉을 읽는다.
            t = timestamp(row['timestamp'].strip())  # UTC 봉 시작을 읽는다.
            if not year_start(2020) <= t < year_start(2026):  # 훈련·검증에 허용된 기간을 적용한다.
                continue  # 이후 실거래 기간 등을 가져오지 않는다.
            values = [float(row[name]) for name in ('open', 'high', 'low', 'close', 'volume')]  # 시세 필드를 변환한다.
            bar = Bar(t, *values)  # 자료 구조를 생성한다.
            if not all(map(math.isfinite, values)) or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high or bar.volume < 0:  # 비정상 가격·거래량을 검사한다.
                raise ValueError(f'잘못된 시세 {t}')  # 원본 보정을 요구한다.
            if t % HOURS4 != 0:  # 표준 UTC 4시간 경계 여부를 본다.
                raise ValueError(f'4시간 UTC 경계 불일치 {t}')  # 다른 봉 기준을 암묵적으로 섞지 않는다.
            bars.append(bar)  # 확정된 봉을 보관한다.
    bars.sort(key=lambda item: item.time)  # 시간순 처리와 중복 검사를 준비한다.
    if not bars or bars[0].time >= year_start(2021) or bars[-1].time != year_start(2026) - HOURS4:  # 요청한 학습·검증 연도의 최소 범위를 확인한다.
        raise ValueError('2020년부터 2025년 마지막 봉까지의 자료가 필요합니다.')  # 기간이 다르면 실패로 보고한다.
    for (previous, current) in zip(bars, bars[1:]):  # 전체 인접 봉을 비교한다.
        if current.time - previous.time != HOURS4:  # 누락 또는 중복을 검출한다.
            raise ValueError(f'4시간 연속성 오류 {previous.time} → {current.time}')  # 임의 보간 없이 중지한다.
    return bars  # 검증된 원본을 전달한다.


def read_funding(path):  # 거래소가 기록한 명목 수량당 펀딩 현금흐름을 준비한다.
    funding = defaultdict(list)  # 평가 봉의 시작 시각별로 이벤트를 모은다.
    seen = set()  # 같은 결제 슬롯의 중복을 확인한다.
    if path is None:  # 펀딩 파일을 생략한 비용 시나리오도 명시적으로 지원한다.
        return funding  # 해당 시나리오에는 현금흐름이 없다.
    with path.open(encoding='utf-8-sig', newline='') as source:  # 출처를 표시한 거래소 CSV를 연다.
        for item in csv.DictReader(source):  # 실제 결제 내역을 한 줄씩 읽는다.
            event_time = timestamp(item['timestamp'].strip())  # UTC Unix 초로 바꾼다.
            offset = event_time % HOURS4  # 4시간 경계에서 몇 초 지난 결제인지 찾는다.
            if offset <= 60:  # 경계 직후 거래소 기록 지연을 같은 결제 슬롯으로 취급한다.
                event_time -= offset  # 해당 시가에서 새 주문보다 기존 보유분의 정산을 먼저 한다.
            if not year_start(2020) <= event_time < year_start(2026):  # 연구 기간 외 이벤트를 제거한다.
                continue  # 미래 결제를 읽어와 쓰지 않는다.
            if event_time in seen:  # 한 번만 결제되어야 한다.
                raise ValueError(f'중복 펀딩 시각 {event_time}')  # 이중 차감 오류를 차단한다.
            seen.add(event_time)  # 처리한 거래소 지급 시각을 기록한다.
            mark = float(item['mark_price'])  # 실측 mark 또는 공급기가 표기한 마크 시가 대체값이다.
            rate = float(item['funding_rate'])  # 양수는 롱이 지급하는 비율이다.
            if not math.isfinite(rate) or not math.isfinite(mark) or mark <= 0:  # 무효 결제값을 거부한다.
                raise ValueError(f'잘못된 펀딩 자료 {event_time}')  # 자의적인 추정으로 대체하지 않는다.
            bar_time = (event_time - 1) // HOURS4 * HOURS4  # 경계 결제는 이전 보유 봉에 귀속시킨다.
            funding[bar_time].append((event_time, mark * rate, item['mark_price_source']))  # 코인 한 개당 정산액과 출처를 묶는다.
    if not funding:  # 명시한 파일에 연구 기간의 결제 기록이 있는지 확인한다.
        raise ValueError('펀딩 파일에 2020~2025년 결제 내역이 없습니다.')  # 누락 파일로 실행하지 않는다.
    return funding  # 봉 구간별 결제 기록을 전달한다.


class Drawdown:  # 결정된 평가점 경로와 보수적인 봉내 낙폭 상한을 독립 추적한다.
    def __init__(self):  # 초기 자본 1에서 시작한다.
        self.peak = 1.0  # 관측된 최고 자본이다.
        self.value = 0.0  # 지금까지 가장 큰 고점 대비 손실이다.

    def mark(self, equity):  # 한 평가점에서 최고점과 최대손실을 갱신한다.
        self.peak = max(self.peak, equity)  # 새 고점을 먼저 반영한다.
        self.value = max(self.value, 1 - equity / self.peak)  # 고점에서 현재까지 손실을 누적 비교한다.


def event(bars, funding, i, side, stop, fee):  # 발행 이후에만 알려지는 체결과 보유 성과를 만든다.
    for j in range(i, i + TTL):  # 후보는 이후 3봉 동안만 주문으로 살아 있다.
        bar = bars[j]  # 지금 열려 있는 가상의 체결 대상 봉이다.
        if side * (bar.open - stop) >= 0 or (bar.high >= stop if side > 0 else bar.low <= stop):  # 시가 또는 다음 장중에만 스톱이 체결될 수 있다.
            break  # 처음 가격을 통과한 한 번만 반영한다.
    else:  # 기간 동안 가격에 도달하지 않았다.
        return (False, i + TTL, (0.0,))  # 미체결은 손실이 없고 대기 기회는 소비한다.
    entry = max(bar.open, stop) if side > 0 else min(bar.open, stop)  # 갭이면 실제 시가로 체결하고 장중이면 발동가다.
    change = -fee  # 기초 진입 명목 단위 순손익은 진입 비용부터 시작한다.
    marks = [change]  # 포지션을 연 직후 자본 변화다.
    for k in range(j, j + HOLD + 1):  # 종료 날 시가 직전 결제까지 가져온다.
        b = bars[k]  # 4시간 단위 가격 시계열이다.
        if k > j:  # 진입 당시 이미 끝난 펀딩에는 노출되지 않는다.
            for (t, unit, _) in funding.get(b.time - HOURS4, ()):  # 직전부터 보유한 계약의 결제만 받는다.
                if t != b.time:  # 기존 모의 계좌와 같은 결제 시각만 다룬다.
                    raise ValueError('봉 시작 이외 펀딩')  # 장중 결제 순서를 임의로 만들지 않는다.
                marks.append(change + side * (b.open / entry - 1))  # 결제가 일어나기 직전 평가액이다.
                change -= side * unit / entry  # 보유 계약의 정산액을 원장에서 차감한다.
        if k == j + HOLD:  # 여섯 번째 다음 봉 시가에 청산한다.
            gross = change + side * (b.open / entry - 1)  # 청산 수수료 직전의 실현 가능한 금액이다.
            marks.extend((gross, gross - fee * b.open / entry))  # 편도 청산 수수료까지 적용한다.
        else:  # 보유 기간 중 봉 안 고가·저가를 낙폭에 반영한다.
            (favorable, adverse) = (b.high, b.low) if side > 0 else (b.low, b.high)  # 포지션 방향에 따른 이익과 손실 극단이다.
            marks.extend((change + side * (px / entry - 1) for px in (favorable, adverse, b.close)))  # 순서를 모르는 봉에서 유리한 극단이 먼저인 상한 모델이다.
    return (True, j + HOLD + 1, tuple(marks))  # 청산한 시가 봉이 지나면 다시 신규 주문을 허용한다.


def rows(bars, funding):  # 비공개 주문 없이 날짜별 양방향 가상 후보를 생성한다.
    result = []  # 같은 발행 시각의 두 후보는 동일 구간에 배정한다.
    for i in range(180, len(bars) - TTL - HOLD + 1):  # 전체 결과가 관측 가능하도록 마지막 후보를 제한한다.
        (b, group) = (bars[i - 1], [])  # 주문 의사결정은 직전 확정봉에서 한다.
        for side in (1, -1):  # 매수와 매도 스톱을 같은 규칙으로 생성한다.
            past = bars[i - LOOKBACK:i]  # 최근 7일의 확정 고가·저가다.
            boundary = max((x.high for x in past)) if side > 0 else min((x.low for x in past))  # 공개 돌파 가격이다.
            stop = round(boundary + side * 0.01, 2)  # 현재 확정 가격 범위 바깥에서 한 틱을 추가한다.
            x = [side, side * (stop / b.close - 1), (b.high - b.low) / b.close, side * (b.close / b.open - 1)]  # 방향·스톱 거리·봉 범위·몸통이다.
            for w in (6, 42, 180):  # 하루·일주일·한 달의 누적 가격과 거래량 문맥이다.
                window = bars[i - w:i]  # 지표는 현재 주문을 내기 이전에서 끝난다.
                x.extend((  # 기간마다 세 특징을 입력에 순서대로 추가한다.
                    side * (b.close / window[0].open - 1),  # 시작 시가 대비 마지막 종가의 방향별 변화다.
                    b.volume / (sum(z.volume for z in window) / w),  # 해당 기간 평균 대비 최근 거래량이다.
                    (max(z.high for z in window) - min(z.low for z in window)) / b.close,  # 종가 대비 기간 내 가격 범위다.
                ))  # 세 기간에 같은 계산을 적용한다.
            first = event(bars, funding, i, side, stop, FEE)  # 비용 학습 라벨을 만드는 독립 주문이다.
            second = event(bars, funding, i, side, stop, STRESS)  # 체결 경로를 공유하고 거래비용만 높인 평행 시나리오다.
            group.append((x, first, second))  # 후보와 미래 관측값은 별도 필드다.
        result.append((i, group))  # 시점 하나마다 많아도 한 주문만 선택한다.
    return result  # 학습에서 참조할 후보의 사후 결과다.


def fit_entry(train_rows):  # 경계 이전에서 결과를 모두 확인한 주문만 적합한다.
    pairs = [p for (_, group) in train_rows for p in group]  # 중복 미래 기간이 있는 가상의 후보군이다.
    train_x = np.asarray([x for (x, _, _) in pairs])  # 가격·거래량만 학습에 제공한다.
    fill = np.array([a[0] for (_, a, _) in pairs])  # 체결이 이루어졌는지 분류한다.
    net = np.array([a[2][-1] for (_, a, _) in pairs])  # 미체결은 분류기에만 들어가며 손실 표본으로 바꾸지 않는다.
    p = dict(num_leaves=7, min_data_in_leaf=80, learning_rate=0.04, seed=17, verbosity=-1, num_threads=1, deterministic=True, force_col_wise=True)  # 7개 잎과 80개 최소 표본으로 유연성을 제한한다.
    binary = lgb.train(dict(p, objective='binary'), lgb.Dataset(train_x, label=fill), num_boost_round=100)  # 주문 만료 전 체결확률이다.
    regression = dict(p, objective='regression')  # 동일한 학습 설정을 위험 분위수 모델에도 전달합니다.
    values = lgb.train(regression, lgb.Dataset(train_x[fill], label=net[fill]), num_boost_round=100)  # 체결하면 얻는 비용 후 조건부 평균 손익을 예측한다.
    return (binary, values, regression)  # 체결 확률과 체결 후 순손익을 따로 검증할 수 있게 두 모델과 설정을 반환합니다.


def market_rows(bars):  # 진입·청산 자료와 무관한 일반 시장 특성을 확정 봉까지만 계산한다.
    result = []  # 각 봉의 공통 특성을 시간 순서대로 담는다.
    for (i, b) in enumerate(bars):  # 평가될 수 있는 마지막 봉까지 순서대로 계산한다.
        if i < 24:  # 가장 긴 특성이 직전 24봉을 요구한다.
            result.append(None)  # 초기 데이터가 부족한 봉을 표시한다.
            continue  # 존재하지 않는 과거 가격을 채우지 않는다.
        prev_vol = sum((x.volume for x in bars[i - 24:i])) / 24  # 현재 봉을 뺀 직전 4일의 평균 거래량이다.
        returns = tuple((b.close / bars[i - n].close - 1 for n in (1, 6, 24)))  # 4시간·1일·4일 종가 변화다.
        result.append((b.close, b.close / b.open - 1, (b.high - b.low) / b.close, *returns, b.volume / prev_vol if prev_vol else 0.0))  # 시장 데이터만 입력한다.
    return result  # 계좌와 교사 기록에서 함께 쓰는 동일 특성이다.


def vector(market, side, price, age, peak_gain):  # 실제 모의 포지션이 알 수 있는 특징 한 행을 만든다.
    (close, body, span, mom1, mom6, mom24, vol) = market  # 확정된 시장 자료를 읽는다.
    gain = side * (close / price - 1)  # 최초 진입 단가 대비 방향 보정 종가 수익률이다.
    return [side, math.log1p(age), gain, peak_gain - gain, side * body, span, side * mom1, side * mom6, side * mom24, vol]  # 보유 최고 수익은 진입 후 확정 종가로만 추적한다.


def fit_exit(dev, fund):  # 가상 진입 뒤 각 가능한 상태·행동의 한 단계 반사실 보상을 생성한다.
    market = market_rows(dev)  # 2024년 이후 정보가 들어 없는 확정 시세 특성이다.
    seeds = [j for (j, b) in enumerate(dev) if market[j] is not None and b.time % 86400 == 0 and (j + HORIZON < len(dev))]  # 매 UTC 자정 시가 양방향 진입, 다음 시가들이 개발기간 안에 있어야 한다.
    x = {a: [] for a in range(1, HORIZON + 1)}  # 보유 나이별 확정 시장·자기 계좌 상태를 담는다.
    reward = {a: [] for a in range(1, HORIZON)}  # 조기 청산 대비 다음 1봉을 보유해서 더 얻게 된 금액이다.
    for j in seeds:  # 서로 일부 겹치는 48시간의 공개 가격 경로를 비교한다.
        entry = dev[j].open  # 미래 가격과 무관한 정해진 시가 진입이다.
        for side in (1, -1):  # 같은 가격 경로의 롱·숏 양쪽 가상 보유다.
            peak = 0.0  # 첫 확정 종가부터 보유 중 최고 종가 수익을 갱신한다.
            for age in range(1, HORIZON + 1):  # 첫 진입 봉의 마감에서 나이가 1이다.
                i = j + age - 1  # 현재 마감 봉의 위치다.
                peak = max(peak, side * (dev[i].close / entry - 1))  # 현재까지 확정된 종가만 쓴다.
                x[age].append(vector(market[i], side, entry, age, peak))  # 특징에는 실행될 다음 봉 시가를 넣지 않는다.
                if age == HORIZON:  # 마지막 결정은 무조건 다음 시가 청산이다.
                    continue  # 이때 추가로 보유할 행동은 없다.
                (left, right) = (dev[i + 1], dev[i + 2])  # 지금 청산하면 첫 시가, 1봉 더 보유 후 청산하면 둘째 시가다.
                extra_funding = sum((v for (t, v, _) in fund.get(left.time, ()) if t == right.time))  # 두 선택 중 보유만 추가로 부담하는 다음 경계 결제다.
                delta = ((side - FEE) * (right.open - left.open) - side * extra_funding) / entry  # 부호 있는 가격차·청산 명목금액 변화 수수료·추가 펀딩의 차이다.
                reward[age].append(delta - PENALTY * max(-delta, 0.0))  # 양수 증분은 그대로 두고 손실 한 봉에만 고정 벌점을 더한다.
    x = {a: np.asarray(v) for (a, v) in x.items()}  # 모든 잔존기간에 같은 가상 시작 시각·방향 순서다.
    (heads, checks) = ({}, {})  # 시기별 행동가치 추정량과 계산 집계다.
    continuation = np.zeros(len(x[HORIZON]))  # 만기 청산의 추가 가치와 청산 행동 기준은 모두 0이다.
    for age in range(HORIZON - 1, 0, -1):  # 만기부터 내려오며 한 단계 반사실 행동과 그 뒤 최선 가치를 결합한다.
        realized = np.asarray(reward[age])  # 한 봉 추가 보유의 실제 실행 가능 보상이다.
        target = realized + continuation  # 할인율 1의 벨만 표적, 미래 값은 특징이 아닌 지도값이다.
        data = lgb.Dataset(x[age], label=target, feature_name=FEATURES)  # 해당 나이의 상태-행동 가치 회귀 자료다.
        model = lgb.train(PARAMS, data, num_boost_round=ROUNDS)  # 같은 단일 사양으로 조건부 기대 보상만 추정한다.
        q = model.predict(x[age], num_threads=1)  # 이전 단계 백업을 위한 현재 행동가치다.
        continuation = np.maximum(0.0, q)  # 다음 단계에서 청산과 보유 중 가치가 큰 쪽이다.
        heads[age] = model  # 시기가 다른 행동가치 모델을 분리한다.
        checks[str(age)] = {  # 시점별 학습 경로와 선택 비율을 남긴다.
            'counterfactual_hold_transitions': len(target),  # 한 봉 더 보유한 가상 행동 사례 수다.
            'positive_increment_fraction': float(np.mean(realized > 0)),  # 실제 추가 보상 중 양수 비율이다.
            'fitted_hold_fraction': float(np.mean(q > 0)),  # 모델이 추가 보유를 선택할 비율이다.
        }  # 학습 자료의 분포를 확인한다.
    return heads, {  # 모델과 경로별 집계를 함께 돌려준다.
        'unique_utc_entry_dates': len(seeds),  # UTC 자정에 시작한 날짜 수다.
        'paired_long_short_trajectories': 2 * len(seeds),  # 날짜마다 양방향 경로를 한 쌍씩 평가한다.
        'counterfactual_hold_transitions': 2 * len(seeds) * (HORIZON - 1),  # 각 경로에서 가능한 보유 판단 횟수의 총합이다.
        'unique_development_bars': len(dev),  # 보유 구간이 겹치더라도 원래 봉 수를 유지한다.
        'age_diagnostics': checks,  # 각 시점의 보유 판단 분포를 제공한다.
    }  # 가상 경로와 독립된 날짜 수를 구분한다.
