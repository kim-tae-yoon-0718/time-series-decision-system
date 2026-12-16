#@title ETH 4시간봉 순차 의사결정 실험 결과
#@markdown 모의 계좌의 청산 후 잔고와 모델별 검증 결과를 인터넷 연결 없이 열리는 HTML 한 장으로 만듭니다.
from datetime import datetime, timezone  # 서로 다른 시간 형식을 같은 시간축에 놓습니다.
from html import escape  # 입력에 포함된 문자가 HTML 태그로 해석되지 않도록 합니다.
from math import ceil, floor, log10  # 두 그래프에 공통으로 쓸 눈금 간격을 계산합니다.


_STYLE = """
*{box-sizing:border-box} /* 여백을 포함해 각 열의 너비를 계산합니다. */
body{margin:0;background:#f3f6f8;color:#162c40;font:15px/1.55 "Pretendard","Malgun Gothic","Apple SD Gothic Neo",sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all} /* 한글의 어절과 표의 숫자 자릿수를 맞춥니다. */
main{max-width:1272px;margin:auto;padding:34px 36px 46px} /* 큰 화면에서 표가 과도하게 늘어나지 않도록 합니다. */
h1,h2,p,dl,dd,figure{margin:0} /* 본문 간격을 한 기준으로 맞춥니다. */
h1{font-size:clamp(25px,3vw,38px);letter-spacing:-.055em;line-height:1.3;margin:17px 0 9px} /* 제목 크기를 화면에 맞춥니다. */
h2{font-size:20px;letter-spacing:-.035em;line-height:1.4} /* 결과별 제목을 구분합니다. */
p,footer{color:#506577} /* 본문은 수치보다 차분한 색으로 표시합니다. */
.head,.period header,figcaption{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap} /* 제목과 주석을 양 끝에 배치합니다. */
.head{font-weight:750;font-size:14px;color:#28556b} /* 실험의 범위를 표시합니다. */
.head span{font-size:12px;border:1px solid #ccd9df;padding:4px 11px;border-radius:24px;color:#405c70} /* 모의 거래임을 상단에서 알립니다. */
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-top:24px} /* 두 기간을 좌우로 비교합니다. */
.period,.review{background:white;border-radius:16px;border:1px solid #dce5eb;padding:22px 24px;min-width:0} /* 기간별 결과를 묶습니다. */
.period header small{font-size:13px;color:var(--ink);background:var(--soft);padding:4px 11px;border-radius:7px;font-weight:700} /* 검증 단계를 표시합니다. */
.period h2{font-size:23px} /* 연도를 먼저 읽을 수 있게 강조합니다. */
dl{display:grid;grid-template-columns:1fr 1.2fr .75fr;gap:12px;margin:20px 0} /* 최종 구성의 세 가지 지표를 정렬합니다. */
dt,figcaption{font-size:13px;color:#556c7d} /* 지표의 이름과 기준을 표시합니다. */
dd{font-size:clamp(22px,2.1vw,30px);font-weight:750;letter-spacing:-.04em;line-height:1.3;margin-top:3px} /* 수치를 크게 표시합니다. */
dl div:first-child dd,.period .final,.period .delta b{color:var(--ink)} /* 같은 기간의 핵심 수치에 같은 색을 사용합니다. */
figure{border-top:1px solid #e3ebef;padding-top:14px;margin-bottom:14px} /* 잔고 그래프와 지표를 나눕니다. */
svg{display:block;width:100%;margin-top:4px;overflow:visible} /* 작은 화면에서도 전체 곡선을 표시합니다. */
svg text{font-size:12px;fill:#536b7b} /* 눈금과 날짜가 배경에서 구분되게 합니다. */
.scroll{overflow-x:auto} /* 모바일에서 긴 표만 따로 스크롤합니다. */
table{border-collapse:collapse;width:100%;font-size:13px;text-align:right;white-space:nowrap} /* 비교 수치를 오른쪽에 맞춥니다. */
th,td{padding:9px 7px;border-bottom:1px solid #e7edf0} /* 행 사이의 경계를 표시합니다. */
th:first-child,td:first-child{text-align:left} /* 행 이름은 왼쪽에 둡니다. */
thead th{font-weight:500;font-size:12px;color:#556c7d;background:#f6f8fa} /* 열의 의미를 짧게 안내합니다. */
.final{background:var(--soft);font-weight:750} /* 네 모델을 모두 사용한 행을 구분합니다. */
.delta{margin-top:15px;font-size:13px} /* 평균 순손익률을 적용한 경우와의 차이를 요약합니다. */
.review{margin-top:18px} /* 두 기간의 해석을 연결합니다. */
.review p{margin:7px 0 15px;font-size:14px} /* 비교 기준을 표 앞에서 설명합니다. */
.review table{font-size:14px} /* 후보별 지표를 모의 계좌와 분리합니다. */
.review td,.review th{padding:11px} /* 긴 수치 사이에 간격을 둡니다. */
.review th span{display:block;color:#5c6f7c;font-weight:400;font-size:12px} /* 지표별 분모를 함께 표시합니다. */
.review strong{color:#075f59} /* 체결 확률 점수의 변화를 표시합니다. */
footer{font-size:13px;margin-top:20px;line-height:1.75} /* 계산 가정과 해석상 한계를 표시합니다. */
footer b{color:#294357} /* 설명 항목의 이름을 구분합니다. */
@media(max-width:1050px){main{padding:24px 18px}.period{padding:18px 14px}th,td{padding:8px 5px}} /* 중간 화면에서 여백을 줄입니다. */
@media(max-width:940px){main{max-width:720px}.grid{grid-template-columns:1fr}dd{font-size:25px}} /* 좁은 화면에서는 두 기간을 위아래에 놓습니다. */
@media(max-width:560px){main{padding:20px 10px}.review{padding:18px 14px}dl{gap:6px}dd{font-size:21px}dt,figcaption{font-size:12px}.head{font-size:13px}table{font-size:12px}h1{font-size:24px}svg text{font-size:15px}} /* 휴대폰에서도 숫자를 잘 읽을 수 있게 합니다. */
@media print{body{background:white}main{padding:0;max-width:none}.grid{grid-template-columns:1fr 1fr;gap:8px}.period,.review{break-inside:avoid;padding:10px}.scroll{overflow:visible}table,.review table,thead th{font-size:10px}th,td,.review td,.review th{padding:5px 2px}dd{font-size:18px}h1{font-size:22px}} /* 인쇄 시 표를 한쪽 폭에 맞춥니다. */
"""  # 브라우저가 별도 파일을 받지 않아도 되는 스타일입니다.


def _axis(periods):  # 두 기간을 같은 잔고 눈금에서 비교합니다.
    values = [100.0] + [float(v) for p in periods for _, v in p["equity"]]  # 시작 잔고도 항상 포함합니다.
    target = max(max(values) - min(values), 1.0) / 4  # 잔고가 일정해도 눈금을 그립니다.
    base = 10 ** floor(log10(target))  # 필요한 자릿수를 찾습니다.
    step = next(n * base for n in (1, 2, 2.5, 5, 10) if n * base >= target)  # 읽기 쉬운 간격으로 반올림합니다.
    low = min(-1, floor((min(values) - 100) / step))  # 시작점보다 낮은 눈금 하나를 확보합니다.
    high = max(1, ceil((max(values) - 100) / step))  # 시작점보다 높은 눈금도 확보합니다.
    return [100 + n * step for n in range(low, high + 1)]  # 공통 세로축 값입니다.


def _time(value):  # 날짜와 시각을 그래프의 가로 좌표로 변환합니다.
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))  # UTC 표기와 날짜만 있는 경우를 모두 읽습니다.
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()  # 컴퓨터의 지역 설정에 따른 차이를 없앱니다.


def _balance(period, ticks, i):  # 거래를 마칠 때 반영한 잔고를 계단형 그래프로 그립니다.
    points = period["equity"]  # 보유 중 평가손익은 포함하지 않습니다.
    if not points:  # 거래 자료가 비어 있어도 다른 결과를 열 수 있습니다.
        return "<p>청산 후 잔고 기록 없음</p>"  # 누락 자료를 0으로 표시하지 않습니다.
    start, end = _time(points[0][0]), _time(points[-1][0])  # 첫 기록과 마지막 기록 사이를 그립니다.
    def y(value):  # 잔고를 위쪽부터 세는 SVG 좌표로 바꿉니다.
        return 120 - 106 * (float(value) - ticks[0]) / (ticks[-1] - ticks[0])  # 잔고가 클수록 위에 표시합니다.
    plot = [f'<figure><figcaption>청산 후 잔고 · 시작 100<span>최종 구성</span></figcaption><svg viewBox="0 0 512 148" role="img" aria-label="{escape(str(period["name"]))} 청산 후 잔고 변화">']  # 그림에 대체 설명을 제공합니다.
    for value in ticks:  # 두 기간에 동일한 가로선을 그립니다.
        line = 'stroke="#94a8b6" stroke-dasharray="4 4"' if value == 100 else 'stroke="#e5ebef"'  # 시작 잔고 100은 점선으로 구분합니다.
        plot.append(f'<text x="33" y="{y(value) + 4:.1f}" text-anchor="end">{value:g}</text><path d="M42 {y(value):.1f}H508" {line}/>')  # 눈금과 수평선을 추가합니다.
    path = [f'M42 {y(points[0][1]):.2f}']  # 첫 기록 위치에서 선을 시작합니다.
    for date, value in points[1:]:  # 청산 직전까지 직전 잔고를 유지합니다.
        x = 42 + 466 * (_time(date) - start) / max(1, end - start)  # 경과 시간만큼 옆으로 이동합니다.
        path.append(f'H{x:.2f}V{y(value):.2f}')  # 손익이 확정된 시점에 잔고를 갱신합니다.
    path.append("H508")  # 시작 시각과 종료 시각이 같아도 잔고를 표시합니다.
    plot.append(f'<path d="{"".join(path)}" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linejoin="round"/><circle cx="508" cy="{y(points[-1][1]):.2f}" r="3.5" fill="var(--ink)"/>')  # 최종 잔고 위치에 점을 찍습니다.
    for x, side, point in ((42, "start", points[0]), (508, "end", points[-1])):  # 실제 기록의 양 끝 날짜를 사용합니다.
        plot.append(f'<text x="{x}" y="142" text-anchor="{side}">{escape(str(point[0])[:10])}</text>')  # 시세 데이터의 전체 기간과 구분합니다.
    return "".join(plot) + "</svg></figure>"  # 잔고 그래프를 완성합니다.


def _panel(p, ticks, i):  # 한 기간의 모의 거래 결과를 표시합니다.
    policies = p["policies"]  # 같은 구간에서 판단 기준만 달리한 결과입니다.
    final, mean = policies["ABCD"], policies["mean"]  # 네 모델 구성과 순손익률을 평균으로 바꾼 구성을 비교합니다.
    name = escape(str(p["name"]))  # 기간 이름을 안전하게 삽입합니다.
    color = "--ink:#006b63;--soft:#e6f5f1" if i == 0 else "--ink:#3b55a8;--soft:#ebefff"  # 기간별 강조색을 정합니다.
    stage = "1차 검증 · 구성 비교" if i == 0 else "2차 검증 · 모델과 규칙 고정"  # 검증 기간의 쓰임을 구분합니다.
    html = [f'<article class="period" style="{color}"><header><h2>{name}</h2><small>{stage}</small></header><dl>']  # 카드 제목과 수치 영역을 엽니다.
    html.append(f'<div><dt>누적 수익률</dt><dd>{final["return_pct"]:+.2f}%</dd></div>')  # 최종 구성의 누적 결과입니다.
    html.append(f'<div><dt>최대 낙폭 상한</dt><dd>{final["dd_pct"]:.2f}%</dd></div>')  # 실측 낙폭과 구별합니다.
    html.append(f'<div><dt>진입 횟수</dt><dd>{final["fills"]:,}회</dd></div></dl>')  # 개별 후보의 체결 수와 구분합니다.
    html.append(_balance(p, ticks, i))  # 청산 시점별 잔고를 삽입합니다.
    html.append(f'<div class="scroll"><table aria-label="{name} 계좌 모의 거래"><thead><tr><th>판단 단계</th><th>주문</th><th>진입</th><th>보유 구간</th><th>낙폭 상한</th><th>누적 수익률</th></tr></thead><tbody>')  # 표 머리글입니다.
    for key, label in (("AB", "주문 선별"), ("ABC", "＋ 수량 조절"), ("ABCD", "＋ 청산 판단"), ("mean", "평균값 대체¹")):  # 모델을 차례로 추가한 뒤 비교 구성을 표시합니다.
        row = policies[key]  # 한 구성에 해당하는 수치만 사용합니다.
        style = ' class="final"' if key == "ABCD" else ""  # 최종 구성을 강조합니다.
        html.append(f'<tr{style}><th scope="row">{label}</th><td>{row["attempts"]:,}</td><td>{row["fills"]:,}</td><td>{row["held4"]:,}</td><td>{row["dd_pct"]:.2f}%</td><td>{row["return_pct"]:+.2f}%</td></tr>')  # 횟수와 비율을 한 행에서 비교합니다.
    dd = final["dd_pct"] - mean["dd_pct"]  # 예측값 사용 시 낙폭 상한의 차이입니다.
    net = final["return_pct"] - mean["return_pct"]  # 수익률 차이는 퍼센트포인트로 표시합니다.
    html.append(f'</tbody></table></div><p class="delta">평균값 대신 주문별 손익 예측을 쓰면<br><b>낙폭 상한 {dd:+.2f}%p · 누적 수익률 {net:+.2f}%p</b></p></article>')  # 비교 기준과 차이의 방향을 밝힙니다.
    return "".join(html)  # 한 기간의 결과를 반환합니다.


def render(result):  # 외부 파일이나 서버에 의존하지 않는 보고서를 만듭니다.
    periods = result["periods"]  # 계산이 끝난 각 검증 기간을 입력 순서대로 읽습니다.
    ticks = _axis(periods)  # 기간별 잔고 변화를 같은 눈금에서 비교합니다.
    html = ['<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">']  # 한글과 모바일 화면을 지원합니다.
    html.append(f'<title>ETH 4시간봉 · 시계열 ML 순차 의사결정 실험</title><style>{_STYLE}</style></head><body><main>')  # 스타일과 제목을 문서에 포함합니다.
    html.append('<div class="head">시계열 ML 기반 순차 의사결정 시스템<span>ETH 4시간봉 · 오프라인 모의 거래</span></div>')  # 실험 범위를 표시합니다.
    html.append('<h1>주문 선별에서 수량 조절과 청산 판단까지</h1><p>2020–2023년 시세로 네 가지 판단에 필요한 LightGBM 모델을 학습했습니다. 체결 확률과 예상 순손익률로 주문을 고르고, 예상 손실 폭으로 수량을 조절한 뒤 4시간마다 추가 보유 가치를 평가합니다.</p>')  # 네 모델을 쓰는 순서를 설명합니다.
    html.append('<div class="grid">' + "".join(_panel(p, ticks, i) for i, p in enumerate(periods)) + '</div>')  # 각 기간의 계좌 결과를 나란히 배치합니다.
    html.append('<section class="review"><h2>개별 주문 후보의 예측 오차</h2><p>체결 확률은 전체 후보에서, 순손익률과 손실 폭은 체결된 후보에서 평가했습니다. 실제 모의 계좌는 이미 보유한 포지션과 주문 기준을 함께 고려해 진입합니다.</p>')  # 후보와 계좌 진입의 차이를 설명합니다.
    html.append('<div class="scroll"><table aria-label="예측 성능 비교"><thead><tr><th>기간</th><th>주문 후보 / 모의 체결</th><th>체결 확률 · Brier ↓<span>학습 평균 → 예측</span></th><th>순손익률 · MAE ↓<span>학습 평균 → 예측</span></th><th>손실 범위 포함률<span>목표 80%</span></th></tr></thead><tbody>')  # 지표별 비교 기준을 밝힙니다.
    for p in periods:  # 같은 순서로 검증 구간을 나열합니다.
        change = f' ({(p["brier"] / p["brier_base"] - 1):+.1%})' if p["brier_base"] else ""  # 기준 오차가 0이면 변화율을 생략합니다.
        html.append(f'<tr><th scope="row">{escape(str(p["name"]))}</th><td>{p["candidates"]:,} / {p["filled"]:,}</td><td>{p["brier_base"]:.4f} → <strong>{p["brier"]:.4f}{change}</strong></td><td>{p["mae_base"]:.2f}%p → {p["mae"]:.2f}%p</td><td>{p["coverage"]:.2f}%</td></tr>')  # 예측 오차와 손실 범위 포함률을 따로 표시합니다.
    html.append('</tbody></table></div></section>')  # 후보 단위의 비교를 마칩니다.
    if 'baselines' in result:  # 초기 실험도 실행한 경우에만 표를 추가합니다.
        html.append('<section class="review"><h2>초기 실험 · 다음 4시간 가격 변화율 예측</h2><p>2024–2025년의 별도 실험입니다. 모델의 입력을 바꿨을 때 예측 오차의 차이는 작았지만 모의 계좌의 보유 시간과 결과는 크게 달라졌습니다.</p>')  # 전환 배경을 설명합니다.
        html.append('<div class="scroll"><table><thead><tr><th>입력</th><th>가격 변화율 MAE</th><th>진입</th><th>보유 구간</th><th>낙폭 상한</th><th>누적 수익률</th></tr></thead><tbody>')  # 독립 실험의 평가 범위입니다.
        for key, title in [('1', '기술 지표'), ('2-A', '최근 가격 범위'), ('2-B', '가격 범위 + 거래량')]:  # 세 입력 구성을 구분합니다.
            row = result['baselines'][key]  # 같은 조건에서 집계한 결과입니다.
            html.append(f'<tr><th scope="row">{title}</th><td>{row["mae_pp"]:.4f}%p</td><td>{row["entries"]:,}</td><td>{row["exposure_bars"]:,}</td><td>{row["mdd_upper_pct"]:.2f}%</td><td>{row["return_pct"]:+.2f}%</td></tr>')  # 오차와 계좌 성과를 분리합니다.
        html.append('</tbody></table></div><p>2-A와 2-B는 개발 기간의 보유 빈도가 비슷하도록 기준을 맞췄습니다. 위의 주문 단위 실험과는 진입·보유 규칙이 달라 수익률만으로 우열을 정할 수 없습니다.</p></section>')  # 해석의 한계를 표시합니다.
    html.append('<footer>')  # 수치 아래에 실험 해석을 덧붙입니다.
    html.append('<b>¹ 평균값 대체</b> · 최종 구성에서 순손익률 예측만 학습 기간 평균으로 교체했습니다. 두 방식의 주문 기준은 2023년 주문 발행 건수를 맞춘 뒤 고정했습니다.<br>')  # 평균값 대체 실험의 통제 조건입니다.
    html.append('<b>계산 기준</b> · 기본 주문 규모는 잔고의 50%이며 편도 수수료 0.05%와 펀딩을 반영했습니다. 보유 구간은 체결 구간을 포함해 4시간씩 셉니다. 최대 낙폭 상한은 봉 안에서 계좌에 불리한 가격 순서를 가정한 추정치로, 청산 후 잔고 그래프의 낙폭과 다릅니다.<br>')  # 그래프와 위험 지표의 기준을 구분합니다.
    html.append('<b>해석의 한계</b> · 상태별 청산 판단의 효과를 구분하려면 체결 구간 직후 일괄 청산한 결과와 비교해야 합니다. 두 기간의 길이가 다르며 모든 수치는 과거 시세를 재생한 모의 결과입니다.</footer></main></body></html>')  # 실거래 성과로 해석하지 않도록 합니다.
    return "".join(html)  # 호출자가 지정한 위치에 저장할 수 있도록 문자열로 반환합니다.
