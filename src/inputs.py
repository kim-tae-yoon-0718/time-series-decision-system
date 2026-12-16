#@title ETHUSDT 무기한 선물 4시간봉과 펀딩 자료 복원
#@markdown 배포된 CSV 네 개의 SHA-256과 시각을 확인하고, 원래 실험과 같은 순서로 가격과 펀딩 내역을 연결합니다.
import csv  # 공개 시세의 열 이름을 기준으로 값을 읽습니다.
from hashlib import sha256  # 다운로드한 파일이 연구에 사용한 입력과 같은지 검사합니다.
from pathlib import Path  # 프로그램 실행 위치와 무관하게 저장소의 자료 폴더를 찾습니다.

if __package__:  # 저장소 루트에서 src.inputs로 불러온 경우입니다.
    from . import core as c  # 같은 패키지의 봉 자료형과 시간 변환 함수를 사용합니다.
else:  # src 안의 실행 파일이 inputs를 바로 불러온 경우입니다.
    import core as c  # 원 실험의 2020~2025년 자료 처리 함수를 공유합니다.


DATA = Path(__file__).resolve().parents[1] / "data"  # 저장소에 포함한 공개 자료의 기준 경로입니다.
REPLAY = DATA / "retrospective_2026"  # 2026년 1~11월 자료를 별도 경로에 보관합니다.
MARKET = DATA / "BINANCE_ETHUSDT_PERP_4h_2020_2025.csv"  # 13,152개 4시간봉이 담긴 원본입니다.
FUNDING = DATA / "BINANCE_ETHUSDT_PERP_funding_2020_2025.csv"  # 펀딩률과 정산 기준 가격 6,576건입니다.
LATER_MARKET = REPLAY / "BINANCE_ETHUSDT_PERP_4h_2026_01_11.csv"  # 2026년 소급 재생에 쓰는 2,004개 봉입니다.
LATER_FUNDING = REPLAY / "BINANCE_ETHUSDT_PERP_funding_2026_01_11.csv"  # 같은 구간의 펀딩 정산 1,002건입니다.
EXPECTED = {  # 각 원본의 출처 파일에서 대조한 해시를 고정합니다.
    MARKET: "4c843d183c2b6d24efb56faea21603fa84931f1808a0a6b7afa9740bb9ee09f5",  # 2020~2025년 시세입니다.
    FUNDING: "ef023c7cfec941bbe429c1d18fda453ccc951a54559508d9a07f23ba69c9b4e2",  # 2020~2025년 정산입니다.
    LATER_MARKET: "710339d961931f5bf5ded8ab99fbd821a8ff711a576554ceb77cc05c5a58be54",  # 2026년 시세입니다.
    LATER_FUNDING: "6761d5dbbdfbfcf23b2f8fc2b2ac9ecb0ceba0acf44f9ff677354914bb30ff0d",  # 2026년 정산입니다.
}  # ZIP과 Git으로 내려받은 자료에 같은 기준을 적용합니다.


def load_inputs():  # 원래 실험에서 사용한 봉 목록과 직전 봉별 펀딩 내역을 반환합니다.
    for path, digest in EXPECTED.items():  # 숫자 변환 전에 네 입력의 바이트를 각각 대조합니다.
        if sha256(path.read_bytes()).hexdigest() != digest:  # 시세 변경, 손상, 줄바꿈 변환도 찾습니다.
            raise ValueError(f"원본과 다른 파일입니다. 배포본을 다시 받아 주세요. {path.name}")  # 변형된 자료로 재현하지 않습니다.
    bars = c.read_bars(MARKET)  # 이전 구간은 원래 입력 함수의 검사를 그대로 통과해야 합니다.
    with LATER_MARKET.open(encoding="utf-8-sig", newline="") as source:  # 마감된 2026년 봉을 시간순으로 읽습니다.
        for row in csv.DictReader(source):  # 별도의 가격 보정이나 빈 구간 보간 없이 이어 붙입니다.
            values = [float(row[k]) for k in ("open", "high", "low", "close", "volume")]  # 시가·고가·저가·종가와 ETH 거래량 순입니다.
            bars.append(c.Bar(c.timestamp(row["timestamp"]), *values))  # 밀리초 단위 시작 시각을 UTC 초로 바꿉니다.
    if len(bars) != 15156 or any(b.time - a.time != c.HOURS4 for a, b in zip(bars, bars[1:])):  # 두 파일 경계를 포함하여 4시간 간격을 확인합니다.
        raise ValueError("4시간봉의 개수 또는 연결 시각을 확인하세요.")  # 누락이나 중복이 있으면 계산을 멈춥니다.
    funding = c.read_funding(FUNDING)  # 2025년까지는 당시 기록한 정산가와 대체 가격 구분을 보존합니다.
    with LATER_FUNDING.open(encoding="utf-8-sig", newline="") as source:  # 2026년 공개 정산 시각과 가격을 읽습니다.
        for row in csv.DictReader(source):  # 정산이 없었던 봉에는 가상의 비용을 추가하지 않습니다.
            event = c.timestamp(row["timestamp"])  # 원 실험처럼 정산 시각을 UTC 초로 변환합니다.
            if event % c.HOURS4 > 60:  # 원 실험과 같이 봉 경계 뒤 60초까지의 정산 지연을 허용합니다.
                raise ValueError(f"펀딩 정산 경계를 벗어났습니다. {event}")  # 다른 봉의 내역으로 잘못 배정하지 않습니다.
            event -= event % c.HOURS4  # 모의 원장에 쓸 정산 시각을 봉 경계에 맞춥니다.
            previous = event - c.HOURS4  # 경계에서 정산된 금액은 직전 봉의 보유분에 귀속합니다.
            amount = float(row["mark_price"]) * float(row["funding_rate"])  # ETH 한 단위당 정산 금액을 계산합니다.
            funding[previous].append((event, amount, row["mark_price_source"]))  # 매수·매도 부호와 수량은 재생 시 적용합니다.
    if sum(len(events) for events in funding.values()) != 7578:  # 이전 6,576건과 이후 1,002건을 합산합니다.
        raise ValueError("펀딩 정산 건수가 원본과 다릅니다.")  # 누락된 자료로 손익을 계산하지 않습니다.
    return bars, funding  # 평가 기간 구분과 학습 경계 설정은 호출하는 실험이 담당합니다.
