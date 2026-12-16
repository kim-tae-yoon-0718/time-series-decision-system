#@title 시계열 ML 포트폴리오 간편 실행
#@markdown 프로젝트 안에 가상환경을 준비한 뒤 과거 시세로 실험을 재현하고 브라우저에서 결과를 엽니다.
import hashlib  # 설치 조건이 바뀌었는지 확인합니다.
import os  # 운영체제별 Python 실행 경로를 고릅니다.
import subprocess  # 전용 환경에서 명령을 실행합니다.
import sys  # 현재 Python 버전과 선택한 옵션을 읽습니다.
from pathlib import Path  # 공백이나 한글이 포함된 폴더도 지원합니다.

ROOT = Path(__file__).resolve().parent  # 시작 파일이 있는 저장소입니다.
ENV = ROOT / '.venv'  # 프로젝트 안에만 패키지를 설치합니다.
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')  # 가상환경의 Python입니다.


def main():  # 설치와 실행 절차를 연결합니다.
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):  # 고정된 수치 계산 패키지를 사용할 수 있는 범위입니다.
        raise SystemExit('Python 3.10~3.12를 사용하세요. 원본 실험은 3.10에서 실행했습니다.')  # 버전이 맞지 않으면 설치 전에 안내합니다.
    if not PYTHON.is_file():  # 첫 실행 때만 전용 환경을 만듭니다.
        print('프로젝트 전용 Python 환경을 준비합니다.', flush=True)  # 다운로드 전에 준비 상태를 알립니다.
        subprocess.run([sys.executable, '-m', 'venv', str(ENV)], check=True)  # 시스템의 패키지를 변경하지 않습니다.
    command = [str(PYTHON), '-B', '-X', 'utf8']  # Windows 한글 경로와 문서를 UTF-8로 처리합니다.
    stamp = ENV / 'requirements.sha256'  # 마지막 설치가 성공한 목록의 지문입니다.
    digest = hashlib.sha256((ROOT / 'requirements.txt').read_bytes()).hexdigest()  # 현재 의존성 목록을 읽습니다.
    if not stamp.exists() or stamp.read_text('ascii') != digest:  # 처음 실행하거나 목록이 달라졌을 때만 설치합니다.
        print('고정된 버전의 패키지를 설치합니다. 첫 설치에는 인터넷 연결이 필요합니다.', flush=True)  # 외부 통신이 필요한 단계를 설명합니다.
        subprocess.run(command + ['-m', 'pip', 'install', '--disable-pip-version-check', '-r', 'requirements.txt'], cwd=ROOT, check=True)  # 지정한 환경만 준비합니다.
        stamp.write_text(digest, 'ascii')  # 설치가 끝났다는 표시를 남깁니다.
    args = sys.argv[1:]  # 선택한 실행 옵션을 전달합니다.
    if '--no-open' not in args:  # 바탕화면 실행은 브라우저에서 결과를 확인합니다.
        args.append('--open')  # 웹 서버 없이 HTML을 엽니다.
    return subprocess.call(command + ['run.py', *args], cwd=ROOT)  # 실험 실패도 실행기에 전달합니다.


if __name__ == '__main__':  # 직접 실행한 경우에만 가상환경을 만듭니다.
    raise SystemExit(main())  # 명령의 종료 상태를 반환합니다.
