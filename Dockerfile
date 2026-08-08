# 서울 3D 지도 — 한 번에 실행되는 컨테이너 이미지
#   기본 동작: web/ (미리 생성된 데이터 + 로컬 three.js) 를 8050 포트로 서빙.
#   → Overpass 등 외부 API 에 의존하지 않으므로 항상 문제없이 뜬다.
#   데이터 재생성이 필요할 때만:  docker compose run --rm fetch
FROM python:3.12-slim

# 데이터 재생성(fetch_data.py) 에 필요한 라이브러리. 서빙만 할 땐 안 써도 무방.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

WORKDIR /app
COPY . /app

ENV PORT=8050
EXPOSE 8050

# 헬스체크: 서버가 실제로 응답하는지 확인
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8050)}/').read()" || exit 1

# 기본: 웹 서버 실행 (미리 만들어진 데이터 사용)
CMD ["python", "serve.py"]
