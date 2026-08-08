"""web/ 폴더를 로컬 서버로 띄운다.

사용:
  python serve.py            → http://localhost:8050
  python serve.py 9000       → 포트 직접 지정
  PORT=9000 python serve.py  → 환경변수로 지정
"""
import http.server
import os
import socketserver
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", 8050))
WEB = os.path.join(os.path.dirname(__file__), "web")
os.chdir(WEB)


class Server(socketserver.TCPServer):
    allow_reuse_address = True  # 종료 직후 재실행 시 Address already in use 방지


handler = http.server.SimpleHTTPRequestHandler
try:
    with Server(("", PORT), handler) as httpd:
        print(f"서울 3D 지도 → http://localhost:{PORT}  (Ctrl+C 종료)")
        httpd.serve_forever()
except OSError as e:
    if e.errno == 48:
        print(f"포트 {PORT} 가 이미 사용 중입니다. 다른 포트로: python serve.py {PORT + 1}")
        sys.exit(1)
    raise
except KeyboardInterrupt:
    print("\n종료")
