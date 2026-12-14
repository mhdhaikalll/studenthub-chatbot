import json
import subprocess
import sys
import urllib.request

API = "http://127.0.0.1:3000"


def login() -> str | None:
    body = json.dumps(
        {
            "email": "ahmad.sulaiman1@student.uitm.edu.my",
            "password": "Password123!",
        }
    ).encode()
    request = urllib.request.Request(
        f"{API}/auth/login",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)["accessToken"]
    except Exception as exc:
        print("login failed:", type(exc).__name__, exc)
        return None


token = login()
if token:
    result = subprocess.run(
        [sys.executable, "-m", "app.preflight", "--token", token],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    print(result.stdout)
    print(result.stderr[-200:] if result.returncode else "")
