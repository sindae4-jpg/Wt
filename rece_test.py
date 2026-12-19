import os
import re
import requests

URL = "https://www.korearace.com/LiveTool/MapAI.asp?raceKey=20261219906"
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["CHAT_ID"].strip()

def send_telegram(msg: str):
    api = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(api, data={"chat_id": CHAT_ID, "text": msg[:3800]}, timeout=10).raise_for_status()

def main():
    headers = {
        "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
        "Referer": "https://www.korearace.com/",
        "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
    }
    try:
        r = requests.get(URL, headers=headers, timeout=15)
        enc = r.apparent_encoding or "euc-kr"
        text = r.content.decode(enc, errors="replace")
        title_m = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
        title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else "제목 없음"
        body = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", text, flags=re.S | re.I)
        body = re.sub(r"\s+", " ", body).strip()

        msg = (
            f"[경마 접속 테스트]\n"
            f"상태코드: {r.status_code}\n"
            f"인코딩: {enc} / 길이: {len(text)}\n"
            f"제목: {title}\n"
            f"앞부분: {body[:500]}"
        )
        print(msg)
        send_telegram(msg)
    except Exception as e:
        err = f"[경마 접속 실패]\n{type(e).__name__}: {e}"
        print(err)
        send_telegram(err)

if __name__ == "__main__":
    main()
