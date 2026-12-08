"""
Start the Behind Motion demo.

    python run.py              # opens http://127.0.0.1:5000 in your browser
    python run.py --port 8080 --no-browser
"""
import argparse
import threading
import webbrowser

from behindmotion.server import app


def main():
    ap = argparse.ArgumentParser(description="Behind Motion - see where things are going.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}"
    print(f"\n  Behind Motion is running at {url}\n  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
