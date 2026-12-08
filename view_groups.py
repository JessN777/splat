"""A-Lab objects page: click an object from the GARField split to see its number and size in metres,
measure distances, and export it as a PLY. Needs only Python (no extra packages) and a browser.

    python view_groups.py            opens http://localhost:8791/  (Ctrl+C to stop)

The page's data (lab_scan/groups_viewer/data.bin + meta.json) was made from
lab_scan/states/garfield/garfield_split_nov19/split_*_v4.ply.
"""
import functools
import http.server
import socketserver
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "lab_scan" / "groups_viewer"


def main(port: int = 8791) -> None:
    if not (ROOT / "data.bin").is_file():
        sys.exit(f"{ROOT / 'data.bin'} not found.")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = functools.partial(Quiet, directory=str(ROOT))
    for p in range(port, port + 20):
        try:
            httpd = socketserver.ThreadingTCPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port.")
    url = f"http://localhost:{p}/"
    print(f"A-Lab objects: {url}   (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
