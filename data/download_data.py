"""Download the two public datasets from UCI and unpack them into data/raw."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).parent / "raw"
URLS = {
    "wisdm": "https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
    "uci_har": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
}


def unpack(blob, dest):
    """Unpack, including a zip inside the zip (both UCI archives nest one)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            if n.lower().endswith(".zip"):
                unpack(z.read(n), dest)
        z.extractall(dest, [n for n in z.namelist() if not n.lower().endswith(".zip")])


if __name__ == "__main__":
    # Optional: python data/download_data.py wisdm=/path/a.zip uci_har=/path/b.zip
    local = dict(a.split("=", 1) for a in sys.argv[1:])
    for name, url in URLS.items():
        if (RAW / name).exists() and not local.get(name):
            print(name, "already present"); continue
        print("reading", local.get(name, url))
        blob = Path(local[name]).read_bytes() if name in local else urllib.request.urlopen(url).read()
        unpack(blob, RAW / name)
