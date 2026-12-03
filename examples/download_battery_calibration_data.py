"""按固定文件 ID 下载并校验 #11b 的公开 NCR-18650B 数据。

运行: python examples/download_battery_calibration_data.py
已有文件若 SHA-256 匹配则跳过，不重复联网。
"""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "calibration" / "ncr18650b"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = DATA / item["filename"]
        if path.exists() and sha256(path) == item["sha256"]:
            print(f"[校验] {path.name} 已存在且匹配，跳过")
            continue
        request = Request(item["download_url"],
                          headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise RuntimeError(f"SHA-256 不匹配: {path.name}")
        path.write_bytes(payload)
        print(f"[下载] {path.name} 校验通过")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
