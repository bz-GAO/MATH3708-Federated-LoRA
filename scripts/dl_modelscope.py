"""Download a ModelScope model repo (root files only, excluding original/onnx) via curl."""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


def main():
    repo, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=False"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    files = data["Data"]["Files"]
    for item in files:
        if item.get("Type") != "blob":
            continue
        name = item["Name"]
        if name.endswith((".bin", ".pth", ".onnx", ".gguf")) or name.startswith("."):
            continue
        dst = out_dir / name
        size = int(item.get("Size", 0))
        if dst.is_file() and size > 0 and dst.stat().st_size == size:
            print(f"[skip] {name} ({size} bytes)")
            continue
        dl_url = f"https://modelscope.cn/models/{repo}/resolve/master/{name}"
        print(f"[download] {name} ({size/1e6:.1f} MB)...", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(dst), dl_url], check=True)
    print(f"[done] {repo} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
