"""Files with hand-taught data: taught poses (records.jsonl) and placing routes (routes.json)."""
import json

from . import ROOT

TEACH_FILE = ROOT / "data" / "teach" / "records.jsonl"
ROUTES_FILE = ROOT / "data" / "teach" / "routes.json"


def latest_record(label, path=TEACH_FILE):
    """The newest taught record with this label."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    hits = [r for r in map(json.loads, filter(str.strip, lines)) if r["label"] == label]
    if not hits:
        raise SystemExit(f"no record '{label}' in {path}")
    return hits[-1]


def load_routes(path=ROUTES_FILE):
    """{name: {"source", "waypoints", ...}}, empty if there is no file yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_routes(routes, path=ROUTES_FILE):
    path.write_text(json.dumps(routes, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
