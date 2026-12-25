"""Offline consistency checks for the static public demo."""

import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[1] / "docs"
DEMO = DOCS / "assets/demo"


def data(name):
    text = (DEMO / f"{name}.js").read_text()
    return json.loads(text.removeprefix(f"const {name} = ").removesuffix(";\n"))


def test_review_inputs():
    catalog = data("catalog")
    episodes = catalog["episodes"]
    assert len({e["id"] for e in episodes}) == len(episodes) == 100
    assert Counter(e["label"] for e in episodes) == {"approved": 84, "rejected": 16}
    assert episodes[93]["task"] == "Move the faucet to the center of the sink"
    for i, e in enumerate(episodes):
        assert len(e["samples"]) == 3 and all(0 <= n < e["frames"] for n in e["samples"])
        assert len(e["state"]) == 3 and all(len(channel) == 64 for channel in e["state"])
        assert e["nearest"][0] != i and 0 <= e["nearest"][0] < 100
        assert not {"source_uri", "catalog", "content_hash", "labeled_by"}.intersection(e)
    pairs = catalog["pairs"]
    assert len({tuple(sorted([a, b])) for a, b, _ in pairs}) == len(pairs)
    assert all(0 <= a < 100 and 0 <= b < 100 and a != b and 0.9 <= s <= 1 for a, b, s in pairs)
    assert [sum(s >= t for _, _, s in pairs) for t in (0.9, 0.95, 0.97)] == [577, 14, 1]


def test_quality_and_benchmark_data():
    signals = data("signals")
    assert [s["spans"] for s in signals] == [[[20, 35]], [[20, 35]], [[26, 27]], [[26, 27]]]
    assert all(len(s["clean"]) == len(s["changed"]) == 60 for s in signals)
    results = data("results")
    coffee = results["gates"]["aloha_static_coffee"]["0.97"]
    assert coffee["visual"]["fp"] == 519 and coffee["verified"]["fp"] == 0
    assert coffee["visual"]["tp"] == coffee["verified"]["tp"] == 48
    assert results["ingest"][-1][0] == 95658
    assert results["scale"][-1][0] == 1000000
    assert round(results["speed"]["fp16"], 2) == 11.42


def test_local_links_and_assets():
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("src", "href") and not urlsplit(value).scheme:
                    dest = urlsplit(value).path
                    if dest:
                        assert (self.root / dest).is_file(), dest

    for page in ("index", "curation", "studio", "quality", "benchmarks", "assets/demo/credits"):
        path = DOCS / f"{page}.html"
        parser = Links()
        parser.root = path.parent
        parser.feed(path.read_text())
    for name in ("frames-0", "frames-1", "frames-2", "quality"):
        assert (DEMO / f"{name}.webp").read_bytes()[8:12] == b"WEBP"
