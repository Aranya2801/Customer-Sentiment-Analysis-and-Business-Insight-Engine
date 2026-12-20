"""The demo page must give the same answers as the Python Analyzer.

Runs web/engine.js under Node on a set of reviews and compares class
probabilities and aspect output with csa.analyzer. Skipped when Node is not
installed.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    "Gorgeous color, but it runs a full size small and the zipper broke after one wear.",
    "Love this dress, fits perfectly and the fabric is soft",
    "I really wanted to love this top. The print is pretty; however, the material is thin and see-through.",
    "Runs huge and the material is cheap, returning it",
    "It's ok. Nothing special.",
    "The sleeves are too long and the waist is boxy, though the colour is lovely!Would buy in another shade",
    "Paid $98 for this and it pilled after two washes. Not worth the money.",
    "Fits true to size, the length hits right at the knee. Comfy and soft",
    "Returned immediately. First, the product arrived in a very small bag that made for many wrinkles.",
    "\u201cBeautiful\u201d details \u2019n the hem\u2026 but itchy wool",
    "XS was snug in the bust; sized up to a S and it's perfect",
    "",
    "!!!",
    "The café-style blouse is très chic but the seams unraveled",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_engine_matches_python(tmp_path):
    from csa.analyzer import Analyzer
    from scripts.export_web_model import export

    export(tmp_path)
    an = Analyzer()
    runner = tmp_path / "run.js"
    runner.write_text(
        "const fs=require('fs');const CSA=require(process.argv[2]);"
        "const m=new CSA.Model(JSON.parse(fs.readFileSync(process.argv[3],'utf8')));"
        "const cases=JSON.parse(fs.readFileSync(0,'utf8'));"
        "process.stdout.write(JSON.stringify(cases.map(t=>m.analyze(t))));",
        encoding="utf-8",
    )
    out = subprocess.run(
        ["node", str(runner), str(ROOT / "web" / "engine.js"), str(tmp_path / "model.json")],
        input=json.dumps(CASES), capture_output=True, text=True, encoding="utf-8", check=True,
    )
    js = json.loads(out.stdout)
    for text, got in zip(CASES, js, strict=True):
        want = an.analyze(text)
        assert got["label"] == want["label"], text
        for c, p in want["probs"].items():
            assert abs(got["probs"][c] - p) < 1e-3, (text, c)
        assert [(a["aspect"], a["clause"], a["polarity"]) for a in got["aspects"]] == \
               [(a["aspect"], a["clause"], a["polarity"]) for a in want["aspects"]], text
        for g, w in zip(got["aspects"], want["aspects"], strict=True):
            assert abs(g["score"] - w["score"]) < 2e-3, text
