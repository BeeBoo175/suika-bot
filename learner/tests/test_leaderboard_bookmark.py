import html
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

from suika_learner.leaderboard_bookmark import BOOKMARK_SCRIPT, write_bookmark_page
from suika_learner.replay_download import game_ids_in

SOLO_ID = "11111111-2222-4333-8444-555555555555"

# Runs the bookmark with a stand-in page: the given origin, status and answer text.
HARNESS = """
const [script, origin, status, answer] = process.argv.slice(1);
const seen = { alerts: [], saved: null };
globalThis.location = { origin };
globalThis.alert = (text) => seen.alerts.push(text);
globalThis.fetch = async () => ({ ok: status === "200", status: Number(status),
  text: async () => answer });
globalThis.Blob = class { constructor(parts) { this.text = parts.join(""); } };
URL.createObjectURL = (blob) => { seen.saved = blob.text; return "blob:x"; };
URL.revokeObjectURL = () => {};
globalThis.document = { createElement: () => ({ click() {} }) };
eval(require("node:fs").readFileSync(script, "utf8"));
setTimeout(() => console.log(JSON.stringify(seen)), 50);
"""


def run_bookmark(answer: str, origin: str = "https://suika.world", status: int = 200) -> dict:
    command = ["node", "-e", HARNESS, str(BOOKMARK_SCRIPT), origin, str(status), answer]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "answer",
    [
        json.dumps([{"result": {"data": f'{{a:[{{lobby_code:"{SOLO_ID}"}}]}}'}}]),
        json.dumps([{"result": {"data": [{"lobby_code": SOLO_ID, "score": 1}]}}]),
    ],
)
def test_the_saved_file_holds_each_game_for_the_downloader(answer: str):
    seen = run_bookmark(answer)

    assert game_ids_in(seen["saved"]) == [SOLO_ID]
    assert seen["alerts"] == ["1 games saved to suika-leaderboard.txt in your downloads folder."]


@pytest.mark.parametrize(
    ("origin", "status", "message"),
    [
        ("https://example.com", 200, "Open suika.world"),
        ("https://suika.world", 401, "Sign in"),
        ("https://suika.world", 500, "status 500"),
        ("https://suika.world", 200, "format may have changed"),
    ],
)
def test_nothing_is_saved_when_the_games_cannot_be_read(origin: str, status: int, message: str):
    seen = run_bookmark("[]", origin, status)

    assert seen["saved"] is None
    assert message in seen["alerts"][0]


def test_the_page_offers_the_whole_script_as_a_bookmark(tmp_path: Path):
    page = write_bookmark_page(tmp_path / "page.html").read_text(encoding="utf-8")

    link = html.unescape(re.search(r'<a href="(javascript:[^"]+)"', page)[1])

    assert unquote(link.removeprefix("javascript:")) == BOOKMARK_SCRIPT.read_text(encoding="utf-8")
