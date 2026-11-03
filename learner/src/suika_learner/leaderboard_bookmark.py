"""The page that offers the leaderboard bookmark.

The leaderboards answer only a signed-in browser. Rather than control a browser or handle its
session, the user clicks a bookmark on their own signed-in suika.world tab
(`leaderboard_bookmark.js`), which saves the games' links to a file for `suika-replays --from`.
"""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote

from suika_learner.env_pool import REPO_ROOT

BOOKMARK_SCRIPT = Path(__file__).with_name("leaderboard_bookmark.js")
BOOKMARK_PAGE = REPO_ROOT / ".cache" / "leaderboard-bookmark.html"
BOOKMARK_NAME = "Suika leaderboard"

PAGE = """<!doctype html>
<meta charset="utf-8">
<title>{name} bookmark</title>
<body style="font-family: system-ui, sans-serif; max-width: 40rem; margin: 3rem auto">
<h1>{name}</h1>
<ol>
<li>Show the bookmarks bar (Ctrl+Shift+B) and drag this link onto it:
<a href="{link}">{name}</a></li>
<li>Open <a href="https://suika.world">suika.world</a> and sign in.</li>
<li>Click the bookmark there. It saves <code>suika-leaderboard.txt</code> to your downloads.</li>
<li>Run <code>uv run suika-replays --from &lt;that file&gt;</code>.</li>
</ol>
<p>If dragging fails, add a bookmark by hand and paste this as its address:</p>
<textarea rows="6" style="width: 100%" readonly>{link_text}</textarea>
</body>
"""


def bookmark_link(source: str) -> str:
    """The script as one bookmark address; its line breaks survive the encoding."""
    return "javascript:" + quote(source, safe="")


def write_bookmark_page(output: Path = BOOKMARK_PAGE) -> Path:
    link = bookmark_link(BOOKMARK_SCRIPT.read_text(encoding="utf-8"))
    page = PAGE.format(name=BOOKMARK_NAME, link=html.escape(link), link_text=html.escape(link))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output
