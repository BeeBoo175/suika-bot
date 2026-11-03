// Runs as a bookmark on a signed-in suika.world page: asks both leaderboards with the page's own
// session and saves the links of their games to a text file for `suika-replays --from`.
(async () => {
  const site = "https://suika.world";
  if (location.origin !== site) {
    alert("Open suika.world, sign in, then click this bookmark.");
    return;
  }
  const query = new URLSearchParams({ batch: "1", input: JSON.stringify({ 0: "-1" }) });
  const ids = new Set();
  let sample = "";
  for (const board of ["get_singleplayer", "get_coop"]) {
    const response = await fetch("/api/trpc/leaderboards." + board + "?" + query);
    if (!response.ok) {
      alert(
        response.status === 401
          ? "Sign in to suika.world first, then click the bookmark again."
          : "The leaderboard answered with status " + response.status + ".",
      );
      return;
    }
    const answer = await response.text();
    sample = sample || answer.slice(0, 200);
    // An entry names its game in lobby_code, possibly inside escaped text.
    for (const match of answer.matchAll(/lobby_code\\*"?\s*:\s*\\*"([A-Za-z0-9-]{4,36})/g)) {
      ids.add(match[1]);
    }
  }
  if (ids.size === 0) {
    alert("No game ids found; the leaderboard format may have changed. It begins: " + sample);
    return;
  }
  const list = [...ids].map((id) => site + "/game/" + id).join("\n") + "\n";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([list], { type: "text/plain" }));
  link.download = "suika-leaderboard.txt";
  link.click();
  URL.revokeObjectURL(link.href);
  alert(ids.size + " games saved to suika-leaderboard.txt in your downloads folder.");
})().catch((error) => alert("The leaderboard could not be read: " + error.message));
