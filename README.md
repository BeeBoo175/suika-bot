# Suika Bot

A bot that plays [suika.world](https://suika.world), a fruit merging game. I wrote the physics simulator, trained the model in PyTorch and made it run in the browser as a bookmark.

This is an unofficial fan project. It is not affiliated with or endorsed by Suika World, and the game and its artwork belong to its makers.

## Results

The model I kept passes 5,500 points, about the second watermelon, in 60% of games. That is measured on 1,536 reserved games that played no part in choosing it. The mean score is 7,519 and the best game scored 26,790. The reference recipe reached 46.6% on the comparison games.

I trained the same network seven ways, three times each, and every run played the same 512 fruit sequences. The best recipe is clearly better than the reference, but its lead over the next two recipes could be chance. Scores come from the simulator, and I have not measured the live game.

## How it works

The model starts by copying 200 recorded games from top players, then plays itself. A search that looks two drops ahead plays further games, and the network learns from its choices. The result is a transformer of about 5.4 million parameters that reads every fruit on the board and outputs a column to drop in and the score to expect.

Training needs millions of games, so it runs on a Rust port of the game's engine. The browser runs the game's own physics module instead, and the finished model is an ONNX file that ONNX Runtime Web runs in the page. The bot is delivered as a bookmarklet, so there is no extension and no server.

## What is in here

| Folder | What it does |
| --- | --- |
| `packages/core` | Fruit rules, jar shape and the game's physics constants |
| `packages/engine` | The game loop on the game's own Rapier, with exact save and restore |
| `packages/extractor` | Reads the live board from a suika.world page |
| `packages/overlay` | The panel, the guide line and the slot a model plugs into |
| `packages/bundle` | Builds the bookmarklet and runs the development server |
| `packages/sim` | The engine in Node, the game's fruit bags and a replay reader |
| `packages/rust-engine` | The same game loop in Rust, used for bulk training games |
| `learner` | The Python training pipeline, evaluation and ONNX export |
| `ops/cloud` | Scripts for running long jobs on a rented GPU |

## Run it

You need Node.js 22 or newer.

```sh
npm install
npm run build
```

The build writes the bookmarklet and its setup page to `packages/bundle/dist`. Open `index.html` there and drag the Suika Bot button onto your bookmarks bar. Then open a game on suika.world and click the bookmark. This standalone build has no model, so it shows the live game and the board numbers. The bookmark from the site, or the development one below, loads a model that adds advice and autoplay.

`npm run dev` serves a development bookmark that reloads on every save, and `npm run check` runs the type checks, lint, formatting and every test.

## Train a model

The training code uses Python 3.12 or newer with [uv](https://docs.astral.sh/uv/), and a CUDA GPU for anything beyond a smoke test.

```sh
cd learner
uv sync
uv run suika-pipeline --help
```

The Rust engine is optional but about twice as fast as the Node workers on my desktop. Build it with `ops/cloud/build_rust.sh`, which also checks that it replays a recorded game to the exact score. The best recipe takes about 26 hours per run on a rented GPU.

## Data and credits

`learner/data/expert-replays` holds 200 recorded games from top players, taken from the game's public replays. They are the only human data the model sees, and they hold drop positions only, with no names. The trained model is not stored here, it comes out of the pipeline.

## License

MIT, see [LICENSE](LICENSE). It covers the code in this repository, not the game's artwork or the recorded games.
