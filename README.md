<div align="center">

# Infinite Monkey Theorem

<img src="assets/monkey-typewriter.png" alt="A chimpanzee seated at a typewriter" width="420" />

</div>

Watch a small language model (Qwen3) solve math problems many times at once, and see how giving it more compute at test time improves its answers, live in your browser.

<img src="assets/live-view.jpg" alt="Live view: sixteen answers streaming, an answer tally and an accuracy curve" width="900" />

## What you need

- The app for your computer, from the [Releases](https://github.com/Hirukadeven07/Infinite-Monkey-Theorem/releases) page (or [Rust](https://rustup.rs) to build it yourself)
- A Google Colab account with a GPU (L4 or A100 recommended)

## Get started

1. **Start the models.** Open the notebook in Colab ([open it from GitHub](https://colab.research.google.com/github/Hirukadeven07/Infinite-Monkey-Theorem/blob/main/colab/tts_server.ipynb), or upload `tts_server.ipynb` from the download), choose a GPU runtime, and click **Run all**. The first run takes 5–15 minutes.
2. **Start the site.** Unzip the download and start `infinite-monkey` (on Windows, double-click `infinite-monkey.exe`). The site opens in your browser at <http://127.0.0.1:8000>. The first start downloads MATH-500 (about 450 KB) and keeps it, with your results, in `data/` and `runs/` next to where you started it.
   - On macOS and Linux, start it from a terminal in the unzipped folder: `./infinite-monkey`. If macOS says it can't check the app for malware, run `xattr -d com.apple.quarantine infinite-monkey` once.
   - To build it yourself instead, run `cargo run --release` in this repository. The first build takes a minute or two.
3. **Connect them.** Click the backend pill in the site's top-right corner, choose **Colab**, and paste the **URL** and **TOKEN** printed by the notebook's last cell. Both change every session.

Until you connect, the site uses a fake model so you can try it offline.

## Using it

- **Live:** pick a question, a method and how many answers to generate, press **Run**, and watch the answers stream in.
- **Bench:** run a set of MATH-500 questions and compare each method's accuracy against a single-answer baseline. If Colab disconnects, press **Resume** to continue.

## Development

```bash
cargo test                                   # the app: grader, methods, bench, server
pip install -r requirements.txt && pytest    # the Colab side: gateway and notebook
python -m tools.fake_gateway --token t0k     # then, in another terminal, the Rust client against it:
MONKEY_GATEWAY_URL=http://127.0.0.1:8765 MONKEY_GATEWAY_TOKEN=t0k cargo test -- --ignored
```

Settings come from environment variables: `TTS_PORT` (default 8000), `TTS_HOST`, `TTS_DB` (default `runs/tts.db`), `TTS_DATA` (default `data/math500.jsonl`), `TTS_MOCK_DELAY` (seconds per word for the fake model), `TTS_OPEN_BROWSER` (`0` to not open the browser at start), `TTS_LOG` (how much the console window logs, such as `debug`; default `info`) and `TTS_ALLOWED_HOSTS`. The site answers only to IP addresses and `localhost`, so other websites can't reach it through DNS rebinding. To open it under a host name, such as `my-pc.lan` on your network, list that name in `TTS_ALLOWED_HOSTS` (comma-separated).

## Moving from the Python version

The site used to be a Python app started with uvicorn; it is now a single Rust program.

- Download the app from Releases, or install Rust and run `cargo run --release`. You no longer need the `.venv`, except to run the Colab-side tests.
- Your existing `runs/tts.db` and `data/math500.jsonl` work as they are: old runs open, and paused benchmarks resume.
- On first start the database switches to SQLite's WAL mode, which makes saving results much faster. Two files appear next to it, `tts.db-wal` and `tts.db-shm`. Copy them with `tts.db`, or stop the site before copying it.
- `TTS_DB`, `TTS_DATA` and `TTS_MOCK_DELAY` mean what they did. Use `TTS_HOST` and `TTS_PORT` instead of uvicorn's `--host` and `--port`.
- The Colab notebook hasn't changed.

## When you're done

Stop the Colab runtime: in Colab, go to **Runtime → Manage sessions → Terminate**. Closing the notebook doesn't stop it, and it keeps using compute units.

## Reference

Based on Snell et al. (2024), *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
