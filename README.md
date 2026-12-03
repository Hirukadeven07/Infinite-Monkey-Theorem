<div align="center">

# Infinite Monkey Theorem

<img src="assets/monkey-typewriter.png" alt="A chimpanzee seated at a typewriter" width="420" />

</div>

Watch a small language model (Qwen3) solve math problems many times at once, and see how giving it more compute at test time improves its answers, live in your browser.

<img src="assets/live-view.jpg" alt="Live view: sixteen answers streaming, an answer tally and an accuracy curve" width="900" />

## What you need

- [Rust](https://rustup.rs) (stable)
- A Google Colab account with a GPU (L4 or A100 recommended)

## Get started

1. **Start the models.** Open `colab/tts_server.ipynb` in Colab, choose a GPU runtime, and click **Run all**. The first run takes 5–15 minutes.
2. **Start the site.** Run the command below, then open <http://127.0.0.1:8000>. The first build takes a minute or two, and the first start downloads MATH-500 (about 450 KB).
   ```bash
   cargo run --release
   ```
3. **Connect them.** Click the backend pill in the site's top-right corner, choose **Colab**, and paste the **URL** and **TOKEN** printed by the notebook's last cell. Both change every session.

Until you connect, the site uses a fake model so you can try it offline.

## Using it

- **Live:** pick a question, a method and how many answers to generate, press **Run**, and watch the answers stream in.
- **Bench:** run a set of MATH-500 questions and compare each method's accuracy against a single-answer baseline. If Colab disconnects, press **Resume** to continue.

## Development

```bash
cargo test                                   # the app: grader, methods, bench, server
pip install -r requirements.txt && pytest    # the Colab side: gateway and notebook
```

Settings come from environment variables: `TTS_PORT` (default 8000), `TTS_HOST`, `TTS_DB` (default `runs/tts.db`), `TTS_DATA` (default `data/math500.jsonl`) and `TTS_MOCK_DELAY` (seconds per word for the fake model).

## When you're done

Stop the Colab runtime: in Colab, go to **Runtime → Manage sessions → Terminate**. Closing the notebook doesn't stop it, and it keeps using compute units.

## Reference

Based on Snell et al. (2024), *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
