"""Serve colab/gateway.py with the fake policy and PRM, for testing the Rust client against it.

    python -m tools.fake_gateway --port 8765 --token t0k
"""
import argparse

import uvicorn

from colab.gateway import create_app
from tests.fakes import INFO, FakePolicy, FakePrm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", required=True)
    args = ap.parse_args()
    uvicorn.run(create_app(FakePolicy(), FakePrm(), args.token, INFO), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
