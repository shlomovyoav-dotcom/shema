"""python -m shema.app — start the listening studio."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="shema studio — a listener that remembers")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8340)
    args = parser.parse_args()

    from .main import run

    print(f"shema studio → http://{args.host}:{args.port}")
    run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
