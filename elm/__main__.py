"""Allow running the ELM CLI via `python -m elm`."""

from elm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
