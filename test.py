"""Smoke test for the full toxicity pipeline."""

from pipeline import run_pipeline

TEXT = """Good morning everyone! You are such a disgusting excuse for a human being. 
I really enjoyed the lecture today. I hope you die in a fire. 
The weather is nice outside."""


def main() -> None:
    run_pipeline(TEXT)


if __name__ == "__main__":
    main()
