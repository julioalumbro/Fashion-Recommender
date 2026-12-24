"""H&M fashion recommender: two-stage candidate generation + LightGBM ranking."""

import os

# This laptop runs x64 Python under Windows-on-ARM emulation. Polars' CPU-feature check
# misreads the emulated CPU (the instructions themselves work), so skip it. Must run
# before polars is first imported, which is why it lives in the package __init__.
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")


def main() -> None:
    from fashion_recommender.cli import main as cli_main

    cli_main()
