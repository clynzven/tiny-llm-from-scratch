#!/usr/bin/env bash
# Gate for every lesson: fails on any formatting, lint, or test problem.
set -euo pipefail
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --quiet
