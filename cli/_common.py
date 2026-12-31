"""Shared argparse argument groups for rba_lstm CLI subcommands."""

from __future__ import annotations

import argparse


def add_artifacts_root_arg(parser: argparse.ArgumentParser, *, default: str = "artifacts") -> None:
    parser.add_argument("--artifacts-root", type=str, default=default)


def add_json_flag(parser: argparse.ArgumentParser, *, help_text: str = "Emit JSON output") -> None:
    parser.add_argument("--json", action="store_true", dest="as_json", help=help_text)


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    seq_len: int | None = 10,
    hidden_dim: int | None = 32,
    num_layers: int | None = 2,
    rnn_type: str | None = "lstm",
    seed: int | None = 42,
    include_seq_len: bool = True,
    include_num_layers: bool = True,
    include_seed: bool = True,
) -> None:
    if include_seq_len:
        parser.add_argument("--seq-len", type=int, default=seq_len, help="Sliding window sequence length")
    parser.add_argument("--hidden-dim", type=int, default=hidden_dim, help="RNN hidden layer dimension")
    if include_num_layers:
        parser.add_argument("--num-layers", type=int, default=num_layers, help="Number of stacked RNN layers")
    parser.add_argument("--rnn-type", type=str, default=rnn_type, choices=["lstm", "gru"], help="RNN backbone type")
    if include_seed:
        parser.add_argument("--seed", type=int, default=seed, help="Random seed")


def add_scoring_args(
    parser: argparse.ArgumentParser,
    *,
    sigma: float = 3.0,
    scoring_mode: str = "mse",
    decision_mode: str = "sigma",
    include_decision_mode: bool = True,
    include_rule_escalation: bool = True,
) -> None:
    parser.add_argument("--sigma", type=float, default=sigma)
    parser.add_argument("--scoring-mode", type=str, default=scoring_mode, choices=["mse", "mahalanobis"])
    if include_decision_mode:
        parser.add_argument("--decision-mode", type=str, default=decision_mode, choices=["sigma", "percentile"])
    if include_rule_escalation:
        parser.add_argument(
            "--rule-escalation",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable or disable rule-based tier escalation",
        )
