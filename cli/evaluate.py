"""CLI command for test-set anomaly evaluation and score plotting."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.decision import RULE_LABELS_EN, TIER_LABELS_EN
from core.evaluate import compute_test_errors, run_full_evaluation, save_anomaly_plot


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=str, default="artifacts/processed", help="Directory containing processed tensors")
    parser.add_argument("--model-dir", type=str, default="artifacts/model", help="Directory containing trained model artifacts")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size")
    parser.add_argument("--sigma", type=float, default=3.0, help="Standard deviation multiplier for anomaly threshold (mean + sigma * std)")
    parser.add_argument(
        "--scoring-mode",
        type=str,
        default="mse",
        choices=["mse", "mahalanobis"],
        help="Anomaly scoring mode (default: mse)",
    )
    parser.add_argument("--f-beta", type=float, default=2.0, help="Beta parameter for supplementary F-beta metric")
    parser.add_argument(
        "--decision-mode",
        type=str,
        default="sigma",
        choices=["sigma", "percentile"],
        help="4-tier RBA decision threshold mode (default: sigma)",
    )
    parser.add_argument(
        "--no-rule-escalation",
        action="store_true",
        help="Disable deterministic RBA rule escalation",
    )
    parser.add_argument("--plot-path", type=str, default="artifacts/anomaly_scores.png", help="Output path for the anomaly score plot")
    parser.add_argument("--no-show", action="store_true", help="Save plot to disk without opening a window")


def run(args: argparse.Namespace) -> None:
    eval_bundle = compute_test_errors(
        args.data_dir,
        args.model_dir,
        batch_size=args.batch_size,
        scoring_mode=args.scoring_mode,
    )
    metrics = run_full_evaluation(
        eval_bundle,
        sigma=args.sigma,
        processed_dir=args.data_dir,
        f_beta=args.f_beta,
        decision_mode=args.decision_mode,
        enable_rule_escalation=not args.no_rule_escalation,
        top_k=3,
    )
    test_errors = eval_bundle["test_errors"]
    threshold = metrics["threshold"]
    decisions = metrics["decisions"]
    tier_summary = metrics["tier_summary"]

    print(f"Scoring Mode            : {eval_bundle['scoring_mode'].upper()}")
    print(f"Anomaly Threshold (Mean + {args.sigma}*Std): {threshold:.4f}")
    print(f"False Alarm Rate (FAR)  : {metrics['far'] * 100:.2f}%")
    print(
        f"RBA Decision Summary    : ALLOW={tier_summary['ALLOW']} | MFA={tier_summary['MFA']} "
        f"| ALERT={tier_summary['ALERT']} | BLOCK={tier_summary['BLOCK']} "
        f"(Rule Escalated: {tier_summary['escalated']})"
    )

    if metrics["ato_idx"] is not None:
        ato_dec = decisions[metrics["ato_idx"]]
        tier_label = TIER_LABELS_EN.get(ato_dec["tier"], ato_dec["tier"])
        print("\n--- ATO DETECTION RESULTS ---")
        print(f"ATO Window Index        : {metrics['ato_idx']}")
        print(f"ATO Window Score        : {metrics['ato_score']:.4f}")
        print(f"ATO Anomaly Percentile  : {metrics['ato_percentile'] * 100:.1f}%")
        print(f"ATO RBA Decision        : {tier_label} (ML: {ato_dec['ml_tier']})")
        if ato_dec["triggered_rules"]:
            rules_en = [RULE_LABELS_EN.get(r, r) for r in ato_dec["triggered_rules"]]
            print(f"Triggered Rules         : {'; '.join(rules_en)}")
        print(f"ATO Rank                : {metrics['rank']} / {metrics['total_windows']}")
        print(f"Above Threshold?        : {'Yes' if metrics['detected'] else 'No'}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")
            print(f"PR-AUC                  : {metrics['pr_auc']:.4f}")
            print(f"F2 / F0.5 Score         : {metrics['f2_score']:.4f} / {metrics['f05_score']:.4f}")

        ato_reasons = metrics["explanations"][metrics["ato_idx"]]
        top_reasons_str = " · ".join(f"{r['feature']} ({r['share_pct']:.1f}%)" for r in ato_reasons[:3])
        print(f"Top Contributing (Top-3): {top_reasons_str}")
    else:
        print("No ATO label found in the test set.")

    plot_path = save_anomaly_plot(
        test_errors,
        metrics,
        plot_path=args.plot_path,
        show=not args.no_show,
        scoring_mode=eval_bundle["scoring_mode"],
    )
    print(f"\nPlot saved -> {plot_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Test-set anomaly evaluation and score plotting")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
