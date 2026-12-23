"""CLI command for adaptive supervised/unsupervised evaluation and anomaly score plotting."""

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
    parser.add_argument("--data-dir", type=str, default="artifacts/processed")
    parser.add_argument("--model-dir", type=str, default="artifacts/model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--scoring-mode", type=str, default="mse", choices=["mse", "mahalanobis"])
    parser.add_argument("--f-beta", type=float, default=2.0)
    parser.add_argument("--decision-mode", type=str, default="sigma", choices=["sigma", "percentile"])
    parser.add_argument("--no-rule-escalation", action="store_true")
    parser.add_argument("--plot-path", type=str, default="artifacts/anomaly_scores.png")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving a static matplotlib plot")
    parser.add_argument("--no-show", action="store_true")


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
    decisions = metrics["decisions"]
    tier_summary = metrics["tier_summary"]

    print(f"Scoring Mode            : {eval_bundle['scoring_mode'].upper()}")
    print(f"Evaluation Mode         : {'SUPERVISED' if metrics['supervised'] else 'UNSUPERVISED'}")
    thresh_label = (
        f"Threshold (Percentile, σ={args.sigma})"
        if args.decision_mode == "percentile"
        else f"Threshold (Mean+{args.sigma}*Std)"
    )
    print(f"{thresh_label:<24}: {metrics['threshold']:.4f}")
    if metrics["far"] is not None:
        print(f"False Alarm Rate (FAR)  : {metrics['far'] * 100:.2f}%")
    else:
        print(f"Flagged Rate            : {metrics['flagged_rate'] * 100:.2f}% ({metrics['flagged_count']}/{metrics['total_windows']})")
    print(
        f"Decision Summary        : ALLOW={tier_summary['ALLOW']} | MFA={tier_summary['MFA']} "
        f"| ALERT={tier_summary['ALERT']} | BLOCK={tier_summary['BLOCK']} "
        f"(Rule Escalated: {tier_summary['escalated']})"
    )

    if metrics["anomaly_idx"] is not None:
        anom_dec = decisions[metrics["anomaly_idx"]]
        tier_label = TIER_LABELS_EN.get(anom_dec["tier"], anom_dec["tier"])
        print("\n--- ANOMALY DETECTION RESULTS ---")
        print(f"Top Anomaly Window Idx  : {metrics['anomaly_idx']}")
        print(f"Top Anomaly Score       : {metrics['anomaly_score']:.4f}")
        print(f"Anomaly Percentile      : {metrics['anomaly_percentile'] * 100:.1f}%")
        print(f"Decision Tier           : {tier_label} (ML: {anom_dec['ml_tier']})")
        if anom_dec["triggered_rules"]:
            rules_en = [RULE_LABELS_EN.get(r, r) for r in anom_dec["triggered_rules"]]
            print(f"Triggered Rules         : {'; '.join(rules_en)}")
        print(f"Rank                    : {metrics['rank']} / {metrics['total_windows']}")
        print(f"Above Threshold?        : {'Yes' if metrics['detected'] else 'No'}")
        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")
            print(f"PR-AUC                  : {metrics['pr_auc']:.4f}")
            print(f"F2 / F0.5 Score         : {metrics['f2_score']:.4f} / {metrics['f05_score']:.4f}")
        reasons = metrics["explanations"][metrics["anomaly_idx"]]
        print("Top Contributing (Top-3): " + " · ".join(f"{r['feature']} ({r['share_pct']:.1f}%)" for r in reasons[:3]))
    else:
        print("\n--- TOP ANOMALOUS WINDOWS (UNSUPERVISED) ---")
        for row in metrics["top_anomalies"][:5]:
            print(
                f"Window #{row['window_idx']:4d} | score={row['score']:.4f} "
                f"| pct={row['percentile'] * 100:.1f}% | flagged={row['flagged']}"
            )

    if not args.no_plot and args.plot_path:
        plot_path = save_anomaly_plot(
            test_errors,
            metrics,
            plot_path=args.plot_path,
            show=not args.no_show,
            scoring_mode=eval_bundle["scoring_mode"],
        )
        print(f"\nPlot saved -> {plot_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Adaptive anomaly evaluation and score plotting")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
