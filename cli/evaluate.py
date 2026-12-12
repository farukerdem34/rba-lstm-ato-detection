"""CLI command for test-set anomaly evaluation and score plotting."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.decision import (
    DecisionConfig,
    build_feature_rows_from_scaled,
    decide_batch,
    summarize_decisions,
)
from core.evaluate import compute_test_errors, evaluate_predictions, save_anomaly_plot
from core.explain import explain_all_windows, load_scaler

_TIER_LABELS_EN: dict[str, str] = {
    "ALLOW": "ALLOW (Permit)",
    "MFA": "MFA (Step-up Auth)",
    "ALERT": "ALERT (Review)",
    "BLOCK": "BLOCK (Deny)",
}

_RULE_LABELS_EN: dict[str, str] = {
    "Kural: Kısa sürede ülke değişimi + yeni ASN ağı": "Rule: Fast country switch + new ASN network",
    "Kural: İmkansız seyahat + yeni ülke": "Rule: Impossible travel + new country",
    "Kural: Yüksek başarısız giriş oranı / brute-force sinyali": "Rule: High failed login rate / brute-force signal",
    "Kural: Eski işletim sistemi veya otomasyon UA + yeni ağ": "Rule: Legacy OS or automation UA + new network",
}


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
    test_errors = eval_bundle["test_errors"]
    val_errors = eval_bundle["val_errors"]
    y_test = eval_bundle["y_test"]

    metrics = evaluate_predictions(test_errors, val_errors, y_test, sigma=args.sigma, f_beta=args.f_beta)
    threshold = metrics["threshold"]

    scaler = load_scaler(args.data_dir)
    feature_rows = build_feature_rows_from_scaled(
        eval_bundle["test_last_inputs"],
        eval_bundle["meta"]["num_cols"],
        scaler=scaler,
    )
    decision_cfg = DecisionConfig.from_sigma(
        args.sigma,
        mode=args.decision_mode,
        enable_rule_escalation=not args.no_rule_escalation,
    )
    decisions = decide_batch(test_errors, val_errors, feature_rows=feature_rows, config=decision_cfg)
    tier_summary = summarize_decisions(decisions)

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
        tier_label = _TIER_LABELS_EN.get(ato_dec["tier"], ato_dec["tier"])
        print("\n--- ATO DETECTION RESULTS ---")
        print(f"ATO Window Index        : {metrics['ato_idx']}")
        print(f"ATO Window Score        : {metrics['ato_score']:.4f}")
        print(f"ATO Anomaly Percentile  : {metrics['ato_percentile'] * 100:.1f}%")
        print(f"ATO RBA Decision        : {tier_label} (ML: {ato_dec['ml_tier']})")
        if ato_dec["triggered_rules"]:
            rules_en = [_RULE_LABELS_EN.get(r, r) for r in ato_dec["triggered_rules"]]
            print(f"Triggered Rules         : {'; '.join(rules_en)}")
        print(f"ATO Rank                : {metrics['rank']} / {metrics['total_windows']}")
        print(f"Above Threshold?        : {'Yes' if metrics['detected'] else 'No'}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")
            print(f"PR-AUC                  : {metrics['pr_auc']:.4f}")
            print(f"F2 / F0.5 Score         : {metrics['f2_score']:.4f} / {metrics['f05_score']:.4f}")

        explanations = explain_all_windows(
            eval_bundle["test_last_sq_errors"],
            eval_bundle["meta"]["num_cols"],
            test_last_inputs=eval_bundle["test_last_inputs"],
            scaler=scaler,
            top_k=3,
        )
        ato_reasons = explanations[metrics["ato_idx"]]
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
