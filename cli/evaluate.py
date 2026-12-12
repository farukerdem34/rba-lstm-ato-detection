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
from core.explain import explain_all_windows, format_explanation_summary, load_scaler


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=str, default="artifacts/processed", help="İşlenmiş tensör klasörü")
    parser.add_argument("--model-dir", type=str, default="artifacts/model", help="Eğitilmiş model klasörü")
    parser.add_argument("--batch-size", type=int, default=32, help="Değerlendirme batch boyutu")
    parser.add_argument("--sigma", type=float, default=3.0, help="Eşik için standart sapma katsayısı (mean + sigma * std)")
    parser.add_argument(
        "--scoring-mode",
        type=str,
        default="mse",
        choices=["mse", "mahalanobis"],
        help="Anomali skorlama modu (varsayılan: mse)",
    )
    parser.add_argument("--f-beta", type=float, default=2.0, help="Tamamlayıcı F-beta metriği için beta katsayısı")
    parser.add_argument(
        "--decision-mode",
        type=str,
        default="sigma",
        choices=["sigma", "percentile"],
        help="4 kademeli karar motoru eşik modu (varsayılan: sigma)",
    )
    parser.add_argument(
        "--no-rule-escalation",
        action="store_true",
        help="Deterministik RBA kural eskalasyonunu devre dışı bırak",
    )
    parser.add_argument("--plot-path", type=str, default="artifacts/anomaly_scores.png", help="Grafiğin kaydedileceği yol")
    parser.add_argument("--no-show", action="store_true", help="Grafik penceresini açmadan sadece diske kaydet")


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
    decision_cfg = DecisionConfig(
        mode=args.decision_mode,
        sigma_alert=args.sigma,
        enable_rule_escalation=not args.no_rule_escalation,
    )
    decisions = decide_batch(test_errors, val_errors, feature_rows=feature_rows, config=decision_cfg)
    tier_summary = summarize_decisions(decisions)

    print(f"Skorlama Modu            : {eval_bundle['scoring_mode'].upper()}")
    print(f"Belirlenen Anomali Eşiği (Mean + {args.sigma}*Std): {threshold:.4f}")
    print(f"Yanlış Alarm Oranı (FAR): %{metrics['far'] * 100:.2f}")
    print(
        f"RBA Karar Dağılımı      : ALLOW={tier_summary['ALLOW']} | MFA={tier_summary['MFA']} "
        f"| ALERT={tier_summary['ALERT']} | BLOCK={tier_summary['BLOCK']} "
        f"(Kural Eskalasyonu: {tier_summary['escalated']})"
    )

    if metrics["ato_idx"] is not None:
        ato_dec = decisions[metrics["ato_idx"]]
        print("\n--- ATO TESPİT SONUÇLARI ---")
        print(f"ATO Penceresi İndeksi   : {metrics['ato_idx']}")
        print(f"ATO Penceresi Skoru     : {metrics['ato_score']:.4f}")
        print(f"ATO Anomali Yüzdeliği   : %{metrics['ato_percentile'] * 100:.1f}")
        print(f"ATO RBA Kararı          : {ato_dec['tier_label']} (ML: {ato_dec['ml_tier']})")
        if ato_dec["triggered_rules"]:
            print(f"Tetiklenen Kurallar     : {'; '.join(ato_dec['triggered_rules'])}")
        print(f"ATO Sıralaması (Rank)   : {metrics['rank']} / {metrics['total_windows']}")
        print(f"Eşiği Geçti mi?         : {'Evet' if metrics['detected'] else 'Hayır'}")

        if metrics["roc_auc"] is not None:
            print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")
            print(f"PR-AUC                  : {metrics['pr_auc']:.4f}")
            print(f"F2 / F0.5 Skoru         : {metrics['f2_score']:.4f} / {metrics['f05_score']:.4f}")

        explanations = explain_all_windows(
            eval_bundle["test_last_sq_errors"],
            eval_bundle["meta"]["num_cols"],
            test_last_inputs=eval_bundle["test_last_inputs"],
            scaler=scaler,
            top_k=3,
        )
        ato_reasons = explanations[metrics["ato_idx"]]
        print(f"Başlıca Nedenler (Top-3): {format_explanation_summary(ato_reasons)}")
    else:
        print("Test setinde ATO etiketi bulunamadı.")

    plot_path = save_anomaly_plot(
        test_errors,
        metrics,
        plot_path=args.plot_path,
        show=not args.no_show,
        scoring_mode=eval_bundle["scoring_mode"],
    )
    print(f"\nGrafik kaydedildi -> {plot_path}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Test seti anomali değerlendirmesi ve görselleştirme")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
