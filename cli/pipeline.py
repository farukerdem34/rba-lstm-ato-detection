"""CLI command for the unified Adaptive PipelineManager (register, list, status, run)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pipeline import PipelineManager
from core.presets import list_presets


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="pipeline_action", required=True)

    p_reg = sub.add_parser("register", help="Register a dataset source or preset in the workspace")
    p_reg.add_argument("--source", type=str, default=None, help="Local file/glob path (CSV, Parquet, JSONL)")
    p_reg.add_argument("--preset", type=str, choices=list_presets(), default=None, help="Built-in preset")
    p_reg.add_argument("--profile-json", type=str, default=None, help="Existing profile.json to import")
    p_reg.add_argument("--dataset-id", type=str, default=None, help="Dataset workspace ID")
    p_reg.add_argument("--name", type=str, default=None, help="Human-readable dataset name")
    p_reg.add_argument("--timestamp-col", type=str, default=None)
    p_reg.add_argument("--entity-col", type=str, default=None)
    p_reg.add_argument("--label-col", type=str, default=None)
    p_reg.add_argument("--artifacts-root", type=str, default="artifacts")

    p_ds = sub.add_parser("datasets", help="List registered datasets")
    p_ds.add_argument("--artifacts-root", type=str, default="artifacts")

    p_ent = sub.add_parser("entities", help="List candidate entities in a registered dataset")
    p_ent.add_argument("--dataset-id", type=str, required=True)
    p_ent.add_argument("--min-events", type=int, default=20)
    p_ent.add_argument("--top-k", type=int, default=20)
    p_ent.add_argument("--require-positive-label", action="store_true")
    p_ent.add_argument("--artifacts-root", type=str, default="artifacts")

    p_stat = sub.add_parser("status", help="Inspect stage readiness and freshness for an entity")
    p_stat.add_argument("--dataset-id", type=str, required=True)
    p_stat.add_argument("--entity-id", type=str, default=None)
    p_stat.add_argument("--artifacts-root", type=str, default="artifacts")

    p_run = sub.add_parser("run", help="Run end-to-end adaptive pipeline for an entity")
    p_run.add_argument("--dataset-id", type=str, required=True)
    p_run.add_argument("--entity-id", type=str, default=None)
    p_run.add_argument(
        "--stages",
        nargs="+",
        choices=["extract", "preprocess", "train", "evaluate"],
        default=["extract", "preprocess", "train", "evaluate"],
    )
    p_run.add_argument("--autotune-preprocess", action="store_true")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--seq-len", type=int, default=None)
    p_run.add_argument("--test-buffer", type=int, default=None)
    p_run.add_argument("--epochs", type=int, default=30)
    p_run.add_argument("--hidden-dim", type=int, default=32)
    p_run.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    p_run.add_argument("--sigma", type=float, default=3.0)
    p_run.add_argument("--scoring-mode", choices=["mse", "mahalanobis"], default="mse")
    p_run.add_argument("--save-plot", action="store_true")
    p_run.add_argument("--artifacts-root", type=str, default="artifacts")


def run(args: argparse.Namespace) -> None:
    mgr = PipelineManager(root_dir=args.artifacts_root)
    act = args.pipeline_action

    if act == "register":
        from core.schema import DatasetProfile

        prof_obj = DatasetProfile.load(args.profile_json) if args.profile_json else None
        prof = mgr.register_dataset(
            args.source,
            profile=prof_obj,
            preset=args.preset,
            dataset_id=args.dataset_id,
            name=args.name,
            timestamp_col=args.timestamp_col,
            entity_col=args.entity_col,
            label_col=args.label_col,
        )
        print(
            f"Registered dataset '{prof.profile_id}' (hash={prof.schema_hash()}, "
            f"ts={prof.timestamp_col}, entity={prof.entity_col}, label={prof.label_col})"
        )
        return

    if act == "datasets":
        rows = mgr.list_datasets()
        if not rows:
            print("No registered datasets found.")
            return
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if act == "entities":
        df = mgr.list_entities(
            args.dataset_id,
            min_events=args.min_events,
            top_k=args.top_k,
            require_positive_label=args.require_positive_label,
        )
        print(df)
        return

    if act == "status":
        st = mgr.stage_status(args.dataset_id, args.entity_id)
        out = {k: v for k, v in st.items() if k != "workspace"}
        print(json.dumps(out, indent=2))
        return

    if act == "run":
        preprocess_kwargs: dict[str, int] = {}
        if args.seq_len is not None:
            preprocess_kwargs["seq_len"] = args.seq_len
        if args.test_buffer is not None:
            preprocess_kwargs["test_buffer"] = args.test_buffer
        res = mgr.run_pipeline(
            args.dataset_id,
            args.entity_id,
            stages=args.stages,
            autotune_preprocess=args.autotune_preprocess,
            force=args.force,
            preprocess_kwargs=preprocess_kwargs or None,
            train_kwargs={
                "epochs": args.epochs,
                "hidden_dim": args.hidden_dim,
                "rnn_type": args.rnn_type,
            },
            eval_kwargs={"sigma": args.sigma, "scoring_mode": args.scoring_mode},
            save_plot=args.save_plot,
        )
        summary = {
            "dataset_id": res["dataset_id"],
            "entity_id": res["entity_id"],
            "executed_stages": res["executed_stages"],
            "skipped_stages": res["skipped_stages"],
        }
        if "evaluate" in res:
            ev = res["evaluate"]
            summary["evaluation"] = {
                "supervised": ev["supervised"],
                "flagged_count": ev["flagged_count"],
                "total_windows": ev["total_windows"],
                "rank": ev["rank"],
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "far": ev["far"],
                "tier_summary": ev["tier_summary"],
            }
        print(json.dumps(summary, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Adaptive PipelineManager CLI")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
