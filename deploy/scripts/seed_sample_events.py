"""Step 2: Generate and bulk-index ECS 8.11 auth events using core.synthetic & AnomalyInjectorFactory."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import add_es_auth_args, build_es_client, ensure_repo_on_path, resolve_connection  # noqa: E402


def _ensure_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _generate_normal_rows_with_core(
    profile: Any,
    num_rows: int,
    *,
    entity_id: str,
    seed: int,
    start_time: datetime,
) -> list[dict[str, Any]]:
    import numpy as np

    from core.synthetic import _generate_heuristic_normal_rows

    rng = np.random.default_rng(seed)
    return _generate_heuristic_normal_rows(
        profile,
        num_rows,
        entity_id=entity_id,
        rng=rng,
        start_time=start_time,
    )


def generate_ecs_events(
    num_users: int = 3,
    events_per_user: int = 35,
    *,
    scenario: str = "impossible_travel",
    seed: int = 42,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    step_hours: float | None = None,
) -> list[dict[str, Any]]:
    """Generate chronological ECS 8.11 auth events via shared core/ generators and serializers.

    By default, timestamps are shifted so the final event lands at current UTC time.
    Pass ``start_time`` for deterministic timestamps, or ``step_hours`` to override
    the inter-event spacing.
    """
    ensure_repo_on_path()
    from core.presets import ecs_auth_profile
    from core.siem.adapters import AnomalyInjectorFactory
    from core.siem.schema import EventRecord

    profile = ecs_auth_profile()
    base_start = _ensure_utc(start_time) if start_time is not None else datetime(2025, 1, 15, 9, 0, 0, tzinfo=UTC)
    target_end = _ensure_utc(end_time) if end_time is not None else datetime.now(UTC)

    docs: list[dict[str, Any]] = []
    for u in range(num_users):
        uid = f"demo_user_{u:02d}"
        user_seed = seed + u * 101

        probe_anom = AnomalyInjectorFactory.generate(
            scenario,
            profile=profile,
            entity_id=uid,
            last_timestamp=base_start,
        )
        n_anom = len(probe_anom)
        n_normal = max(1, events_per_user - n_anom)

        normal_rows = _generate_normal_rows_with_core(
            profile,
            n_normal,
            entity_id=uid,
            seed=user_seed,
            start_time=base_start,
        )

        # Normalize optional uniform step_hours when explicitly requested
        if step_hours is not None:
            for idx, row in enumerate(normal_rows):
                row[profile.timestamp_col] = base_start + timedelta(hours=step_hours * idx)

        normal_records = [EventRecord.from_row(row, profile, source="replay") for row in normal_rows]
        last_normal = normal_records[-1]
        anom_records = AnomalyInjectorFactory.generate(
            scenario,
            profile=profile,
            entity_id=uid,
            last_timestamp=last_normal.timestamp,
            baseline_fields=last_normal.fields,
        )
        if step_hours is not None:
            anom_records = [
                replace(ev, timestamp=last_normal.timestamp + timedelta(hours=step_hours * (idx + 1)))
                for idx, ev in enumerate(anom_records)
            ]

        user_records = [*normal_records, *anom_records][:events_per_user]
        first_ts = _ensure_utc(user_records[0].timestamp)
        last_ts = _ensure_utc(user_records[-1].timestamp)
        delta = (base_start - first_ts) if start_time is not None else (target_end - last_ts)

        for i, rec in enumerate(user_records):
            shifted_ts = _ensure_utc(rec.timestamp) + delta
            shifted_rec = replace(
                rec,
                event_id=f"{uid}-ev-{i}",
                timestamp=shifted_ts,
                ecs=None,  # rebuild ECS cleanly with shifted timestamp and event_id
            )
            doc = shifted_rec.to_ecs_document(profile=profile).to_dict()
            # Ensure host identity is populated so validate_required_siem_fields passes
            doc.setdefault("host", {"id": f"auth-gw-{u:02d}", "name": f"auth-gw-{u:02d}.local"})
            docs.append(doc)
    return docs


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def seed_sample_events(
    *,
    conn: Any,
    index: str = "rba-lstm-demo-auth",
    op_type: str = "auto",
    users: int = 3,
    events_per_user: int = 35,
    scenario: str = "impossible_travel",
    seed: int = 42,
    start_time: datetime | None = None,
    step_hours: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    docs = generate_ecs_events(
        num_users=users,
        events_per_user=events_per_user,
        scenario=scenario,
        seed=seed,
        start_time=start_time,
        step_hours=step_hours,
    )
    if dry_run:
        print(json.dumps(docs[:2], indent=2))
        return {"dry_run": True, "count": len(docs)}

    op = ("create" if index.startswith("logs-") else "index") if op_type == "auto" else op_type
    client = build_es_client(conn)
    try:
        ops: list[dict[str, Any]] = []
        for d in docs:
            ops.append({op: {"_index": index, "_id": d["event"]["id"]}})
            ops.append(d)
        resp = client.bulk(operations=ops, refresh="wait_for")
        errors = bool(resp.get("errors"))
        timestamps = [d["@timestamp"] for d in docs]
        first_ts = min(timestamps, key=_parse_iso) if timestamps else None
        last_ts = max(timestamps, key=_parse_iso) if timestamps else None
        print(
            f"Indexed {len(docs)} docs into {index} (op={op}, scenario={scenario}, errors={errors}, "
            f"range={first_ts} .. {last_ts})"
        )
        if errors:
            first_err = next((i for i in resp.get("items", []) if "error" in i.get(op, {})), None)
            raise RuntimeError(f"Bulk seed had errors (first={first_err})")
        return {
            "index": index,
            "op": op,
            "scenario": scenario,
            "count": len(docs),
            "first_ts": first_ts,
            "last_ts": last_ts,
        }
    finally:
        client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Seed synthetic ECS auth events into Elasticsearch")
    add_es_auth_args(parser)
    parser.add_argument("--index", default="rba-lstm-demo-auth")
    parser.add_argument(
        "--op-type",
        choices=("auto", "index", "create"),
        default="auto",
        help="Bulk action type ('auto' uses 'create' for logs-* data streams, 'index' otherwise)",
    )
    parser.add_argument("--users", type=int, default=3)
    parser.add_argument("--events-per-user", type=int, default=35)
    parser.add_argument(
        "--scenario",
        default="impossible_travel",
        help="Anomaly scenario from AnomalyInjectorFactory (e.g. impossible_travel, brute_force_burst, bot_legacy_ua)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible baseline generation")
    parser.add_argument(
        "--start-time",
        default=None,
        help="Optional ISO-8601 start timestamp (default: anchors the latest event to current UTC time)",
    )
    parser.add_argument(
        "--step-hours",
        type=float,
        default=None,
        help="Optional fixed hours between consecutive events per user (default: realistic lognormal cadence)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print first 2 docs as JSON and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    conn = resolve_connection(args)
    seed_sample_events(
        conn=conn,
        index=args.index,
        op_type=args.op_type,
        users=args.users,
        events_per_user=args.events_per_user,
        scenario=args.scenario,
        seed=args.seed,
        start_time=_parse_iso(args.start_time),
        step_hours=args.step_hours,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
