"""Step 2: Generate and optionally bulk-index synthetic ECS 8.11 auth events for ELK demos."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import add_es_auth_args, build_es_client, resolve_connection  # noqa: E402


def generate_ecs_events(
    num_users: int = 3,
    events_per_user: int = 35,
    *,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    step_hours: float = 4.0,
) -> list[dict[str, Any]]:
    """Generate chronological ECS 8.11 auth events ending at UTC now by default."""
    if start_time is not None:
        base = start_time.astimezone(UTC) if start_time.tzinfo else start_time.replace(tzinfo=UTC)
    else:
        anchor = end_time if end_time is not None else datetime.now(UTC)
        anchor = anchor.astimezone(UTC) if anchor.tzinfo else anchor.replace(tzinfo=UTC)
        span = max(0, events_per_user - 1) * step_hours
        base = anchor - timedelta(hours=span)

    docs: list[dict[str, Any]] = []
    for u in range(num_users):
        uid = f"demo_user_{u:02d}"
        for i in range(events_per_user):
            ts = (base + timedelta(hours=step_hours * i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
            is_attack = i == events_per_user - 1
            src_ip = "185.220.101.4" if is_attack else f"10.0.{u}.{1 + (i % 5)}"
            docs.append(
                {
                    "@timestamp": ts,
                    "ecs": {"version": "8.11.0"},
                    "event": {
                        "id": f"{uid}-ev-{i}",
                        "kind": "event",
                        "category": ["authentication"],
                        "type": ["start"],
                        "action": "user_login",
                        "outcome": "failure" if is_attack else "success",
                    },
                    "user": {"id": uid, "name": uid},
                    "host": {"id": f"auth-gw-{u:02d}", "name": f"auth-gw-{u:02d}.local"},
                    "source": {
                        "ip": src_ip,
                        "geo": {
                            "location": {"lat": 55.7558, "lon": 37.6173}
                            if is_attack
                            else {"lat": 37.3382, "lon": -121.8863},
                            "country_iso_code": "RU" if is_attack else "US",
                            "region_name": "MOW" if is_attack else "CA",
                            "city_name": "Moscow" if is_attack else "San Jose",
                        },
                        "as": {"number": 99999 if is_attack else 7922},
                    },
                    "user_agent": {
                        "original": "python-requests/2.31" if is_attack else "Mozilla/5.0 Chrome/120.0",
                        "name": "python-requests" if is_attack else "Chrome 120",
                        "os": {"full": "Linux" if is_attack else "Windows 10"},
                        "device": {"name": "desktop"},
                    },
                    "related": {"user": [uid], "ip": [src_ip]},
                }
            )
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
    start_time: datetime | None = None,
    step_hours: float = 4.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    docs = generate_ecs_events(
        num_users=users,
        events_per_user=events_per_user,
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
        first_ts = docs[0]["@timestamp"] if docs else None
        last_ts = docs[-1]["@timestamp"] if docs else None
        print(
            f"Indexed {len(docs)} docs into {index} (op={op}, errors={errors}, "
            f"range={first_ts} .. {last_ts})"
        )
        if errors:
            first_err = next((i for i in resp.get("items", []) if "error" in i.get(op, {})), None)
            raise RuntimeError(f"Bulk seed had errors (first={first_err})")
        return {"index": index, "op": op, "count": len(docs), "first_ts": first_ts, "last_ts": last_ts}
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
        "--start-time",
        default=None,
        help="Optional ISO-8601 start timestamp (default: anchors the latest event to current UTC time)",
    )
    parser.add_argument("--step-hours", type=float, default=4.0, help="Hours between consecutive events per user")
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
        start_time=_parse_iso(args.start_time),
        step_hours=args.step_hours,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
