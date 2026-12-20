"""Generate and optionally bulk-index synthetic ECS 8.11 auth events for local ES demo."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta


def generate_ecs_events(num_users: int = 3, events_per_user: int = 35) -> list[dict]:
    base = datetime(2025, 1, 1, 8, 0, 0, tzinfo=UTC)
    docs: list[dict] = []
    for u in range(num_users):
        uid = f"demo_user_{u:02d}"
        for i in range(events_per_user):
            ts = (base + timedelta(hours=4 * i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic ECS auth events into Elasticsearch")
    parser.add_argument("--es-url", default="http://localhost:9200")
    parser.add_argument("--index", default="logs-auth-default")
    parser.add_argument("--users", type=int, default=3)
    parser.add_argument("--events-per-user", type=int, default=35)
    parser.add_argument("--dry-run", action="store_true", help="Print first 2 docs as JSON and exit")
    args = parser.parse_args()

    docs = generate_ecs_events(num_users=args.users, events_per_user=args.events_per_user)
    if args.dry_run:
        print(json.dumps(docs[:2], indent=2))
        return

    from elasticsearch import Elasticsearch  # lazy

    client = Elasticsearch(args.es_url)
    ops: list[dict] = []
    for d in docs:
        ops.append({"index": {"_index": args.index, "_id": d["event"]["id"]}})
        ops.append(d)
    resp = client.bulk(operations=ops, refresh="wait_for")
    print(f"Indexed {len(docs)} docs into {args.index} (errors={resp.get('errors')})")


if __name__ == "__main__":
    main()
