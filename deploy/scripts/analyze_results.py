"""Step 4: Query rba-lstm-alerts and print a SOC-ready analysis summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import (  # noqa: E402
    add_kibana_auth_args,
    build_es_client,
    kibana_links,
    resolve_connection,
)

_TIERS = ("ALLOW", "MFA", "ALERT", "BLOCK")


def _format_reasons(top_reasons: list[Any]) -> str:
    if not top_reasons:
        return "-"
    parts: list[str] = []
    for item in top_reasons[:3]:
        if isinstance(item, dict):
            feat = item.get("feature", "?")
            pct = item.get("share_pct")
            parts.append(f"{feat} ({pct:.1f}%)" if isinstance(pct, (int, float)) else str(feat))
        else:
            parts.append(str(item))
    return ", ".join(parts)


def _extract_top_alert(hit: dict[str, Any]) -> dict[str, Any]:
    src = hit.get("_source", {})
    event = src.get("event", {})
    user = src.get("user", {})
    source = src.get("source", {})
    geo = source.get("geo", {})
    rule = src.get("rule", {})
    ae = src.get("anomaly_engine", {})
    return {
        "timestamp": src.get("@timestamp"),
        "event_id": event.get("id") or hit.get("_id"),
        "user_id": user.get("id") or user.get("name"),
        "tier": event.get("code"),
        "risk_score": event.get("risk_score"),
        "source_ip": source.get("ip"),
        "country": geo.get("country_iso_code"),
        "rules": rule.get("name") or [],
        "top_reasons": ae.get("top_reasons") or [],
    }


def analyze_results(
    *,
    conn: Any,
    alert_index: str = "rba-lstm-alerts",
    top_n: int = 10,
    as_json: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    links = kibana_links(conn.kibana_url)
    if dry_run:
        plan = {
            "dry_run": True,
            "es_url": conn.es_url,
            "alert_index": alert_index,
            "top_n": top_n,
            "kibana_links": links,
        }
        if as_json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"[dry-run] Would query {alert_index} at {conn.es_url} (top_n={top_n}).")
        return plan

    client = build_es_client(conn)
    try:
        client.indices.refresh(index=alert_index)
        agg_resp = client.search(
            index=alert_index,
            size=0,
            track_total_hits=True,
            aggs={
                "tiers": {"terms": {"field": "event.code", "size": 10}},
                "min_ts": {"min": {"field": "@timestamp"}},
                "max_ts": {"max": {"field": "@timestamp"}},
                "by_user": {
                    "terms": {"field": "user.id", "size": 50},
                    "aggs": {
                        "max_risk": {"max": {"field": "event.risk_score"}},
                        "high_risk": {
                            "filter": {"terms": {"event.code": ["ALERT", "BLOCK"]}},
                        },
                    },
                },
            },
        )
        total = int(agg_resp["hits"]["total"]["value"])
        aggs = agg_resp.get("aggregations", {})

        tier_counts = {t: 0 for t in _TIERS}
        for bucket in aggs.get("tiers", {}).get("buckets", []):
            key = str(bucket.get("key", ""))
            tier_counts[key] = int(bucket.get("doc_count", 0))

        users: list[dict[str, Any]] = []
        for bucket in aggs.get("by_user", {}).get("buckets", []):
            users.append(
                {
                    "user_id": bucket.get("key"),
                    "events": int(bucket.get("doc_count", 0)),
                    "alert_or_block": int(bucket.get("high_risk", {}).get("doc_count", 0)),
                    "max_risk_score": round(float(bucket.get("max_risk", {}).get("value") or 0.0), 2),
                }
            )
        users.sort(key=lambda u: (-u["alert_or_block"], -u["max_risk_score"], str(u["user_id"])))

        top_resp = client.search(
            index=alert_index,
            size=max(1, top_n),
            query={"terms": {"event.code": ["ALERT", "BLOCK"]}},
            sort=[{"event.risk_score": "desc"}, {"@timestamp": "desc"}],
        )
        top_alerts = [_extract_top_alert(h) for h in top_resp.get("hits", {}).get("hits", [])]

        report: dict[str, Any] = {
            "alert_index": alert_index,
            "total_alerts": total,
            "time_range": {
                "min": aggs.get("min_ts", {}).get("value_as_string"),
                "max": aggs.get("max_ts", {}).get("value_as_string"),
            },
            "tier_counts": tier_counts,
            "users": users,
            "top_alerts": top_alerts,
            "kibana_links": links,
        }
    finally:
        client.close()

    if as_json:
        print(json.dumps(report, indent=2))
        return report

    print(f"\n=== rba_lstm Alert Analysis ({alert_index}) ===")
    print(f"Total records : {total}")
    print(f"Time range    : {report['time_range']['min']}  ->  {report['time_range']['max']}")
    print("\nTier Distribution:")
    for tier in _TIERS:
        cnt = tier_counts.get(tier, 0)
        pct = (100.0 * cnt / total) if total else 0.0
        print(f"  {tier:<6} {cnt:>6}  ({pct:5.1f}%)")

    if users:
        print("\nPer-User Summary:")
        print(f"  {'USER':<18} {'EVENTS':>6} {'ALERT/BLOCK':>12} {'MAX RISK':>10}")
        for u in users:
            print(f"  {str(u['user_id']):<18} {u['events']:>6} {u['alert_or_block']:>12} {u['max_risk_score']:>10.1f}")

    if top_alerts:
        print(f"\nTop {len(top_alerts)} ALERT/BLOCK Events:")
        for a in top_alerts:
            reasons = _format_reasons(a["top_reasons"])
            rules = ", ".join(a["rules"]) if isinstance(a["rules"], list) else (a["rules"] or "-")
            print(
                f"  [{a['tier']}] risk={a['risk_score']}  user={a['user_id']}  "
                f"ip={a['source_ip']} ({a['country'] or '?'})  ts={a['timestamp']}"
            )
            print(f"         rules={rules} | top_reasons={reasons}")
    else:
        print("\nNo ALERT/BLOCK events found in this index.")

    print("\nKibana Links:")
    for label, url in links.items():
        print(f"  - {label}: {url}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze rba_lstm alerts stored in Elasticsearch")
    add_kibana_auth_args(parser)
    parser.add_argument("--alert-index", default="rba-lstm-alerts")
    parser.add_argument("--top", type=int, default=10, help="Number of top ALERT/BLOCK events to show")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    parser.add_argument("--dry-run", action="store_true", help="Print query plan without connecting")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    conn = resolve_connection(args)
    analyze_results(
        conn=conn,
        alert_index=args.alert_index,
        top_n=args.top,
        as_json=args.json,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
