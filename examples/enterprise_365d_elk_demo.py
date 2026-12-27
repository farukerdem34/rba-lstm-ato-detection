"""Customer-ready 50-user x 365-day live ELK/Kibana demo script.

Generates a realistic one-year corporate authentication stream (41 normal users + 9 targeted
attack incidents across all 5 anomaly scenarios, strictly chronological per user), resets and
bulk-indexes the demo source index in chunks, drains the full stream through SIEMWorker into
Elasticsearch, and prints a concise customer demo cheat-sheet with Kibana links.

Usage:
    uv run python examples/enterprise_365d_elk_demo.py --env-file elastic/elastic-start-local/.env
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "deploy" / "scripts"
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _elk_common import (  # noqa: E402
    add_kibana_auth_args,
    build_es_client,
    kibana_links,
    resolve_connection,
)
from setup_elasticsearch import setup_elasticsearch  # noqa: E402
from setup_kibana import setup_kibana  # noqa: E402

from core.presets import ecs_auth_profile  # noqa: E402
from core.siem.adapters import AnomalyInjectorFactory  # noqa: E402
from core.siem.config import WorkerConfig  # noqa: E402
from core.siem.schema import EventRecord  # noqa: E402
from core.siem.worker import SIEMWorker  # noqa: E402

_CORPORATE_USERS: tuple[str, ...] = (
    "ayse.kaya",
    "mehmet.demir",
    "zeynep.arslan",
    "can.yilmaz",
    "elif.celik",
    "burak.sahin",
    "selin.ozturk",
    "emre.aydin",
    "deniz.yildiz",
    "mert.aksoy",
    "elena.rossi",
    "david.chen",
    "sarah.miller",
    "lucas.weber",
    "sofia.martinez",
    "james.wilson",
    "hannah.schmidt",
    "noah.anderson",
    "maya.patel",
    "daniel.kim",
    "kerem.koc",
    "defne.erdogan",
    "ozan.kurt",
    "melis.ozkan",
    "tarik.gunes",
    "irem.polat",
    "alp.karahan",
    "ceren.tekin",
    "kagan.dogan",
    "naz.aslan",
    "claire.dubois",
    "omar.hassan",
    "anna.kowalska",
    "thomas.brown",
    "priya.sharma",
    "marco.bianchi",
    "julia.novak",
    "liam.murphy",
    "chloe.martin",
    "ryan.taylor",
    "berk.sen",
    "seda.unal",
    "yusuf.avci",
    "lara.ozdemir",
    "eren.bayrak",
    "gamze.cetin",
    "tolga.akbas",
    "buse.erkan",
    "cihan.tas",
    "nil.erdem",
)

# 9 targeted incidents spread across months 3–12 (well past warmup_events=25)
_INCIDENT_PLAN: tuple[tuple[int, str, float], ...] = (
    (2, "impossible_travel", 0.24),       # zeynep.arslan — ~Month 3
    (7, "brute_force_burst", 0.34),       # emre.aydin — ~Month 4
    (11, "bot_legacy_ua", 0.44),          # david.chen — ~Month 5
    (16, "unseen_category_burst", 0.54),  # hannah.schmidt — ~Month 6.5
    (21, "cadence_shift", 0.63),          # defne.erdogan — ~Month 7.5
    (27, "impossible_travel", 0.72),      # ceren.tekin — ~Month 8.5
    (32, "brute_force_burst", 0.80),      # anna.kowalska — ~Month 9.5
    (38, "bot_legacy_ua", 0.88),          # chloe.martin — ~Month 10.5
    (44, "unseen_category_burst", 0.95),  # eren.bayrak — ~Month 11.5
)


def _is_auth_failure(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        meta = getattr(exc, "meta", None)
        status_code = getattr(meta, "status", None)
    if status_code == 401:
        return True
    es_mod = sys.modules.get("elasticsearch")
    auth_exc = getattr(es_mod, "AuthenticationException", None) if es_mod is not None else None
    return bool(auth_exc is not None and isinstance(exc, auth_exc))


def probe_and_fallback_auth(conn: Any) -> tuple[Any, bool]:
    """Return ``(effective_conn, fell_back_to_basic)``, falling back on ApiKey 401 when password exists."""
    if conn.api_key and conn.password:
        probe = build_es_client(conn)
        try:
            probe.info()
        except Exception as exc:
            if _is_auth_failure(exc):
                return replace(conn, api_key=None), True
            raise
        finally:
            probe.close()
    return conn, False


def _remove_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-shm", "-wal"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def _user_names(count: int) -> list[str]:
    names = list(_CORPORATE_USERS[:count])
    for idx in range(len(names), count):
        names.append(f"corp.user.{idx:02d}")
    return names


def generate_enterprise_365d_events(
    *,
    num_users: int = 50,
    days: int = 365,
    events_per_user: int = 365,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Generate a chronological 1-year enterprise ECS 8.11 auth stream.

    Returns ``(ecs_docs, incident_manifest, target_user_set)``.
    """
    from core.synthetic import _generate_heuristic_normal_rows

    profile = ecs_auth_profile()
    now_utc = datetime.now(UTC).replace(microsecond=0)
    start_anchor = now_utc - timedelta(days=days)
    users = _user_names(num_users)

    # Filter incident plan to fit requested num_users
    incidents_by_user: dict[int, tuple[str, float]] = {
        u_idx: (scenario, frac)
        for u_idx, scenario, frac in _INCIDENT_PLAN
        if u_idx < num_users
    }
    target_user_set = {users[u_idx] for u_idx in incidents_by_user}

    docs: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []

    for u_idx, uid in enumerate(users):
        rng = np.random.default_rng(seed + u_idx * 131)
        normal_rows = _generate_heuristic_normal_rows(
            profile,
            events_per_user,
            entity_id=uid,
            rng=rng,
            start_time=start_anchor,
        )

        # Spread normal events evenly across the full ``days`` span ending just before ``now_utc``
        # with realistic business-hour bias and small random jitter, strictly monotonic.
        span_sec = max(3600.0, float(days * 86_400))
        step_sec = span_sec / max(1, events_per_user)
        user_start_offset_sec = float(rng.uniform(0.0, min(step_sec * 0.5, 43_200.0)))
        user_records: list[EventRecord] = []
        last_ts: datetime | None = None
        for i, row in enumerate(normal_rows):
            jitter_sec = float(rng.uniform(-0.2 * step_sec, 0.2 * step_sec))
            raw_ts = start_anchor + timedelta(seconds=user_start_offset_sec + i * step_sec + jitter_sec)
            # Keep timestamps slightly below now so Kibana's "Last 1 year" includes every event
            if raw_ts > now_utc - timedelta(minutes=5):
                raw_ts = now_utc - timedelta(minutes=5)
            if last_ts is not None and raw_ts <= last_ts:
                raw_ts = last_ts + timedelta(seconds=60)
            row[profile.timestamp_col] = raw_ts
            last_ts = raw_ts
            user_records.append(EventRecord.from_row(row, profile, source="replay"))

        incident_event_ids: set[str] = set()
        incident_record_indices: list[int] = []
        incident_scenario: str | None = None

        if u_idx in incidents_by_user:
            scenario, frac = incidents_by_user[u_idx]
            incident_scenario = scenario
            insert_pos = max(40, min(len(user_records) - 5, int(len(user_records) * frac)))
            baseline_rec = user_records[insert_pos - 1]
            anom_records = AnomalyInjectorFactory.generate(
                scenario,
                profile=profile,
                entity_id=uid,
                last_timestamp=baseline_rec.timestamp,
                baseline_fields=baseline_rec.fields,
            )
            # Preserve injector timing (e.g. cadence_shift's +12h / 2s burst) while enforcing monotonicity
            max_ts = now_utc - timedelta(minutes=2)
            cur_ts = baseline_rec.timestamp
            if cur_ts.tzinfo is None:
                cur_ts = cur_ts.replace(tzinfo=UTC)
            adjusted_anom: list[EventRecord] = []
            for a_rec in anom_records:
                raw_a_ts = a_rec.timestamp if a_rec.timestamp.tzinfo is not None else a_rec.timestamp.replace(tzinfo=UTC)
                ts = raw_a_ts if raw_a_ts > cur_ts else cur_ts + timedelta(seconds=1)
                if ts > max_ts:
                    ts = max_ts if max_ts > cur_ts else cur_ts + timedelta(seconds=1)
                cur_ts = ts
                adjusted_anom.append(replace(a_rec, timestamp=ts, ecs=None))

            # Nudge any subsequent normal event that overlaps the attack burst
            after = user_records[insert_pos:]
            adjusted_after: list[EventRecord] = []
            for rec in after:
                ts = rec.timestamp if rec.timestamp.tzinfo is not None else rec.timestamp.replace(tzinfo=UTC)
                if ts <= cur_ts:
                    ts = cur_ts + timedelta(seconds=300)
                cur_ts = ts
                adjusted_after.append(replace(rec, timestamp=ts, ecs=None))

            incident_record_indices = list(range(insert_pos, insert_pos + len(adjusted_anom)))
            user_records = [*user_records[:insert_pos], *adjusted_anom, *adjusted_after]

        for i, rec in enumerate(user_records):
            ev_id = f"{uid}-365d-{i:04d}"
            if i in incident_record_indices:
                incident_event_ids.add(ev_id)
            shifted_rec = replace(rec, event_id=ev_id, ecs=None)
            doc = shifted_rec.to_ecs_document(profile=profile).to_dict()
            doc.setdefault("host", {"id": f"auth-gw-{u_idx % 6:02d}", "name": f"auth-gw-{u_idx % 6:02d}.corp.local"})
            docs.append(doc)

        if incident_scenario is not None and incident_record_indices:
            first_idx = incident_record_indices[0]
            manifest.append(
                {
                    "user": uid,
                    "scenario": incident_scenario,
                    "timestamp": user_records[first_idx].timestamp.isoformat().replace("+00:00", "Z"),
                    "event_ids": sorted(incident_event_ids),
                    "primary_event_id": f"{uid}-365d-{first_idx:04d}",
                }
            )

    docs.sort(key=lambda d: d["@timestamp"])
    return docs, manifest, target_user_set


def bulk_index_chunked(
    client: Any,
    index: str,
    docs: list[dict[str, Any]],
    *,
    chunk_size: int = 1000,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    total = len(docs)
    for start in range(0, total, chunk_size):
        chunk = docs[start : start + chunk_size]
        ops: list[dict[str, Any]] = []
        for d in chunk:
            ops.append({"index": {"_index": index, "_id": d["event"]["id"]}})
            ops.append(d)
        is_last = (start + chunk_size) >= total
        resp = client.bulk(operations=ops, refresh="wait_for" if is_last else False)
        if resp.get("errors"):
            first_err = next((i for i in resp.get("items", []) if "error" in i.get("index", {})), None)
            raise RuntimeError(f"Bulk indexing errors in chunk {start}..{start + len(chunk)}: {first_err}")
        done = min(total, start + chunk_size)
        if on_progress is not None:
            on_progress(done, total)
        elif done % max(chunk_size * 5, 1) == 0 or is_last:
            print(f"  Indexed {done:,}/{total:,} docs into {index}")


_bulk_index_chunked = bulk_index_chunked


def collect_demo_summary(
    client: Any,
    alert_index: str,
    manifest: list[dict[str, Any]],
    target_users: set[str],
    *,
    recent_alert_limit: int = 50,
) -> dict[str, Any]:
    """Query Elasticsearch for tier counts, normal-user FAR, injected incident results, and recent alerts."""
    client.indices.refresh(index=alert_index)

    agg_resp = client.search(
        index=alert_index,
        size=0,
        aggs={
            "tiers": {"terms": {"field": "event.code", "size": 10}},
            "normal_alerts": {
                "filter": {
                    "bool": {
                        "must": [{"term": {"event.kind": "alert"}}],
                        "must_not": [{"terms": {"user.name": sorted(target_users)}}],
                    }
                }
            },
            "normal_events": {
                "filter": {
                    "bool": {
                        "must_not": [{"terms": {"user.name": sorted(target_users)}}],
                    }
                }
            },
        },
    )
    aggs = agg_resp.get("aggregations", {})
    tier_counts = {b["key"]: b["doc_count"] for b in aggs.get("tiers", {}).get("buckets", [])}
    normal_alerts = int(aggs.get("normal_alerts", {}).get("doc_count", 0))
    normal_events = max(1, int(aggs.get("normal_events", {}).get("doc_count", 1)))
    normal_far = 100.0 * normal_alerts / normal_events

    incident_rows: list[dict[str, Any]] = []
    detected_count = 0
    tier_rank = {"ALLOW": 0, "MFA": 1, "ALERT": 2, "BLOCK": 3}
    for inc in manifest:
        resp = client.search(
            index=alert_index,
            size=len(inc["event_ids"]) + 5,
            query={"terms": {"event.id": inc["event_ids"]}},
        )
        hits = [h["_source"] for h in resp.get("hits", {}).get("hits", [])]
        best = max(
            hits,
            key=lambda s: (
                tier_rank.get(s.get("event", {}).get("code", "ALLOW"), 0),
                float(s.get("event", {}).get("risk_score", 0.0)),
            ),
            default=None,
        )
        best_tier = best.get("event", {}).get("code", "N/A") if best else "MISS"
        best_risk = float(best.get("event", {}).get("risk_score", 0.0)) if best else 0.0
        best_id = best.get("event", {}).get("id", inc["primary_event_id"]) if best else inc["primary_event_id"]
        best_idx = best.get("anomaly_engine", {}).get("event_index") if best else None
        if tier_rank.get(best_tier, 0) >= 2:
            detected_count += 1
        incident_rows.append(
            {
                "user": inc["user"],
                "scenario": inc["scenario"],
                "date": inc["timestamp"][:10],
                "tier": best_tier,
                "risk_score": best_risk,
                "event_id": best_id,
                "event_index": best_idx,
            }
        )

    recent_resp = client.search(
        index=alert_index,
        size=recent_alert_limit,
        query={"term": {"event.kind": "alert"}},
        sort=[{"@timestamp": {"order": "desc"}}],
    )
    recent_alerts: list[dict[str, Any]] = []
    for h in recent_resp.get("hits", {}).get("hits", []):
        src = h.get("_source", {})
        ev = src.get("event", {})
        ae = src.get("anomaly_engine", {})
        recent_alerts.append(
            {
                "user_id": src.get("user", {}).get("name", ""),
                "event_index": ae.get("event_index"),
                "tier": ev.get("code", ""),
                "risk_score": float(ev.get("risk_score", 0.0)),
                "scenario": ae.get("anomaly_scenario") or "ml_anomaly",
                "event_id": ev.get("id", ""),
            }
        )

    return {
        "tier_counts": tier_counts,
        "normal_alerts": normal_alerts,
        "normal_events": normal_events,
        "normal_far": normal_far,
        "incident_rows": incident_rows,
        "detected_count": detected_count,
        "recent_alerts": recent_alerts,
    }


def _summarize_results(
    client: Any,
    alert_index: str,
    manifest: list[dict[str, Any]],
    target_users: set[str],
    total_processed: int,
    elapsed_sec: float,
    kibana_url: str,
) -> None:
    summary = collect_demo_summary(client, alert_index, manifest, target_users)

    print("\n=== Customer Demo Summary (50 users x 365 days) ===")
    print(f"Processed events : {total_processed:,}")
    print(f"Elapsed wall time: {elapsed_sec:.1f}s ({total_processed / max(elapsed_sec, 1e-6):.1f} EPS)")
    print(f"Tier breakdown   : {summary['tier_counts']}")
    print(
        f"Normal-user FAR  : {summary['normal_alerts']:,}/{summary['normal_events']:,} "
        f"({summary['normal_far']:.2f}% ALERT/BLOCK)"
    )

    print("\n=== Injected Incident Detection Table ===")
    print(f"{'User':<18} {'Scenario':<22} {'Date':<12} {'Tier':<7} {'Risk':>6}  {'Primary Event ID'}")
    print("-" * 92)
    for row in summary["incident_rows"]:
        print(
            f"{row['user']:<18} {row['scenario']:<22} {row['date']:<12} "
            f"{row['tier']:<7} {row['risk_score']:>6.1f}  {row['event_id']}"
        )

    print(f"\nIncident detection rate: {summary['detected_count']}/{len(manifest)} (ALERT/BLOCK)")

    links = kibana_links(kibana_url)
    print("\n=== Kibana URLs (set time picker to 'Last 1 year') ===")
    for label, url in links.items():
        print(f"  {label:<16}: {url}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a customer-ready 50-user x 365-day enterprise ELK/Kibana demo"
    )
    add_kibana_auth_args(parser)
    parser.add_argument("--source-index", default="rba-lstm-demo-auth")
    parser.add_argument("--alert-index", default="rba-lstm-alerts")
    parser.add_argument("--state-db", default="artifacts/enterprise_365d_demo_state.db")
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--events-per-user", type=int, default=365)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bulk-chunk-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--keep-indices", action="store_true", help="Do not delete existing demo indices first")
    parser.add_argument("--skip-kibana", action="store_true", help="Skip Kibana object/rule import")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    default_env = _REPO_ROOT / "elastic" / "elastic-start-local" / ".env"
    if not getattr(args, "env_file", None) and default_env.exists():
        args.env_file = str(default_env)

    conn = resolve_connection(args)

    conn, fell_back = probe_and_fallback_auth(conn)
    if fell_back:
        print("Note: ES API key returned 401; falling back to Basic auth from .env.")

    print("=== [1/4] Provision Elasticsearch & Kibana ===")
    setup_elasticsearch(conn=conn)
    if not args.skip_kibana:
        setup_kibana(conn=conn)

    client = build_es_client(conn)
    try:
        if not args.keep_indices:
            for idx_name in (args.source_index, args.alert_index):
                client.indices.delete(index=idx_name, ignore_unavailable=True)
            print(f"Reset indices: {args.source_index}, {args.alert_index}")

        print(f"\n=== [2/4] Generate & Bulk-Index ({args.users} users x {args.days} days) ===")
        docs, manifest, target_users = generate_enterprise_365d_events(
            num_users=args.users,
            days=args.days,
            events_per_user=args.events_per_user,
            seed=args.seed,
        )
        print(
            f"Generated {len(docs):,} ECS events "
            f"({docs[0]['@timestamp'][:10]} .. {docs[-1]['@timestamp'][:10]}), "
            f"{len(manifest)} targeted attack incidents"
        )
        _bulk_index_chunked(client, args.source_index, docs, chunk_size=args.bulk_chunk_size)

        print(f"\n=== [3/4] Drain Full Stream via SIEMWorker -> {args.alert_index} ===")
        state_path = Path(args.state_db)
        _remove_sqlite_files(state_path)
        cfg = WorkerConfig.from_dict(
            {
                "elastic": {
                    "url": conn.es_url,
                    "api_key": conn.api_key,
                    "username": conn.username,
                    "password": conn.password,
                    "verify_certs": conn.verify_certs,
                    "source_index": args.source_index,
                    "alert_index": args.alert_index,
                    "batch_size": args.batch_size,
                    "min_alert_tier": "ALLOW",
                },
                "state": {"db_path": str(state_path)},
                "detector": {
                    "seq_len": 8,
                    "warmup_events": 25,
                    "hidden_dim": 16,
                    "num_layers": 1,
                    "rnn_type": "lstm",
                    "scoring_mode": "mse",
                    "enable_rule_escalation": True,
                    "adaptive_threshold": True,
                },
                "api": {"enabled": False},
            }
        )

        worker = SIEMWorker(cfg)
        t0 = time.monotonic()
        total_processed = 0
        total_emitted = 0
        batches = 0
        try:
            while True:
                res = worker.run_once()
                if res["processed"] == 0:
                    break
                total_processed += int(res["processed"])
                total_emitted += int(res["emitted"])
                batches += 1
                if batches % 5 == 0:
                    elapsed = time.monotonic() - t0
                    print(
                        f"  Batch {batches:>3}: processed={total_processed:>6,}/{len(docs):,} "
                        f"emitted={total_emitted:>6,} ({total_processed / max(elapsed, 1e-6):.1f} EPS)"
                    )
        finally:
            worker.shutdown()
        elapsed_sec = time.monotonic() - t0
        print(
            f"Finished scoring: processed={total_processed:,} emitted={total_emitted:,} "
            f"in {elapsed_sec:.1f}s ({total_processed / max(elapsed_sec, 1e-6):.1f} EPS)"
        )

        print("\n=== [4/4] Analyze & Print Customer Demo Cheat-Sheet ===")
        _summarize_results(
            client=client,
            alert_index=args.alert_index,
            manifest=manifest,
            target_users=target_users,
            total_processed=total_processed,
            elapsed_sec=elapsed_sec,
            kibana_url=conn.kibana_url,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
