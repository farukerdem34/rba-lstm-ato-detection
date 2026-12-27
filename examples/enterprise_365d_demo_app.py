"""5-step Streamlit visual remote control for the 365-day enterprise ELK/Kibana demo.

Acts as a thin orchestrator reusing helpers from ``examples/enterprise_365d_elk_demo.py``,
``deploy/scripts/``, and ``core/siem/``. Does not modify or duplicate ``app/main.py``.

Usage:
    uv run streamlit run examples/enterprise_365d_demo_app.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "deploy" / "scripts"
_EXAMPLES_DIR = _REPO_ROOT / "examples"
for _p in (_REPO_ROOT, _SCRIPTS_DIR, _EXAMPLES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _elk_common import (  # noqa: E402
    ELKConnection,
    build_es_client,
    kibana_links,
    load_env_file,
)
from enterprise_365d_elk_demo import (  # noqa: E402
    _INCIDENT_PLAN,
    _remove_sqlite_files,
    _user_names,
    bulk_index_chunked,
    collect_demo_summary,
    generate_enterprise_365d_events,
    probe_and_fallback_auth,
)
from setup_elasticsearch import setup_elasticsearch  # noqa: E402
from setup_kibana import setup_kibana  # noqa: E402

from core.siem.config import WorkerConfig  # noqa: E402
from core.siem.manager import DetectorManager  # noqa: E402
from core.siem.state_store import SQLiteStateStore  # noqa: E402
from core.siem.worker import SIEMWorker  # noqa: E402

DEFAULT_ENV_FILE = _REPO_ROOT / "elastic" / "elastic-start-local" / ".env"
DEFAULT_STATE_DB = _REPO_ROOT / "artifacts" / "enterprise_365d_demo_state.db"


def _load_default_env() -> tuple[dict[str, str], str | None]:
    if DEFAULT_ENV_FILE.exists():
        try:
            return load_env_file(DEFAULT_ENV_FILE), None
        except (OSError, ValueError) as exc:
            return {}, f"Failed to read `{DEFAULT_ENV_FILE}`: {exc}"
    return {}, None


def apply_persisted_feedback(
    state_db: str | Path,
    user_id: str,
    event_index: int,
    tag: str,
) -> dict[str, Any]:
    """Submit analyst feedback against a persisted SQLiteStateStore via DetectorManager."""
    db_path = Path(state_db)
    if not db_path.exists():
        raise FileNotFoundError(f"State database not found: {db_path}")
    store = SQLiteStateStore(db_path)
    try:
        mgr = DetectorManager(state_store=store)
        return mgr.record_feedback(str(user_id), int(event_index), str(tag))
    finally:
        store.close()


def _make_connection(
    *,
    es_url: str,
    kibana_url: str,
    username: str,
    password: str,
    api_key: str,
    verify_certs: bool,
) -> ELKConnection:
    return ELKConnection(
        es_url=es_url.strip().rstrip("/"),
        kibana_url=kibana_url.strip().rstrip("/"),
        username=username.strip() or None,
        password=password or None,
        api_key=api_key.strip() or None,
        verify_certs=bool(verify_certs),
    )


def _init_session_state() -> None:
    env, env_error = _load_default_env()
    es_port = env.get("ES_LOCAL_PORT", "9200")
    kbn_port = env.get("KIBANA_LOCAL_PORT", "5601")
    defaults: dict[str, Any] = {
        "demo_es_url": env.get("RBA_LSTM_ES_URL") or env.get("ES_LOCAL_URL") or f"http://localhost:{es_port}",
        "demo_kibana_url": env.get("RBA_LSTM_KIBANA_URL") or f"http://localhost:{kbn_port}",
        "demo_username": env.get("RBA_LSTM_ES_USERNAME") or "elastic",
        "demo_password": env.get("RBA_LSTM_ES_PASSWORD") or env.get("ES_LOCAL_PASSWORD") or "",
        "demo_api_key": env.get("RBA_LSTM_ES_API_KEY") or env.get("ES_LOCAL_API_KEY") or "",
        "demo_verify_certs": True,
        "demo_env_detected": DEFAULT_ENV_FILE.exists() and env_error is None,
        "demo_env_error": env_error,
        "demo_conn": None,
        "demo_provision_status": None,
        "demo_auth_fallback": False,
        "demo_manifest": [],
        "demo_target_users": [],
        "demo_total_docs": 0,
        "demo_date_range": None,
        "demo_source_index": "rba-lstm-demo-auth",
        "demo_alert_index": "rba-lstm-alerts",
        "demo_state_db": str(DEFAULT_STATE_DB),
        "demo_detection_stats": None,
        "demo_summary": None,
        "demo_feedback_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


st.set_page_config(
    page_title="RBA-LSTM · 365-day enterprise ELK demo",
    page_icon=":material/security:",
    layout="wide",
)

_init_session_state()

st.title(":material/security: 365-day enterprise ELK & Kibana demo")
st.caption(
    "Visual remote control for provisioning Elasticsearch & Kibana, seeding a 1-year corporate login stream, "
    "running live SIEMWorker anomaly detection, and demonstrating interactive analyst feedback."
)

# ---------------------------------------------------------------------------
# Step 1 · ELK connection & provisioning
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/dns: Step 1 · ELK connection & provisioning")
    if st.session_state["demo_env_error"]:
        st.warning(st.session_state["demo_env_error"])
    elif st.session_state["demo_env_detected"]:
        st.caption(f"Auto-detected local credentials from `{DEFAULT_ENV_FILE.relative_to(_REPO_ROOT)}`.")

    c1, c2, c3 = st.columns(3)
    with c1:
        es_url = st.text_input("Elasticsearch URL", key="demo_es_url")
        username = st.text_input("Username", key="demo_username")
    with c2:
        kibana_url = st.text_input("Kibana URL", key="demo_kibana_url")
        password = st.text_input("Password", type="password", key="demo_password")
    with c3:
        api_key = st.text_input("API key (optional)", type="password", key="demo_api_key")
        verify_certs = st.checkbox("Verify TLS certificates", key="demo_verify_certs")

    if st.button(
        "Connect & provision ES + Kibana",
        key="demo_btn_provision",
        type="primary",
        icon=":material/cloud_done:",
        width="stretch",
    ):
        raw_conn = _make_connection(
            es_url=es_url,
            kibana_url=kibana_url,
            username=username,
            password=password,
            api_key=api_key,
            verify_certs=verify_certs,
        )
        try:
            with st.spinner("Connecting to Elasticsearch and provisioning Kibana assets..."):
                eff_conn, fell_back = probe_and_fallback_auth(raw_conn)
                es_res = setup_elasticsearch(conn=eff_conn)
                kbn_res = setup_kibana(conn=eff_conn)
            st.session_state["demo_conn"] = eff_conn
            st.session_state["demo_auth_fallback"] = fell_back
            st.session_state["demo_provision_status"] = {"es": es_res, "kibana": kbn_res}
        except Exception as exc:
            st.error(f"Provisioning failed: {exc}", title="Connection error")

    prov = st.session_state["demo_provision_status"]
    if prov is not None:
        es_info = prov["es"]
        kbn_info = prov["kibana"]
        if st.session_state["demo_auth_fallback"]:
            st.info("API key returned 401; automatically fell back to Basic authentication.")
        badges = [
            f"ES {es_info.get('version', 'ok')} ({es_info.get('status', 'ok')})",
            f"ILM: {es_info.get('policy_name', 'ok')}",
            f"Strict ECS template: {es_info.get('template_name', 'ok')}",
            f"Kibana {kbn_info.get('kibana_version', 'ok')}",
            f"Saved objects: {kbn_info.get('imported', 0)} (Data View + Dashboard)",
            f"Detection rule: {(kbn_info.get('detection_rule') or {}).get('action', 'ok')}",
        ]
        st.pills(
            "Provisioning status",
            options=badges,
            default=badges,
            disabled=True,
            selection_mode="multi",
            key="demo_provision_badges",
        )

# ---------------------------------------------------------------------------
# Step 2 · 365-day enterprise data generation & seeding
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/database: Step 2 · 365-day enterprise data generation & seeding")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        num_users = st.number_input("Users", min_value=5, max_value=200, value=50, step=5, key="demo_num_users")
    with c2:
        days = st.number_input("Days", min_value=7, max_value=730, value=365, step=30, key="demo_days")
    with c3:
        events_per_user = st.number_input(
            "Events per user", min_value=30, max_value=2000, value=365, step=50, key="demo_events_per_user"
        )
    with c4:
        seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1, key="demo_seed")

    sc1, sc2, sc3 = st.columns([2, 2, 2], vertical_alignment="bottom")
    with sc1:
        source_index = st.text_input("Source index", key="demo_source_index")
    with sc2:
        alert_index = st.text_input("Alert index", key="demo_alert_index")
    with sc3:
        reset_indices = st.checkbox("Reset existing demo indices first", value=True, key="demo_reset_indices")

    if st.button(
        "Generate & index events",
        key="demo_btn_seed",
        icon=":material/upload:",
        width="stretch",
    ):
        conn = st.session_state["demo_conn"] or _make_connection(
            es_url=es_url,
            kibana_url=kibana_url,
            username=username,
            password=password,
            api_key=api_key,
            verify_certs=verify_certs,
        )
        try:
            eff_conn, fell_back = probe_and_fallback_auth(conn)
            st.session_state["demo_conn"] = eff_conn
            st.session_state["demo_auth_fallback"] = fell_back

            with st.spinner("Generating chronological ECS 8.11 authentication stream..."):
                docs, manifest, target_users = generate_enterprise_365d_events(
                    num_users=int(num_users),
                    days=int(days),
                    events_per_user=int(events_per_user),
                    seed=int(seed),
                )

            prog = st.progress(0.0, text=f"Indexing 0/{len(docs):,} events into {source_index}...")
            client = build_es_client(eff_conn)
            try:
                if reset_indices:
                    for idx_name in (source_index, alert_index):
                        client.indices.delete(index=idx_name, ignore_unavailable=True)

                def _on_bulk_progress(done: int, total: int) -> None:
                    prog.progress(done / max(total, 1), text=f"Indexed {done:,}/{total:,} events into {source_index}")

                bulk_index_chunked(client, source_index, docs, chunk_size=1000, on_progress=_on_bulk_progress)
            finally:
                client.close()

            st.session_state["demo_manifest"] = manifest
            st.session_state["demo_target_users"] = sorted(target_users)
            st.session_state["demo_total_docs"] = len(docs)
            st.session_state["demo_date_range"] = (
                f"{docs[0]['@timestamp'][:10]} to {docs[-1]['@timestamp'][:10]}" if docs else "n/a"
            )
            st.session_state["demo_summary"] = None
            st.session_state["demo_detection_stats"] = None
            st.success(
                f"Indexed {len(docs):,} ECS events ({st.session_state['demo_date_range']}) "
                f"with {len(manifest)} targeted attack incidents.",
                title="Seeding complete",
            )
        except Exception as exc:
            st.error(f"Seeding failed: {exc}", title="Indexing error")

    users_preview = _user_names(int(num_users))
    plan_rows = (
        [
            {
                "User": m["user"],
                "Scenario": m["scenario"],
                "Date": m["timestamp"][:10],
                "Primary event ID": m["primary_event_id"],
            }
            for m in st.session_state["demo_manifest"]
        ]
        if st.session_state["demo_manifest"]
        else [
            {
                "User": users_preview[u_idx],
                "Scenario": scenario,
                "Position": f"{int(frac * 100)}%",
                "Primary event ID": "(generated on click)",
            }
            for u_idx, scenario, frac in _INCIDENT_PLAN
            if u_idx < len(users_preview)
        ]
    )
    if st.session_state["demo_date_range"]:
        st.caption(
            f"Seeded {st.session_state['demo_total_docs']:,} events spanning {st.session_state['demo_date_range']}."
        )
    st.dataframe(
        pd.DataFrame(plan_rows),
        width="stretch",
        hide_index=True,
        alt="Planned and injected corporate attack incidents across the 365-day stream",
    )

# ---------------------------------------------------------------------------
# Step 3 · Live streaming detection (SIEMWorker)
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/bolt: Step 3 · Live streaming detection (SIEMWorker)")
    bc1, bc2 = st.columns([2, 1])
    with bc1:
        state_db_str = st.text_input("SQLite state DB path", key="demo_state_db")
    with bc2:
        batch_size = st.number_input("Batch size", min_value=100, max_value=2000, value=500, step=100, key="demo_batch_size")

    if st.button(
        "Run 365-day detection",
        key="demo_btn_detect",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    ):
        conn = st.session_state["demo_conn"] or _make_connection(
            es_url=es_url,
            kibana_url=kibana_url,
            username=username,
            password=password,
            api_key=api_key,
            verify_certs=verify_certs,
        )
        try:
            eff_conn, fell_back = probe_and_fallback_auth(conn)
            st.session_state["demo_conn"] = eff_conn
            st.session_state["demo_auth_fallback"] = fell_back

            state_path = Path(state_db_str)
            _remove_sqlite_files(state_path)
            cfg = WorkerConfig.from_dict(
                {
                    "elastic": {
                        "url": eff_conn.es_url,
                        "api_key": eff_conn.api_key,
                        "username": eff_conn.username,
                        "password": eff_conn.password,
                        "verify_certs": eff_conn.verify_certs,
                        "source_index": source_index,
                        "alert_index": alert_index,
                        "batch_size": int(batch_size),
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

            expected_total = max(1, int(st.session_state["demo_total_docs"] or num_users * events_per_user))
            tier_counter: Counter[str] = Counter()
            prog = st.progress(0.0, text="Starting SIEMWorker...")
            metrics_slot = st.empty()

            worker = SIEMWorker(cfg)
            orig_emit = worker.sink.emit

            def _counting_emit(alert: Any) -> None:
                tier_counter[str(getattr(alert, "tier", "ALLOW"))] += 1
                orig_emit(alert)

            worker.sink.emit = _counting_emit
            t0 = time.monotonic()
            total_processed = 0
            try:
                while True:
                    res = worker.run_once()
                    if res["processed"] == 0:
                        break
                    total_processed += int(res["processed"])
                    elapsed = max(time.monotonic() - t0, 1e-6)
                    eps = total_processed / elapsed
                    prog.progress(
                        min(1.0, total_processed / expected_total),
                        text=f"Scored {total_processed:,}/{expected_total:,} events ({eps:.1f} EPS)",
                    )
                    with metrics_slot.container():
                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("EPS", f"{eps:.1f}")
                        m2.metric("ALLOW", f"{tier_counter['ALLOW']:,}")
                        m3.metric("MFA", f"{tier_counter['MFA']:,}")
                        m4.metric("ALERT", f"{tier_counter['ALERT']:,}")
                        m5.metric("BLOCK", f"{tier_counter['BLOCK']:,}")
            finally:
                worker.shutdown()

            elapsed_sec = max(time.monotonic() - t0, 1e-6)
            st.session_state["demo_detection_stats"] = {
                "total_processed": total_processed,
                "elapsed_sec": elapsed_sec,
                "eps": total_processed / elapsed_sec,
                "tiers": dict(tier_counter),
            }

            client = build_es_client(eff_conn)
            try:
                summary = collect_demo_summary(
                    client,
                    alert_index,
                    st.session_state["demo_manifest"],
                    set(st.session_state["demo_target_users"]),
                )
            finally:
                client.close()
            st.session_state["demo_summary"] = summary
            st.success(
                f"Finished scoring {total_processed:,} events in {elapsed_sec:.1f}s "
                f"({total_processed / elapsed_sec:.1f} EPS).",
                title="Detection complete",
            )
        except Exception as exc:
            st.error(f"Detection failed: {exc}", title="SIEMWorker error")

    det_stats = st.session_state["demo_detection_stats"]
    if det_stats is not None:
        tiers = det_stats["tiers"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Sustained EPS", f"{det_stats['eps']:.1f}")
        m2.metric("ALLOW", f"{tiers.get('ALLOW', 0):,}")
        m3.metric("MFA", f"{tiers.get('MFA', 0):,}")
        m4.metric("ALERT", f"{tiers.get('ALERT', 0):,}")
        m5.metric("BLOCK", f"{tiers.get('BLOCK', 0):,}")

# ---------------------------------------------------------------------------
# Step 4 · Executive summary & Kibana handoff
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/dashboard: Step 4 · Executive summary & Kibana handoff")
    summary = st.session_state["demo_summary"]
    det_stats = st.session_state["demo_detection_stats"]
    if summary is not None and det_stats is not None:
        manifest_len = len(st.session_state["demo_manifest"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total events", f"{det_stats['total_processed']:,}")
        k2.metric("Sustained EPS", f"{det_stats['eps']:.1f}")
        k3.metric("Incident detection rate", f"{summary['detected_count']}/{manifest_len}")
        k4.metric("Normal-user FAR", f"{summary['normal_far']:.2f}%")

        if summary["incident_rows"]:
            inc_df = pd.DataFrame(
                [
                    {
                        "User": r["user"],
                        "Scenario": r["scenario"],
                        "Date": r["date"],
                        "Tier": r["tier"],
                        "Risk score": round(float(r["risk_score"]), 1),
                        "Event ID": r["event_id"],
                    }
                    for r in summary["incident_rows"]
                ]
            )
            st.dataframe(
                inc_df,
                width="stretch",
                hide_index=True,
                alt="Detected tier and risk score for each injected attack incident",
            )
    else:
        st.caption("Run Step 3 to populate KPI cards and the 9-incident detection summary.")

    st.info("Set Kibana time picker to Last 1 year to view all 365 days of scored events.", title="Kibana tip")
    links = kibana_links(kibana_url)
    l1, l2, l3 = st.columns(3)
    with l1:
        st.link_button(
            "Open Kibana SOC overview",
            links["dashboard"],
            icon=":material/monitoring:",
            width="stretch",
        )
    with l2:
        st.link_button(
            "Open Kibana Discover",
            links["discover"],
            icon=":material/search:",
            width="stretch",
        )
    with l3:
        st.link_button(
            "Open Kibana Security rules",
            links["detection_rules"],
            icon=":material/gpp_maybe:",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Step 5 · Live analyst feedback loop
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(":material/rate_review: Step 5 · Live analyst feedback loop")
    st.caption(
        "Submit SOC analyst feedback directly against the persisted SQLite detector state and inspect "
        "before vs. after anomaly score, threshold, and model update action."
    )

    candidates: list[dict[str, Any]] = []
    if summary is not None:
        for row in summary.get("incident_rows", []):
            if row.get("event_index") is not None:
                candidates.append(
                    {
                        "label": f"{row['user']} · idx={row['event_index']} · {row['tier']} ({row['scenario']})",
                        "user_id": row["user"],
                        "event_index": int(row["event_index"]),
                    }
                )
        for row in summary.get("recent_alerts", []):
            if row.get("event_index") is not None:
                entry = {
                    "label": f"{row['user_id']} · idx={row['event_index']} · {row['tier']} ({row['scenario']})",
                    "user_id": row["user_id"],
                    "event_index": int(row["event_index"]),
                }
                if entry not in candidates:
                    candidates.append(entry)

    fb_options = [c["label"] for c in candidates] + ["Custom user_id / event_index"]
    selected_label = st.selectbox("Select scored event", options=fb_options, key="demo_fb_select")

    if selected_label == "Custom user_id / event_index":
        fc1, fc2 = st.columns(2)
        with fc1:
            fb_user = st.text_input("User ID", value="zeynep.arslan", key="demo_fb_custom_user")
        with fc2:
            fb_idx = int(
                st.number_input("Event index", min_value=0, max_value=100_000, value=87, step=1, key="demo_fb_custom_idx")
            )
    else:
        chosen = next(c for c in candidates if c["label"] == selected_label)
        fb_user = chosen["user_id"]
        fb_idx = chosen["event_index"]

    fb_tag = st.segmented_control(
        "Analyst feedback label",
        options=["false_positive", "false_negative", "default"],
        default="false_positive",
        key="demo_fb_tag",
    )

    if st.button(
        "Submit feedback to persisted detector",
        key="demo_btn_feedback",
        type="primary",
        icon=":material/send:",
        width="stretch",
    ):
        try:
            res = apply_persisted_feedback(
                st.session_state["demo_state_db"],
                fb_user,
                fb_idx,
                fb_tag or "default",
            )
            st.session_state["demo_feedback_result"] = res
            st.success(
                f"Applied '{res['tag']}' ({res['action']}) to {fb_user} event #{fb_idx}.",
                title="Feedback persisted",
            )
        except Exception as exc:
            st.error(f"Feedback failed: {exc}", title="Feedback error")

    fb_res = st.session_state["demo_feedback_result"]
    if fb_res is not None:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Action", fb_res["action"])
        r2.metric(
            "Anomaly score",
            f"{fb_res['score_after']:.4f}",
            delta=f"{fb_res['score_after'] - fb_res['score_before']:+.4f}",
        )
        r3.metric(
            "ALERT threshold",
            f"{fb_res['threshold_after']:.4f}",
            delta=f"{fb_res['threshold_after'] - fb_res['threshold_before']:+.4f}",
        )
        r4.metric("Score before", f"{fb_res['score_before']:.4f}")
