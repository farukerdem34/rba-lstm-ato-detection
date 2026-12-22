"""Step 1b: Automate Kibana data view, Discover search, dashboard, and Security detection rule setup."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _elk_common import (  # noqa: E402
    DEPLOY_DIR,
    ELKConnection,
    add_kibana_auth_args,
    kibana_links,
    kibana_request,
    resolve_connection,
)

DEFAULT_DASHBOARD_FILE = DEPLOY_DIR / "kibana" / "dashboard.ndjson"
DEFAULT_RULE_FILE = DEPLOY_DIR / "kibana" / "detection-rule.json"


def _validate_ndjson(path: Path) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if "id" not in obj or "type" not in obj:
                raise ValueError(f"Invalid saved object in {path}: missing 'id' or 'type'")
            objects.append(obj)
    if not objects:
        raise ValueError(f"No saved objects found in {path}")
    return objects


def _find_existing_rule(conn: ELKConnection, rule_name: str) -> dict[str, Any] | None:
    safe_name = rule_name.replace('"', '\\"')
    query = urllib.parse.urlencode({"filter": f'alert.attributes.name:"{safe_name}"', "per_page": 20})
    status, payload = kibana_request(conn, "GET", f"/api/detection_engine/rules/_find?{query}")
    if status != 200 or not isinstance(payload, dict):
        return None
    for item in payload.get("data", []):
        if item.get("name") == rule_name:
            return item
    return None


def _upsert_detection_rule(conn: ELKConnection, rule_body: dict[str, Any], overwrite: bool = True) -> dict[str, Any]:
    rule_name = rule_body["name"]
    existing = _find_existing_rule(conn, rule_name)
    if existing is None:
        status, payload = kibana_request(conn, "POST", "/api/detection_engine/rules", json_body=rule_body)
        if status not in (200, 201):
            raise RuntimeError(f"Failed to create detection rule {rule_name!r} (HTTP {status}): {payload}")
        print(f"Created detection rule: {rule_name} (id={payload.get('id')})")
        return {"action": "created", "id": payload.get("id"), "name": rule_name}

    if not overwrite:
        print(f"Skipped existing detection rule: {rule_name} (id={existing.get('id')})")
        return {"action": "skipped", "id": existing.get("id"), "name": rule_name}

    update_body = dict(rule_body)
    if existing.get("id"):
        update_body["id"] = existing["id"]
    elif existing.get("rule_id"):
        update_body["rule_id"] = existing["rule_id"]
    status, payload = kibana_request(conn, "PUT", "/api/detection_engine/rules", json_body=update_body)
    if status != 200:
        raise RuntimeError(f"Failed to update detection rule {rule_name!r} (HTTP {status}): {payload}")
    print(f"Updated detection rule: {rule_name} (id={payload.get('id')})")
    return {"action": "updated", "id": payload.get("id"), "name": rule_name}


def setup_kibana(
    *,
    conn: ELKConnection,
    dashboard_file: Path = DEFAULT_DASHBOARD_FILE,
    rule_file: Path = DEFAULT_RULE_FILE,
    include_detection_rule: bool = True,
    overwrite: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    saved_objects = _validate_ndjson(dashboard_file)
    rule_body = json.loads(rule_file.read_text(encoding="utf-8")) if include_detection_rule else None
    links = kibana_links(conn.kibana_url)

    if dry_run:
        summary = [f"{o['type']}:{o['id']}" for o in saved_objects]
        rule_name = rule_body["name"] if rule_body else None
        print(
            f"[dry-run] Would connect to Kibana {conn.kibana_url}, import {summary} "
            f"(overwrite={overwrite}), and upsert detection rule={rule_name!r}."
        )
        return {"dry_run": True, "saved_objects": summary, "detection_rule": rule_name, "links": links}

    status, status_body = kibana_request(conn, "GET", "/api/status")
    if status != 200:
        raise RuntimeError(f"Kibana health check failed at {conn.kibana_url} (HTTP {status}): {status_body}")
    version = status_body.get("version", {}).get("number", "unknown") if isinstance(status_body, dict) else "unknown"
    print(f"Kibana OK: url={conn.kibana_url} version={version}")

    imp_status, imp_body = kibana_request(
        conn,
        "POST",
        f"/api/saved_objects/_import?overwrite={'true' if overwrite else 'false'}",
        multipart_file=("file", dashboard_file),
    )
    if imp_status != 200 or not isinstance(imp_body, dict) or not imp_body.get("success"):
        raise RuntimeError(f"Kibana saved objects import failed (HTTP {imp_status}): {imp_body}")
    print(f"Imported Kibana saved objects: successCount={imp_body.get('successCount')} ({dashboard_file.name})")

    rule_result: dict[str, Any] | None = None
    if include_detection_rule and rule_body is not None:
        rule_result = _upsert_detection_rule(conn, rule_body, overwrite=overwrite)

    print("Kibana links:")
    for label, url in links.items():
        print(f"  - {label}: {url}")

    return {
        "kibana_version": version,
        "imported": imp_body.get("successCount", 0),
        "detection_rule": rule_result,
        "links": links,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import Kibana data view, Discover search, dashboard, and Security detection rule"
    )
    add_kibana_auth_args(parser)
    parser.add_argument("--dashboard-file", type=Path, default=DEFAULT_DASHBOARD_FILE)
    parser.add_argument("--rule-file", type=Path, default=DEFAULT_RULE_FILE)
    parser.add_argument("--no-detection-rule", action="store_true", help="Skip Security detection rule upsert")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing saved objects or rules")
    parser.add_argument("--dry-run", action="store_true", help="Validate NDJSON/JSON artifacts without connecting")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    conn = resolve_connection(args)
    setup_kibana(
        conn=conn,
        dashboard_file=args.dashboard_file,
        rule_file=args.rule_file,
        include_detection_rule=not args.no_detection_rule,
        overwrite=not args.no_overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
