"""Step 1a: Verify an existing Elasticsearch cluster and provision ILM policy + strict ECS template."""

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
    DEPLOY_DIR,
    add_es_auth_args,
    build_es_client,
    ensure_repo_on_path,
    resolve_connection,
)

DEFAULT_ILM_FILE = DEPLOY_DIR / "elasticsearch" / "ilm-policy.json"
DEFAULT_TEMPLATE_FILE = DEPLOY_DIR / "elasticsearch" / "index-template.json"


def setup_elasticsearch(
    *,
    conn: Any,
    policy_name: str = "rba-lstm-alerts-policy",
    template_name: str = "rba-lstm-alerts-template",
    ilm_file: Path = DEFAULT_ILM_FILE,
    template_file: Path = DEFAULT_TEMPLATE_FILE,
    skip_ilm: bool = False,
    skip_template: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    ilm_body = json.loads(ilm_file.read_text(encoding="utf-8"))
    tmpl_body = json.loads(template_file.read_text(encoding="utf-8"))

    result: dict[str, Any] = {
        "es_url": conn.es_url,
        "policy_name": policy_name,
        "template_name": template_name,
        "index_patterns": tmpl_body.get("index_patterns", []),
        "dynamic": tmpl_body.get("template", {}).get("mappings", {}).get("dynamic"),
        "dry_run": dry_run,
    }
    if dry_run:
        print(
            f"[dry-run] Would connect to {conn.es_url}, check /_cluster/health, "
            f"provision ILM={not skip_ilm} ({policy_name}, phases={list(ilm_body.get('policy', {}).get('phases', {}))}) "
            f"and template={not skip_template} ({template_name}, patterns={result['index_patterns']})."
        )
        return result

    ensure_repo_on_path()
    from core.siem.elastic_sink import ElasticsearchAlertSink

    client = build_es_client(conn)
    try:
        info = client.info()
        health = client.cluster.health()
        version = info.get("version", {}).get("number", "unknown")
        cluster_name = health.get("cluster_name", "unknown")
        status = health.get("status", "unknown")
        nodes = health.get("number_of_nodes", "?")
        print(f"Elasticsearch OK: cluster={cluster_name} version={version} status={status} nodes={nodes}")
        result.update({"cluster_name": cluster_name, "version": version, "status": status, "nodes": nodes})

        sink = ElasticsearchAlertSink(client=client)
        if not skip_ilm:
            sink.ensure_ilm_policy(policy_name=policy_name, path=ilm_file)
            client.ilm.get_lifecycle(name=policy_name)
            print(f"Provisioned ILM policy: {policy_name}")
            result["ilm_provisioned"] = True

        if not skip_template:
            sink.ensure_index_template(template_name=template_name, path=template_file)
            client.indices.get_index_template(name=template_name)
            print(f"Provisioned index template: {template_name} (patterns={result['index_patterns']})")
            result["template_provisioned"] = True

            rollover_alias = tmpl_body.get("template", {}).get("settings", {}).get("index.lifecycle.rollover_alias")
            if rollover_alias:
                write_index = f"{rollover_alias}-000001"
                if not client.indices.exists_alias(name=rollover_alias) and not client.indices.exists(index=write_index):
                    client.indices.create(
                        index=write_index,
                        aliases={rollover_alias: {"is_write_index": True}},
                    )
                    print(f"Bootstrapped write index: {write_index} -> alias {rollover_alias} (is_write_index=true)")
                    result["write_index_bootstrapped"] = write_index
    finally:
        client.close()

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Elasticsearch (health check, ILM policy, ECS index template)")
    add_es_auth_args(parser)
    parser.add_argument("--policy-name", default="rba-lstm-alerts-policy")
    parser.add_argument("--template-name", default="rba-lstm-alerts-template")
    parser.add_argument("--ilm-file", type=Path, default=DEFAULT_ILM_FILE)
    parser.add_argument("--template-file", type=Path, default=DEFAULT_TEMPLATE_FILE)
    parser.add_argument("--skip-ilm", action="store_true")
    parser.add_argument("--skip-template", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate JSON artifacts and print planned actions")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    conn = resolve_connection(args)
    setup_elasticsearch(
        conn=conn,
        policy_name=args.policy_name,
        template_name=args.template_name,
        ilm_file=args.ilm_file,
        template_file=args.template_file,
        skip_ilm=args.skip_ilm,
        skip_template=args.skip_template,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
