"""Shared connection, auth, env-file, and Kibana HTTP helpers for deploy/scripts."""

from __future__ import annotations

import argparse
import base64
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy"


def ensure_repo_on_path() -> None:
    """Ensure the repository root is importable when running scripts directly."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a .env file, reusing core.siem.live_session.parse_env_file."""
    ensure_repo_on_path()
    from core.siem.live_session import parse_env_file

    return parse_env_file(path)


@dataclass(frozen=True)
class ELKConnection:
    es_url: str = "http://localhost:9200"
    kibana_url: str = "http://localhost:5601"
    username: str | None = None
    password: str | None = None
    api_key: str | None = None
    verify_certs: bool = True

    def auth_header(self) -> str | None:
        if self.api_key:
            return f"ApiKey {self.api_key}"
        if self.password:
            user = self.username or "elastic"
            token = base64.b64encode(f"{user}:{self.password}".encode("utf-8")).decode("ascii")
            return f"Basic {token}"
        return None


def add_es_auth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional .env file with RBA_LSTM_ES_* or ES_LOCAL_* variables",
    )
    parser.add_argument(
        "--es-url",
        default=None,
        help="Elasticsearch URL (env: RBA_LSTM_ES_URL or ES_LOCAL_URL; default: http://localhost:9200)",
    )
    parser.add_argument(
        "--username",
        default=None,
        help="Elasticsearch/Kibana username (defaults to 'elastic' when a password is set)",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="Elasticsearch/Kibana password (env: RBA_LSTM_ES_PASSWORD or ES_LOCAL_PASSWORD)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Elasticsearch/Kibana API key (env: RBA_LSTM_ES_API_KEY or ES_LOCAL_API_KEY)",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate verification",
    )


def add_kibana_auth_args(parser: argparse.ArgumentParser) -> None:
    add_es_auth_args(parser)
    parser.add_argument(
        "--kibana-url",
        default=None,
        help="Kibana URL (env: RBA_LSTM_KIBANA_URL; default: http://localhost:5601)",
    )


def _lookup(cli_value: str | None, env_map: dict[str, str], *keys: str) -> str | None:
    if cli_value is not None and cli_value != "":
        return cli_value
    for k in keys:
        v = os.environ.get(k)
        if v:
            return v
    for k in keys:
        v = env_map.get(k)
        if v:
            return v
    return None


def resolve_connection(args: argparse.Namespace) -> ELKConnection:
    """Resolve ELK connection settings with precedence: CLI > os.environ > --env-file > defaults."""
    env_file = getattr(args, "env_file", None)
    env_map = load_env_file(env_file) if env_file else {}

    es_url = _lookup(getattr(args, "es_url", None), env_map, "RBA_LSTM_ES_URL", "ES_LOCAL_URL")
    if not es_url:
        es_port = _lookup(None, env_map, "ES_LOCAL_PORT")
        es_url = f"http://localhost:{es_port}" if es_port else "http://localhost:9200"

    kibana_url = _lookup(getattr(args, "kibana_url", None), env_map, "RBA_LSTM_KIBANA_URL")
    if not kibana_url:
        kibana_port = _lookup(None, env_map, "KIBANA_LOCAL_PORT")
        kibana_url = f"http://localhost:{kibana_port}" if kibana_port else "http://localhost:5601"

    cli_password = getattr(args, "password", None)
    cli_api_key = getattr(args, "api_key", None)
    if cli_password:
        warnings.warn(
            "Passing --password via CLI exposes secrets in process listings/shell history; "
            "prefer RBA_LSTM_ES_PASSWORD or --env-file.",
            UserWarning,
            stacklevel=2,
        )
    if cli_api_key:
        warnings.warn(
            "Passing --api-key via CLI exposes secrets in process listings/shell history; "
            "prefer RBA_LSTM_ES_API_KEY or --env-file.",
            UserWarning,
            stacklevel=2,
        )

    api_key = _lookup(cli_api_key, env_map, "RBA_LSTM_ES_API_KEY", "ES_LOCAL_API_KEY")
    password = _lookup(cli_password, env_map, "RBA_LSTM_ES_PASSWORD", "ES_LOCAL_PASSWORD")
    username = _lookup(getattr(args, "username", None), env_map, "RBA_LSTM_ES_USERNAME")
    if password and not username:
        username = "elastic"

    insecure = bool(getattr(args, "insecure", False))
    verify_env = _lookup(None, env_map, "RBA_LSTM_ES_VERIFY_CERTS")
    verify_certs = False if insecure else (verify_env.lower() not in ("0", "false", "no") if verify_env else True)
    if not verify_certs:
        warnings.warn(
            "TLS certificate verification is disabled (verify_certs=False); do not use in production.",
            UserWarning,
            stacklevel=2,
        )

    if api_key or password:
        for label, url in (("Elasticsearch", es_url), ("Kibana", kibana_url)):
            parsed = urllib.parse.urlparse(url)
            host = (parsed.hostname or "").lower()
            if parsed.scheme == "http" and host not in ("localhost", "127.0.0.1", "::1"):
                warnings.warn(
                    f"Sending credentials over plaintext HTTP to non-localhost {label} host {host!r}; use HTTPS.",
                    UserWarning,
                    stacklevel=2,
                )

    return ELKConnection(
        es_url=es_url.rstrip("/"),
        kibana_url=kibana_url.rstrip("/"),
        username=username,
        password=password,
        api_key=api_key,
        verify_certs=verify_certs,
    )


def build_es_client(conn: ELKConnection) -> Any:
    """Create a lazy-imported Elasticsearch client from an ELKConnection."""
    ensure_repo_on_path()
    from core.siem.config import ElasticConfig
    from core.siem.live_session import build_elasticsearch_client

    return build_elasticsearch_client(
        ElasticConfig(
            url=conn.es_url,
            api_key=conn.api_key,
            username=conn.username,
            password=conn.password,
            verify_certs=conn.verify_certs,
        )
    )


_EXTRA_MIME_TYPES = {
    ".ndjson": "application/x-ndjson",
}


def _encode_multipart_file(field_name: str, file_path: Path) -> tuple[bytes, str]:
    import mimetypes
    import uuid

    boundary = f"----RbaLstm{uuid.uuid4().hex}"
    content = file_path.read_bytes()
    file_content_type = (
        _EXTRA_MIME_TYPES.get(file_path.suffix.lower())
        or mimetypes.guess_type(file_path.name)[0]
        or "application/octet-stream"
    )
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
            f"Content-Type: {file_content_type}\r\n\r\n"
        ).encode("utf-8"),
        content,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def kibana_request(
    conn: ELKConnection,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    multipart_file: tuple[str, Path] | None = None,
    timeout: int = 30,
) -> tuple[int, Any]:
    """Perform a Kibana REST API request using stdlib urllib (zero extra deps)."""
    url = f"{conn.kibana_url}/{path.lstrip('/')}"
    headers: dict[str, str] = {"kbn-xsrf": "true", "Accept": "application/json"}
    auth = conn.auth_header()
    if auth:
        headers["Authorization"] = auth

    data: bytes | None = None
    if multipart_file is not None:
        field_name, file_path = multipart_file
        data, content_type = _encode_multipart_file(field_name, file_path)
        headers["Content-Type"] = content_type
    elif json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    ctx = None
    if url.startswith("https://") and not conn.verify_certs:
        ctx = ssl._create_unverified_context()

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def kibana_links(kibana_url: str) -> dict[str, str]:
    base = kibana_url.rstrip("/")
    return {
        "dashboard": f"{base}/app/dashboards#/view/rba-lstm-soc-overview",
        "discover": f"{base}/app/discover#/?_g=(filters:!(),refreshInterval:(pause:!t,value:0))&_a=(dataSource:(dataViewId:rba-lstm-alerts-dataview,type:dataView))",
        "data_views": f"{base}/app/management/kibana/dataViews",
        "detection_rules": f"{base}/app/security/rules",
    }
