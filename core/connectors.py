"""Pluggable lazy Polars data-source connectors (local CSV/Parquet/JSONL/globs & KaggleHub)."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import polars as pl

from core.schema import SourceSpec


def infer_file_format(path: str) -> str:
    """Infer tabular/log format ('csv', 'parquet', 'jsonl') from a file path or glob."""
    lower = path.lower()
    for suffix in (".gz", ".zst", ".bz2"):
        if lower.endswith(suffix):
            lower = lower[: -len(suffix)]
            break
    if lower.endswith((".parquet", ".pq")):
        return "parquet"
    if lower.endswith((".jsonl", ".ndjson", ".json")):
        return "jsonl"
    if lower.endswith((".csv", ".tsv")):
        return "csv"
    raise ValueError(
        f"Cannot infer file format from {path!r}. Supported extensions: .csv, .parquet, .jsonl, .ndjson."
    )


def _scan_path(path: str, fmt: str = "auto", *, infer_schema_length: int = 10000) -> pl.LazyFrame:
    resolved_fmt = infer_file_format(path) if fmt == "auto" else fmt
    if resolved_fmt == "parquet":
        return pl.scan_parquet(path)
    if resolved_fmt == "jsonl":
        return pl.scan_ndjson(path, infer_schema_length=infer_schema_length)
    if resolved_fmt == "csv":
        lower = path.lower()
        for suffix in (".gz", ".zst", ".bz2"):
            if lower.endswith(suffix):
                lower = lower[: -len(suffix)]
                break
        sep = "\t" if lower.endswith(".tsv") else ","
        return pl.scan_csv(path, separator=sep, infer_schema_length=infer_schema_length)
    raise ValueError(f"Unsupported format {resolved_fmt!r}.")


@runtime_checkable
class SourceConnector(Protocol):
    """Protocol for any lazy dataset source connector."""

    def resolve(self) -> pl.LazyFrame:
        """Return a lazy Polars scan over the source dataset."""
        ...

    def source_spec(self) -> SourceSpec:
        """Return the serializable SourceSpec for this connector."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return human-readable metadata about the source."""
        ...


class LocalFileConnector:
    """Lazy Polars connector for local CSV, Parquet, JSONL/NDJSON files or glob patterns."""

    def __init__(
        self,
        path: str,
        *,
        format: str = "auto",
        infer_schema_length: int = 10000,
    ) -> None:
        self.path = path
        self.format = format
        self.infer_schema_length = infer_schema_length

    def matched_paths(self) -> list[str]:
        if any(ch in self.path for ch in ("*", "?", "[")):
            matches = sorted(glob.glob(self.path, recursive=True))
            if not matches:
                raise FileNotFoundError(f"No files matched glob pattern: {self.path}")
            return matches
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Source file not found: {self.path}")
        if os.path.isdir(self.path):
            base = Path(self.path)
            candidates = sorted(
                str(p)
                for p in base.iterdir()
                if p.is_file() and p.suffix.lower() in {".parquet", ".pq", ".csv", ".jsonl", ".ndjson"}
            )
            if not candidates:
                raise FileNotFoundError(f"No supported data files found in directory: {self.path}")
            return candidates
        return [self.path]

    def resolve(self) -> pl.LazyFrame:
        paths = self.matched_paths()
        if len(paths) == 1:
            return _scan_path(paths[0], fmt=self.format, infer_schema_length=self.infer_schema_length)
        frames = [_scan_path(p, fmt=self.format, infer_schema_length=self.infer_schema_length) for p in paths]
        return pl.concat(frames, how="diagonal_relaxed")

    def source_spec(self) -> SourceSpec:
        return SourceSpec(kind="local", path=self.path, format=self.format)

    def describe(self) -> dict[str, Any]:
        paths = self.matched_paths()
        fmt = infer_file_format(paths[0]) if self.format == "auto" else self.format
        return {
            "kind": "local",
            "path": self.path,
            "format": fmt,
            "file_count": len(paths),
        }


class KaggleHubConnector:
    """Lazy Polars connector backed by kagglehub (with optional local fallback paths)."""

    def __init__(
        self,
        dataset: str,
        *,
        filename: str | None = None,
        format: str = "auto",
        local_fallbacks: tuple[str, ...] = (),
        infer_schema_length: int = 10000,
    ) -> None:
        self.dataset = dataset
        self.filename = filename
        self.format = format
        self.local_fallbacks = local_fallbacks
        self.infer_schema_length = infer_schema_length

    def resolve_local_path(self) -> str:
        for candidate in self.local_fallbacks:
            if os.path.isfile(candidate):
                return candidate
        if self.filename:
            for candidate in (os.path.join("rba-data", self.filename), self.filename):
                if os.path.isfile(candidate):
                    return candidate
        import kagglehub

        dataset_dir = kagglehub.dataset_download(self.dataset)
        if self.filename:
            target = os.path.join(dataset_dir, self.filename)
            if not os.path.isfile(target):
                raise FileNotFoundError(
                    f"Expected file {self.filename!r} not found in Kaggle dataset {self.dataset!r} ({dataset_dir})."
                )
            return target
        candidates = sorted(
            str(p)
            for p in Path(dataset_dir).rglob("*")
            if p.is_file() and p.suffix.lower() in {".parquet", ".pq", ".csv", ".jsonl", ".ndjson"}
        )
        if not candidates:
            raise FileNotFoundError(f"No supported data files found in Kaggle dataset {self.dataset!r}.")
        return candidates[0]

    def resolve(self) -> pl.LazyFrame:
        local_path = self.resolve_local_path()
        return _scan_path(local_path, fmt=self.format, infer_schema_length=self.infer_schema_length)

    def source_spec(self) -> SourceSpec:
        return SourceSpec(
            kind="kagglehub",
            dataset=self.dataset,
            filename=self.filename,
            format=self.format,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "kagglehub",
            "dataset": self.dataset,
            "filename": self.filename,
            "format": self.format,
        }


def connector_from_spec(spec: SourceSpec) -> SourceConnector:
    """Construct a SourceConnector from a serialized SourceSpec."""
    if spec.kind == "local":
        assert spec.path is not None
        return LocalFileConnector(spec.path, format=spec.format)
    if spec.kind == "kagglehub":
        assert spec.dataset is not None
        return KaggleHubConnector(spec.dataset, filename=spec.filename, format=spec.format)
    raise ValueError(f"Unsupported SourceSpec.kind: {spec.kind!r}")


def open_lazy_frame(source: str | SourceSpec | SourceConnector) -> pl.LazyFrame:
    """Open any path, SourceSpec, or SourceConnector as a Polars LazyFrame."""
    if isinstance(source, str):
        return LocalFileConnector(source).resolve()
    if isinstance(source, SourceSpec):
        return connector_from_spec(source).resolve()
    return source.resolve()
