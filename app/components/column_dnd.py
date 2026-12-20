"""CCv2 HTML5 drag-and-drop column & dtype selector board."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import streamlit as st

from core.schema import VALID_COLUMN_DTYPES, ColumnSpec, DatasetProfile

SINGLE_SLOT_DTYPES: tuple[str, ...] = ("timestamp", "entity", "label")
MULTI_SLOT_DTYPES: tuple[str, ...] = ("numeric", "categorical", "binary", "ignore")
ALL_BUCKET_DTYPES: tuple[str, ...] = (*SINGLE_SLOT_DTYPES, *MULTI_SLOT_DTYPES)


def apply_column_dtype_assignments(
    profile: DatasetProfile,
    assignments: dict[str, str],
) -> DatasetProfile:
    """Apply ``{column_name: dtype}`` assignments onto a ``DatasetProfile``.

    Enforces:
    - Single-slot roles (``timestamp``, ``entity``, ``label``): assigning a new
      column to one of these demotes any previous holder not reassigned to
      ``ignore``.
    - Leakage safety: columns with ``role == 'attack_ip'`` always stay
      ``ignore``.
    - Clean exclusion: columns placed in ``ignore`` (except ``attack_ip``) have
      their semantic role cleared to ``'none'`` and feature flags reset.
    - Sensible defaults: moving a column from ``ignore`` to ``categorical``
      enables ``embed=True`` and ``track_novelty=True`` if no categorical flags
      are currently set.
    - Valid timestamp column: if no column ends up with ``dtype == 'timestamp'``,
      ``profile.timestamp_col`` is preserved as the timestamp column.
    """
    orig_by_name: dict[str, ColumnSpec] = {c.name: c for c in profile.columns}

    # Resolve target dtype for every column, respecting attack_ip leakage guard.
    target_dtype: dict[str, str] = {}
    for col in profile.columns:
        if col.role == "attack_ip":
            target_dtype[col.name] = "ignore"
            continue
        raw = assignments.get(col.name, col.dtype)
        dtype = str(raw) if str(raw) in VALID_COLUMN_DTYPES else col.dtype
        target_dtype[col.name] = dtype

    # Enforce single-slot uniqueness for timestamp, entity, label.
    for slot in SINGLE_SLOT_DTYPES:
        holders = [c.name for c in profile.columns if target_dtype[c.name] == slot]
        if len(holders) <= 1:
            continue
        # Prefer the column that was newly assigned into this slot (different from original).
        newly_assigned = [n for n in holders if orig_by_name[n].dtype != slot]
        winner = newly_assigned[-1] if newly_assigned else holders[0]
        for n in holders:
            if n != winner:
                target_dtype[n] = "ignore"

    # Guarantee a valid timestamp column.
    ts_holders = [c.name for c in profile.columns if target_dtype[c.name] == "timestamp"]
    if ts_holders:
        ts_col = ts_holders[0]
    else:
        ts_col = profile.timestamp_col
        if ts_col in target_dtype and orig_by_name[ts_col].role != "attack_ip":
            target_dtype[ts_col] = "timestamp"

    ent_col: str | None = None
    lbl_col: str | None = None
    rebuilt_cols: list[ColumnSpec] = []

    for col in profile.columns:
        new_dtype = target_dtype[col.name]
        if new_dtype == "entity":
            ent_col = col.name
        elif new_dtype == "label":
            lbl_col = col.name

        if col.role == "attack_ip":
            rebuilt_cols.append(
                replace(
                    col,
                    dtype="ignore",
                    embed=False,
                    track_novelty=False,
                    track_change=False,
                    distinct_24h=False,
                    log_scale=False,
                )
            )
            continue

        if new_dtype == "ignore":
            rebuilt_cols.append(
                replace(
                    col,
                    dtype="ignore",
                    role="none",
                    embed=False,
                    track_novelty=False,
                    track_change=False,
                    distinct_24h=False,
                    log_scale=False,
                )
            )
            continue

        if new_dtype == "categorical" and col.dtype == "ignore":
            has_cat_flag = col.embed or col.track_novelty or col.track_change or col.distinct_24h
            rebuilt_cols.append(
                replace(
                    col,
                    dtype="categorical",
                    embed=True if not has_cat_flag else col.embed,
                    track_novelty=True if not has_cat_flag else col.track_novelty,
                )
            )
            continue

        if new_dtype == "numeric" and col.dtype != "numeric":
            rebuilt_cols.append(
                replace(
                    col,
                    dtype="numeric",
                    embed=False,
                    track_novelty=False,
                    track_change=False,
                    distinct_24h=False,
                )
            )
            continue

        if new_dtype in ("timestamp", "entity", "label", "binary") and col.dtype != new_dtype:
            rebuilt_cols.append(
                replace(
                    col,
                    dtype=new_dtype,
                    embed=False,
                    track_novelty=False,
                    track_change=False,
                    distinct_24h=False,
                    log_scale=False,
                )
            )
            continue

        rebuilt_cols.append(replace(col, dtype=new_dtype))

    return replace(
        profile,
        timestamp_col=ts_col,
        entity_col=ent_col,
        label_col=lbl_col,
        columns=tuple(rebuilt_cols),
    )


def build_dnd_board_payload(
    profile: DatasetProfile,
    labels: dict[str, Any],
    assignments: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable payload for the CCv2 drag-and-drop column board."""
    active_assignments: dict[str, str] = {}
    columns_payload: list[dict[str, Any]] = []
    for col in profile.columns:
        locked = col.role == "attack_ip"
        dtype = (
            "ignore"
            if locked
            else (
                str(assignments[col.name])
                if assignments and col.name in assignments and str(assignments[col.name]) in VALID_COLUMN_DTYPES
                else col.dtype
            )
        )
        active_assignments[col.name] = dtype

        flags: list[str] = []
        if col.embed:
            flags.append("embed")
        if col.track_novelty:
            flags.append("novelty")
        if col.track_change:
            flags.append("change")
        if col.distinct_24h:
            flags.append("24h")
        if col.log_scale:
            flags.append("log1p")

        columns_payload.append(
            {
                "name": col.name,
                "dtype": dtype,
                "role": col.role,
                "flags": flags,
                "locked": locked,
            }
        )

    return {
        "columns": columns_payload,
        "assignments": active_assignments,
        "labels": labels,
        "single_slot": list(SINGLE_SLOT_DTYPES),
        "multi_slot": list(MULTI_SLOT_DTYPES),
    }


_DND_HTML = """
<div class="dnd-root" role="region" aria-label="Column data type assignment board">
  <div class="dnd-hint" id="dnd-hint"></div>
  <div class="dnd-row dnd-row-special" id="dnd-row-special"></div>
  <div class="dnd-row dnd-row-features" id="dnd-row-features"></div>
</div>
"""

_DND_CSS = """
:host {
  display: block;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  color: var(--st-text-color, #1e293b);
}
.dnd-root {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}
.dnd-hint {
  font-size: 0.82rem;
  opacity: 0.82;
  margin-bottom: 0.1rem;
}
.dnd-row {
  display: grid;
  gap: 0.7rem;
}
.dnd-row-special {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
.dnd-row-features {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
@media (max-width: 900px) {
  .dnd-row-special,
  .dnd-row-features {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (max-width: 560px) {
  .dnd-row-special,
  .dnd-row-features {
    grid-template-columns: 1fr;
  }
}
.dnd-bucket {
  background: var(--st-secondary-background-color, #f1f5f9);
  border: 1.5px dashed var(--st-border-color, rgba(128, 128, 128, 0.35));
  border-radius: 10px;
  padding: 0.65rem;
  min-height: 112px;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
  transition: border-color 120ms ease, background-color 120ms ease, box-shadow 120ms ease;
}
.dnd-bucket.dnd-bucket-ignore {
  opacity: 0.92;
}
.dnd-bucket.dnd-drag-over {
  border-color: var(--st-primary-color, #2563eb);
  border-style: solid;
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--st-primary-color, #2563eb) 28%, transparent);
}
.dnd-bucket-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
}
.dnd-bucket-title {
  font-size: 0.84rem;
  font-weight: 600;
  line-height: 1.2;
}
.dnd-bucket-count {
  font-size: 0.72rem;
  font-weight: 600;
  padding: 0.1rem 0.45rem;
  border-radius: 999px;
  background: color-mix(in srgb, var(--st-primary-color, #2563eb) 14%, transparent);
  color: var(--st-text-color, #1e293b);
}
.dnd-bucket-desc {
  font-size: 0.73rem;
  opacity: 0.76;
  line-height: 1.25;
}
.dnd-cards {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  min-height: 36px;
}
.dnd-empty {
  font-size: 0.74rem;
  opacity: 0.55;
  padding: 0.45rem 0.25rem;
  text-align: center;
}
.dnd-card {
  background: var(--st-background-color, #ffffff);
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.3));
  border-radius: 8px;
  padding: 0.42rem 0.5rem;
  display: flex;
  flex-direction: column;
  gap: 0.28rem;
  cursor: grab;
  user-select: none;
  transition: transform 90ms ease, box-shadow 90ms ease, border-color 90ms ease;
}
.dnd-card:hover:not(.dnd-card-locked) {
  border-color: var(--st-primary-color, #2563eb);
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
}
.dnd-card.dnd-dragging {
  opacity: 0.55;
  transform: scale(0.98);
}
.dnd-card.dnd-card-locked {
  cursor: not-allowed;
  opacity: 0.78;
  border-style: dashed;
}
.dnd-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.35rem;
}
.dnd-card-name {
  font-size: 0.8rem;
  font-weight: 600;
  word-break: break-word;
}
.dnd-card-grip {
  font-size: 0.78rem;
  opacity: 0.5;
  flex-shrink: 0;
}
.dnd-card-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.22rem;
}
.dnd-chip {
  font-size: 0.66rem;
  padding: 0.06rem 0.34rem;
  border-radius: 5px;
  background: color-mix(in srgb, var(--st-text-color, #1e293b) 10%, transparent);
  color: var(--st-text-color, #1e293b);
}
.dnd-chip-role {
  background: color-mix(in srgb, var(--st-primary-color, #2563eb) 16%, transparent);
}
.dnd-chip-lock {
  background: color-mix(in srgb, #dc2626 16%, transparent);
}
.dnd-move-select {
  width: 100%;
  font-family: inherit;
  font-size: 0.72rem;
  padding: 0.16rem 0.28rem;
  border-radius: 6px;
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.35));
  background: var(--st-secondary-background-color, #f1f5f9);
  color: var(--st-text-color, #1e293b);
}
.dnd-move-select:focus-visible {
  outline: 2px solid var(--st-primary-color, #2563eb);
  outline-offset: 1px;
}
"""

_DND_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  if (!data || !parentElement) return;

  const hintEl = parentElement.querySelector("#dnd-hint");
  const specialRow = parentElement.querySelector("#dnd-row-special");
  const featureRow = parentElement.querySelector("#dnd-row-features");
  if (!hintEl || !specialRow || !featureRow) return;

  const columns = Array.isArray(data.columns) ? data.columns : [];
  const labels = data.labels || {};
  const bucketLabels = labels.buckets || {};
  const bucketDescs = labels.descs || {};
  const singleSlots = Array.isArray(data.single_slot) ? data.single_slot : ["timestamp", "entity", "label"];
  const multiSlots = Array.isArray(data.multi_slot) ? data.multi_slot : ["numeric", "categorical", "binary", "ignore"];
  const allSlots = [...singleSlots, ...multiSlots];

  hintEl.textContent = labels.hint || "";

  let currentAssignments = Object.assign({}, data.assignments || {});
  let draggedColName = null;

  const colMap = new Map();
  for (const col of columns) {
    colMap.set(col.name, col);
    if (!(col.name in currentAssignments)) {
      currentAssignments[col.name] = col.dtype;
    }
  }

  function emitMove(colName, targetSlot) {
    const col = colMap.get(colName);
    if (!col || col.locked) return;
    if (currentAssignments[colName] === targetSlot) return;

    const next = Object.assign({}, currentAssignments);
    if (singleSlots.includes(targetSlot)) {
      for (const other of columns) {
        if (other.name !== colName && next[other.name] === targetSlot) {
          next[other.name] = "ignore";
        }
      }
    }
    next[colName] = targetSlot;
    currentAssignments = next;
    renderBoard();
    setStateValue("assignments", next);
  }

  function buildCard(col) {
    const card = document.createElement("div");
    card.className = "dnd-card" + (col.locked ? " dnd-card-locked" : "");
    card.setAttribute("draggable", col.locked ? "false" : "true");
    card.setAttribute("data-col", col.name);

    const top = document.createElement("div");
    top.className = "dnd-card-top";

    const nameEl = document.createElement("span");
    nameEl.className = "dnd-card-name";
    nameEl.textContent = col.name;
    top.appendChild(nameEl);

    const grip = document.createElement("span");
    grip.className = "dnd-card-grip";
    grip.setAttribute("aria-hidden", "true");
    grip.textContent = col.locked ? "🔒" : "⋮⋮";
    top.appendChild(grip);
    card.appendChild(top);

    const meta = document.createElement("div");
    meta.className = "dnd-card-meta";
    if (col.locked) {
      const lockChip = document.createElement("span");
      lockChip.className = "dnd-chip dnd-chip-lock";
      lockChip.textContent = labels.locked_badge || "attack_ip (locked)";
      lockChip.title = labels.locked_help || "";
      meta.appendChild(lockChip);
    } else if (col.role && col.role !== "none") {
      const roleChip = document.createElement("span");
      roleChip.className = "dnd-chip dnd-chip-role";
      roleChip.textContent = col.role;
      meta.appendChild(roleChip);
    }
    if (Array.isArray(col.flags)) {
      for (const fl of col.flags) {
        const fc = document.createElement("span");
        fc.className = "dnd-chip";
        fc.textContent = fl;
        meta.appendChild(fc);
      }
    }
    if (meta.childNodes.length > 0) {
      card.appendChild(meta);
    }

    if (!col.locked) {
      const sel = document.createElement("select");
      sel.className = "dnd-move-select";
      const moveLabel = labels.move_aria || "Move column";
      sel.setAttribute("aria-label", `${moveLabel}: ${col.name}`);
      for (const slot of allSlots) {
        const opt = document.createElement("option");
        opt.value = slot;
        opt.textContent = bucketLabels[slot] || slot;
        if (currentAssignments[col.name] === slot) {
          opt.selected = true;
        }
        sel.appendChild(opt);
      }
      sel.onchange = (e) => {
        emitMove(col.name, e.target.value);
      };
      card.appendChild(sel);

      card.ondragstart = (e) => {
        draggedColName = col.name;
        card.classList.add("dnd-dragging");
        if (e.dataTransfer) {
          e.dataTransfer.setData("text/plain", col.name);
          e.dataTransfer.effectAllowed = "move";
        }
      };
      card.ondragend = () => {
        draggedColName = null;
        card.classList.remove("dnd-dragging");
        parentElement.querySelectorAll(".dnd-drag-over").forEach((el) => {
          el.classList.remove("dnd-drag-over");
        });
      };
    }

    return card;
  }

  function buildBucket(slot) {
    const bucket = document.createElement("div");
    bucket.className = "dnd-bucket" + (slot === "ignore" ? " dnd-bucket-ignore" : "");
    bucket.setAttribute("data-slot", slot);
    bucket.setAttribute("role", "list");
    bucket.setAttribute("aria-label", bucketLabels[slot] || slot);

    const bucketCols = columns.filter((c) => currentAssignments[c.name] === slot);

    const header = document.createElement("div");
    header.className = "dnd-bucket-header";

    const title = document.createElement("span");
    title.className = "dnd-bucket-title";
    title.textContent = bucketLabels[slot] || slot;
    header.appendChild(title);

    const count = document.createElement("span");
    count.className = "dnd-bucket-count";
    count.textContent = singleSlots.includes(slot) ? `${bucketCols.length}/1` : String(bucketCols.length);
    header.appendChild(count);
    bucket.appendChild(header);

    if (bucketDescs[slot]) {
      const desc = document.createElement("div");
      desc.className = "dnd-bucket-desc";
      desc.textContent = bucketDescs[slot];
      bucket.appendChild(desc);
    }

    const cardsWrap = document.createElement("div");
    cardsWrap.className = "dnd-cards";
    if (bucketCols.length === 0) {
      const empty = document.createElement("div");
      empty.className = "dnd-empty";
      empty.textContent = labels.empty_drop || "Drop here";
      cardsWrap.appendChild(empty);
    } else {
      for (const col of bucketCols) {
        const card = buildCard(col);
        card.setAttribute("role", "listitem");
        cardsWrap.appendChild(card);
      }
    }
    bucket.appendChild(cardsWrap);

    bucket.ondragover = (e) => {
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = "move";
      }
      bucket.classList.add("dnd-drag-over");
    };
    bucket.ondragleave = (e) => {
      if (!bucket.contains(e.relatedTarget)) {
        bucket.classList.remove("dnd-drag-over");
      }
    };
    bucket.ondrop = (e) => {
      e.preventDefault();
      bucket.classList.remove("dnd-drag-over");
      const transferred = e.dataTransfer ? e.dataTransfer.getData("text/plain") : "";
      const colName = draggedColName || transferred;
      draggedColName = null;
      if (colName && colMap.has(colName)) {
        emitMove(colName, slot);
      }
    };

    return bucket;
  }

  function renderBoard() {
    specialRow.innerHTML = "";
    featureRow.innerHTML = "";
    for (const slot of singleSlots) {
      specialRow.appendChild(buildBucket(slot));
    }
    for (const slot of multiSlots) {
      featureRow.appendChild(buildBucket(slot));
    }
  }

  renderBoard();

  return () => {
    specialRow.innerHTML = "";
    featureRow.innerHTML = "";
  };
}
"""

_COLUMN_DND_COMPONENT = st.components.v2.component(
    "rba_column_dnd_board",
    html=_DND_HTML,
    css=_DND_CSS,
    js=_DND_JS,
    isolate_styles=True,
)


def render_column_dnd_board(
    profile: DatasetProfile,
    *,
    key: str,
    labels: dict[str, Any],
) -> dict[str, str]:
    """Mount the CCv2 drag-and-drop column board and return active ``{col: dtype}`` assignments."""
    state = st.session_state.get(key, {})
    prior_assignments = state.get("assignments") if isinstance(state, dict) else None
    payload = build_dnd_board_payload(profile, labels=labels, assignments=prior_assignments)

    result = _COLUMN_DND_COMPONENT(
        key=key,
        data=payload,
        on_assignments_change=lambda: None,
    )
    active = getattr(result, "assignments", None)
    if isinstance(active, dict) and active:
        return {str(k): str(v) for k, v in active.items()}
    return dict(payload["assignments"])
