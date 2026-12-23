"""Guided 4-step drag-and-drop pipeline: Load Data -> Select Columns -> Preprocess -> Online Learning."""

from __future__ import annotations

import os
from dataclasses import replace

import pandas as pd
import streamlit as st

from app.components.column_dnd import apply_column_dtype_assignments, render_column_dnd_board
from app.components.siem_elastic import build_elastic_config, init_elastic_state
from app.components.studio_preprocess import render_preprocess_card
from app.utils.artifacts import (
    clear_artifact_caches,
    discover_dataset_ids,
    discover_entity_slugs,
    get_pipeline_manager,
    load_candidate_entities,
    load_engineered_features,
    load_entity_parquet,
)
from app.utils.glossary import TERMS
from app.utils.i18n import t
from app.utils.ui import (
    card_header,
    compute_workflow_state,
    format_cli_command,
    render_cli_tip,
    render_step_progress_bar,
)
from core.features.engine import build_feature_plan
from core.features.parsing import normalize_binary_series
from core.presets import list_presets
from core.schema import (
    VALID_COLUMN_DTYPES,
    VALID_FEATURE_PACKS,
    VALID_RULE_OPS,
    VALID_RULE_TIERS,
    VALID_SEMANTIC_ROLES,
    VALID_SPLIT_POLICIES,
    ColumnSpec,
    CustomRuleSpec,
    RuleCondition,
    slugify_name,
)
from core.sdv_engine import SYNTHESIZER_CHOICES
from core.siem import (
    index_dataframe_to_elasticsearch,
    load_elastic_env_file,
    test_elasticsearch_connection,
)
from core.siem.live_session import format_elasticsearch_error
from core.synthetic import available_synthetic_scenarios, generate_synthetic_entity

root = st.session_state.artifacts_root
mgr = get_pipeline_manager(root)

st.caption(t("explorer.page_caption"))

wf = compute_workflow_state(root)
render_step_progress_bar(wf)
st.divider()

# ==================================================================
# STEP 1: Load dataset (drag-and-drop upload default, local, preset)
# ==================================================================
step1_badge = (
    f":green-badge[:material/check_circle: {t('sidebar.status_ready')}]"
    if wf["step1_done"]
    else f":blue-badge[:material/arrow_forward: {t('workflow.current_badge')}]"
)
with st.container(border=True):
    step1_ctrl = card_header(
        f"1. {t('workflow.step1_short')}",
        t("explorer.register_caption"),
        badge=step1_badge,
        help=TERMS["workflow_step1"],
    )
    active_reg_mode = st.session_state.get("explorer_reg_mode", "upload")
    if active_reg_mode == "preset":
        step1_cli = "\n".join(
            [
                format_cli_command(["uv", "run", "python", "-m", "cli", "profile", "presets"]),
                format_cli_command(
                    ["uv", "run", "python", "-m", "cli", "pipeline", "register", "--preset", "rba_dataset"]
                ),
            ]
        )
    else:
        step1_cli = "\n".join(
            [
                format_cli_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "cli",
                        "pipeline",
                        "register",
                        "--source",
                        "data/events.parquet",
                        "--dataset-id",
                        "my_dataset",
                    ]
                ),
                format_cli_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "cli",
                        "profile",
                        "inspect",
                        "--source",
                        "data/events.parquet",
                        "--register",
                    ]
                ),
            ]
        )
    render_cli_tip(step1_cli, note=t("cli_tip.register_note"), container=step1_ctrl)

    registered_ds = discover_dataset_ids(root)
    if registered_ds:
        cur_idx = (
            registered_ds.index(st.session_state.selected_dataset_id)
            if st.session_state.selected_dataset_id in registered_ds
            else 0
        )
        chosen_existing = st.selectbox(
            t("workspace.dataset_select_label"),
            options=registered_ds,
            index=cur_idx,
            help=TERMS["workspace_dataset"],
            key="step1_existing_dataset",
        )
        if chosen_existing != st.session_state.selected_dataset_id:
            st.session_state.selected_dataset_id = chosen_existing
            ents = discover_entity_slugs(chosen_existing, root)
            st.session_state.selected_entity_slug = ents[0] if ents else None
            st.rerun()

    new_reg_exp = st.expander(
        t("workflow.register_new_expander"),
        expanded=not wf["step1_done"],
        on_change="rerun",
    )
    if new_reg_exp.open:
        with new_reg_exp:
            reg_mode = st.segmented_control(
                t("explorer.reg_mode_label"),
                options=["upload", "local", "preset"],
                default="upload",
                format_func=lambda k: t(f"explorer.reg_mode_{k}"),
                required=True,
                help=TERMS["reg_mode"],
                key="explorer_reg_mode",
            )

            if reg_mode == "upload":
                with st.form("register_upload_form"):
                    uploaded = st.file_uploader(
                        t("explorer.upload_file_label"),
                        type=["csv", "parquet", "jsonl", "ndjson"],
                        help=TERMS["upload_file"],
                    )
                    u_c1, u_c2 = st.columns(2)
                    with u_c1:
                        up_id = st.text_input(
                            t("explorer.dataset_id_label"),
                            value="",
                            help=TERMS["dataset_id"],
                        )
                        up_ts = st.text_input(
                            t("explorer.override_ts_label"),
                            value="",
                            help=TERMS["override_ts"],
                        )
                    with u_c2:
                        up_entity = st.text_input(
                            t("explorer.override_entity_label"),
                            value="",
                            help=TERMS["override_entity"],
                        )
                        up_label = st.text_input(
                            t("explorer.override_label_label"),
                            value="",
                            help=TERMS["override_label"],
                        )
                    up_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/upload_file:",
                        help=TERMS["register_btn"],
                        width="stretch",
                    )
                if up_submit:
                    if uploaded is None:
                        st.error(t("explorer.upload_missing_err"))
                    else:
                        try:
                            safe_name = os.path.basename(uploaded.name)
                            if safe_name in ("", ".", ".."):
                                raise ValueError(f"Invalid upload filename: {uploaded.name!r}")
                            ds_slug = slugify_name(up_id or os.path.splitext(safe_name)[0])
                            raw_dir = os.path.join(root, "uploads", ds_slug)
                            os.makedirs(raw_dir, exist_ok=True)
                            saved_path = os.path.join(raw_dir, safe_name)
                            with open(saved_path, "wb") as f:
                                f.write(uploaded.getbuffer())
                            prof = mgr.register_dataset(
                                saved_path,
                                dataset_id=ds_slug,
                                timestamp_col=up_ts.strip() or None,
                                entity_col=up_entity.strip() or None,
                                label_col=up_label.strip() or None,
                            )
                            prof = replace(prof, metadata={**prof.metadata, "profile_confirmed": False})
                            mgr.save_profile(prof)
                            ent_slug_auto: str | None = None
                            if prof.entity_col is None:
                                _, ws_auto = mgr.extract_entity(prof.profile_id, None)
                                ent_slug_auto = ws_auto.entity_slug
                            st.session_state.selected_dataset_id = prof.profile_id
                            st.session_state.selected_entity_slug = ent_slug_auto
                            st.session_state.pop(f"col_dnd_{prof.profile_id}", None)
                            clear_artifact_caches()
                            st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(str(exc))

            elif reg_mode == "local":
                with st.form("register_local_form"):
                    local_path = st.text_input(
                        t("explorer.local_path_label"),
                        placeholder="data/events.parquet or logs/*.jsonl",
                        help=TERMS["local_path"],
                    )
                    l_c1, l_c2 = st.columns(2)
                    with l_c1:
                        loc_id = st.text_input(
                            t("explorer.dataset_id_label"),
                            value="",
                            help=TERMS["dataset_id"],
                            key="loc_ds_id",
                        )
                        loc_ts = st.text_input(
                            t("explorer.override_ts_label"),
                            value="",
                            help=TERMS["override_ts"],
                            key="loc_ts",
                        )
                    with l_c2:
                        loc_entity = st.text_input(
                            t("explorer.override_entity_label"),
                            value="",
                            help=TERMS["override_entity"],
                            key="loc_ent",
                        )
                        loc_label = st.text_input(
                            t("explorer.override_label_label"),
                            value="",
                            help=TERMS["override_label"],
                            key="loc_lbl",
                        )
                    loc_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/folder_open:",
                        help=TERMS["register_btn"],
                        width="stretch",
                    )
                if loc_submit:
                    try:
                        prof = mgr.register_dataset(
                            local_path.strip(),
                            dataset_id=loc_id.strip() or None,
                            timestamp_col=loc_ts.strip() or None,
                            entity_col=loc_entity.strip() or None,
                            label_col=loc_label.strip() or None,
                        )
                        prof = replace(prof, metadata={**prof.metadata, "profile_confirmed": False})
                        mgr.save_profile(prof)
                        ent_slug_auto = None
                        if prof.entity_col is None:
                            _, ws_auto = mgr.extract_entity(prof.profile_id, None)
                            ent_slug_auto = ws_auto.entity_slug
                        st.session_state.selected_dataset_id = prof.profile_id
                        st.session_state.selected_entity_slug = ent_slug_auto
                        st.session_state.pop(f"col_dnd_{prof.profile_id}", None)
                        clear_artifact_caches()
                        st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

            else:
                with st.form("register_preset_form"):
                    p_c1, p_c2 = st.columns(2)
                    with p_c1:
                        preset_name = st.selectbox(
                            t("explorer.preset_select_label"),
                            options=list_presets(),
                            help=TERMS["preset_select"],
                        )
                    with p_c2:
                        preset_id = st.text_input(
                            t("explorer.dataset_id_label"),
                            placeholder="Leave blank to use preset name",
                            help=TERMS["dataset_id"],
                            key="preset_ds_id",
                        )
                    preset_source = st.text_input(
                        t("explorer.optional_source_label"),
                        placeholder="Optional local CSV/Parquet/JSONL path",
                        help=TERMS["optional_source"],
                    )
                    preset_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/add_box:",
                        help=TERMS["register_btn"],
                        width="stretch",
                    )
                if preset_submit:
                    try:
                        prof = mgr.register_dataset(
                            preset_source.strip() or None,
                            preset=str(preset_name),
                            dataset_id=preset_id.strip() or None,
                        )
                        prof = replace(prof, metadata={**prof.metadata, "profile_confirmed": False})
                        mgr.save_profile(prof)
                        st.session_state.selected_dataset_id = prof.profile_id
                        st.session_state.selected_entity_slug = None
                        st.session_state.pop(f"col_dnd_{prof.profile_id}", None)
                        clear_artifact_caches()
                        st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

# Recompute after potential Step 1 state changes
wf = compute_workflow_state(root)

# ==================================================================
# STEP 2: Select columns & data types (Drag-and-Drop CCv2 board)
# ==================================================================
step2_badge = (
    f":green-badge[:material/check_circle: {t('sidebar.status_ready')}]"
    if wf["step2_done"]
    else (
        f":blue-badge[:material/arrow_forward: {t('workflow.current_badge')}]"
        if wf["step1_done"]
        else f":gray-badge[:material/lock: {t('workflow.locked_badge')}]"
    )
)
with st.container(border=True):
    step2_ctrl = card_header(
        f"2. {t('workflow.step2_short')}",
        t("dnd.section_caption"),
        badge=step2_badge,
        help=TERMS["workflow_step2"],
    )
    if not wf["step1_done"] or wf["profile"] is None:
        st.info(t("workflow.locked_step2"), icon=":material/lock:")
    else:
        prof = wf["profile"]
        edit_ds = prof.profile_id
        step2_cmds: list[str] = []
        if prof.source is not None and prof.source.path:
            step2_cmds.append(
                format_cli_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "cli",
                        "profile",
                        "inspect",
                        "--source",
                        prof.source.path,
                        "--dataset-id",
                        edit_ds,
                        "--register",
                    ]
                )
            )
        elif edit_ds in list_presets():
            step2_cmds.append(
                format_cli_command(
                    ["uv", "run", "python", "-m", "cli", "profile", "presets", "--show", edit_ds]
                )
            )
        step2_cmds.append(
            format_cli_command(["uv", "run", "python", "-m", "cli", "pipeline", "status", "--dataset-id", edit_ds])
        )
        render_cli_tip("\n".join(step2_cmds), note=t("cli_tip.profile_note"), container=step2_ctrl)

        dnd_labels = {
            "hint": t("dnd.hint"),
            "empty_drop": t("dnd.empty_drop"),
            "move_aria": t("dnd.move_aria"),
            "locked_badge": t("dnd.locked_badge"),
            "locked_help": t("dnd.locked_help"),
            "buckets": {
                "timestamp": t("dnd.bucket_timestamp"),
                "entity": t("dnd.bucket_entity"),
                "label": t("dnd.bucket_label"),
                "numeric": t("dnd.bucket_numeric"),
                "categorical": t("dnd.bucket_categorical"),
                "binary": t("dnd.bucket_binary"),
                "ignore": t("dnd.bucket_ignore"),
            },
            "descs": {
                "timestamp": t("dnd.desc_timestamp"),
                "entity": t("dnd.desc_entity"),
                "label": t("dnd.desc_label"),
                "numeric": t("dnd.desc_numeric"),
                "categorical": t("dnd.desc_categorical"),
                "binary": t("dnd.desc_binary"),
                "ignore": t("dnd.desc_ignore"),
            },
        }
        dnd_key = f"col_dnd_{edit_ds}"
        assignments = render_column_dnd_board(prof, key=dnd_key, labels=dnd_labels)
        draft_prof = apply_column_dtype_assignments(prof, assignments)

        # Live FeaturePlan summary
        plan_valid = True
        try:
            plan = build_feature_plan(draft_prof)
            packs_txt = ", ".join(draft_prof.active_semantic_packs()) or "generic"
            st.caption(
                t(
                    "dnd.live_plan_summary",
                    n_num=len(plan.num_cols),
                    n_cat=len(plan.cat_cols),
                    packs=packs_txt,
                )
            )
        except ValueError as exc:
            plan_valid = False
            st.warning(str(exc), title=t("dnd.empty_features_title"), icon=":material/warning:")

        # Advanced settings (semantic roles, flags, feature packs, split policy, custom rules)
        adv_exp = st.expander(
            t("dnd.advanced_expander", dataset_id=edit_ds, schema_hash=draft_prof.schema_hash()),
            expanded=False,
            on_change="rerun",
        )
        edited_cols: pd.DataFrame | None = None
        new_name = draft_prof.name
        new_split = draft_prof.split_policy
        new_packs: list[str] | None = list(draft_prof.feature_packs)
        if adv_exp.open:
            with adv_exp:
                meta_c1, meta_c2, meta_c3 = st.columns(3)
                with meta_c1:
                    new_name = st.text_input(
                        t("explorer.profile_name_label"),
                        value=draft_prof.name,
                        help=TERMS["profile_name"],
                        key=f"pname_{edit_ds}",
                    )
                with meta_c2:
                    new_split = st.selectbox(
                        t("explorer.split_policy_label"),
                        options=sorted(VALID_SPLIT_POLICIES),
                        index=sorted(VALID_SPLIT_POLICIES).index(draft_prof.split_policy),
                        help=TERMS["split_policy"],
                        key=f"psplit_{edit_ds}",
                    )
                with meta_c3:
                    new_packs = st.pills(
                        t("explorer.feature_packs_label"),
                        options=sorted(VALID_FEATURE_PACKS),
                        default=list(draft_prof.feature_packs),
                        selection_mode="multi",
                        help=TERMS["feature_packs"],
                        key=f"ppacks_{edit_ds}",
                    )

                col_df = pd.DataFrame([c.to_dict() for c in draft_prof.columns])[
                    ["name", "dtype", "role", "embed", "track_novelty", "track_change", "distinct_24h", "log_scale"]
                ]
                edited_cols = st.data_editor(
                    col_df,
                    hide_index=True,
                    column_config={
                        "name": st.column_config.TextColumn("Column", disabled=True, help=TERMS["col_name"]),
                        "dtype": st.column_config.SelectboxColumn(
                            "Dtype", options=sorted(VALID_COLUMN_DTYPES), help=TERMS["col_dtype"]
                        ),
                        "role": st.column_config.SelectboxColumn(
                            "Semantic role", options=sorted(VALID_SEMANTIC_ROLES), help=TERMS["col_role"]
                        ),
                        "embed": st.column_config.CheckboxColumn("Embed", help=TERMS["col_embed"]),
                        "track_novelty": st.column_config.CheckboxColumn("Novelty", help=TERMS["col_track_novelty"]),
                        "track_change": st.column_config.CheckboxColumn("Changed", help=TERMS["col_track_change"]),
                        "distinct_24h": st.column_config.CheckboxColumn(
                            "Distinct 24h", help=TERMS["col_distinct_24h"]
                        ),
                        "log_scale": st.column_config.CheckboxColumn("Log1p", help=TERMS["col_log_scale"]),
                    },
                    key=f"col_editor_{edit_ds}_{draft_prof.schema_hash()}",
                    alt="Editable column dtypes, semantic roles, and feature flags for the active DatasetProfile",
                )

                rules_exp = st.expander(t("explorer.custom_rules_title"), on_change="rerun")
                if rules_exp.open:
                    with rules_exp:
                        if prof.rules:
                            st.table(
                                pd.DataFrame(
                                    [
                                        (
                                            r.rule_id,
                                            r.tier,
                                            r.label,
                                            f" {r.combinator} ".join(f"{c.feature} {c.op} {c.value}" for c in r.conditions),
                                        )
                                        for r in prof.rules
                                    ],
                                    columns=["Rule ID", "Tier", "Label", "Conditions"],
                                ),
                                alt="Declarative post-inference rules configured on this dataset profile",
                            )
                        rc1, rc2, rc3, rc4, rc5 = st.columns(5, vertical_alignment="bottom")
                        with rc1:
                            r_id = st.text_input(
                                "Rule ID",
                                value="custom_rule_1",
                                help=TERMS["rule_id"],
                                key=f"rid_{edit_ds}",
                            )
                        with rc2:
                            r_feat = st.text_input(
                                "Feature",
                                value="causal_z_amount",
                                help=TERMS["rule_feature"],
                                key=f"rfeat_{edit_ds}",
                            )
                        with rc3:
                            r_op = st.selectbox(
                                "Op",
                                options=sorted(VALID_RULE_OPS),
                                help=TERMS["rule_op"],
                                key=f"rop_{edit_ds}",
                            )
                        with rc4:
                            r_val = st.number_input(
                                "Value",
                                value=3.0,
                                help=TERMS["rule_value"],
                                key=f"rval_{edit_ds}",
                            )
                        with rc5:
                            r_tier = st.selectbox(
                                "Tier",
                                options=sorted(VALID_RULE_TIERS),
                                help=TERMS["rule_tier"],
                                key=f"rtier_{edit_ds}",
                            )
                        if st.button(
                            t("explorer.add_rule_btn"),
                            icon=":material/add:",
                            help=TERMS["add_rule_btn"],
                            key=f"add_rule_{edit_ds}",
                        ):
                            try:
                                new_rule = CustomRuleSpec(
                                    rule_id=slugify_name(r_id),
                                    label=f"{r_feat} {r_op} {r_val}",
                                    tier=str(r_tier),
                                    conditions=(RuleCondition(r_feat.strip(), str(r_op), float(r_val)),),
                                )
                                updated = replace(prof, rules=(*prof.rules, new_rule))
                                mgr.save_profile(updated)
                                clear_artifact_caches()
                                st.rerun()
                            except Exception as exc:  # noqa: BLE001
                                st.error(str(exc))

        if st.button(
            t("dnd.confirm_btn"),
            type="primary",
            icon=":material/save:",
            help=TERMS["save_profile_btn"],
            width="stretch",
            disabled=not plan_valid,
            key=f"save_prof_{edit_ds}",
        ):
            try:
                if edited_cols is not None:
                    orig_map = {c.name: c for c in draft_prof.columns}
                    assignments: dict[str, str] = {}
                    row_meta: dict[str, dict[str, object]] = {}
                    for _, row in edited_cols.iterrows():
                        cname = str(row["name"])
                        cdtype = str(row["dtype"])
                        crole = str(row["role"])
                        if crole == "attack_ip":
                            cdtype = "ignore"
                        elif cdtype == "ignore":
                            crole = "none"
                        assignments[cname] = cdtype
                        row_meta[cname] = {
                            "role": crole,
                            "embed": bool(row["embed"]),
                            "track_novelty": bool(row["track_novelty"]),
                            "track_change": bool(row["track_change"]),
                            "distinct_24h": bool(row["distinct_24h"]),
                            "log_scale": bool(row["log_scale"]),
                        }
                    # Enforce single-slot uniqueness for timestamp/entity/label.
                    enforced_prof = apply_column_dtype_assignments(draft_prof, assignments)
                    enforced_dtypes = {c.name: c.dtype for c in enforced_prof.columns}
                    rebuilt_cols: list[ColumnSpec] = []
                    for c in enforced_prof.columns:
                        cname = c.name
                        cdtype = enforced_dtypes[cname]
                        rm = row_meta[cname]
                        crole = str(rm["role"]) if cdtype != "ignore" else ("attack_ip" if rm["role"] == "attack_ip" else "none")
                        rebuilt_cols.append(
                            ColumnSpec(
                                name=cname,
                                dtype=cdtype,
                                role=crole,
                                embed=bool(rm["embed"]) if cdtype != "ignore" else False,
                                track_novelty=bool(rm["track_novelty"]) if cdtype != "ignore" else False,
                                track_change=bool(rm["track_change"]) if cdtype != "ignore" else False,
                                distinct_24h=bool(rm["distinct_24h"]) if cdtype != "ignore" else False,
                                log_scale=bool(rm["log_scale"]) if cdtype != "ignore" else False,
                                null_sentinels=orig_map[cname].null_sentinels,
                            )
                        )
                    updated_prof = replace(
                        draft_prof,
                        name=new_name.strip() or draft_prof.name,
                        timestamp_col=enforced_prof.timestamp_col,
                        entity_col=enforced_prof.entity_col,
                        label_col=enforced_prof.label_col,
                        split_policy=str(new_split),
                        feature_packs=tuple(new_packs or ("temporal", "numeric", "categorical_novelty")),
                        columns=tuple(rebuilt_cols),
                        metadata={**prof.metadata, "profile_confirmed": True},
                    )
                else:
                    updated_prof = replace(
                        draft_prof,
                        metadata={**prof.metadata, "profile_confirmed": True},
                    )
                mgr.save_profile(updated_prof)
                st.session_state.pop(dnd_key, None)
                clear_artifact_caches()
                st.success(t("explorer.profile_saved", schema_hash=updated_prof.schema_hash()))
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

# Recompute after potential Step 2 state changes
wf = compute_workflow_state(root)

# ==================================================================
# STEP 3: Preprocess data (inline entity selection / synthetic + preprocess card)
# ==================================================================
step3_badge = (
    f":green-badge[:material/check_circle: {t('sidebar.status_ready')}]"
    if wf["step3_done"]
    else (
        f":blue-badge[:material/arrow_forward: {t('workflow.current_badge')}]"
        if wf["step2_done"]
        else f":gray-badge[:material/lock: {t('workflow.locked_badge')}]"
    )
)
with st.container(border=True):
    step3_ctrl = card_header(
        f"3. {t('workflow.step3_short')}",
        t("studio.prep_caption"),
        badge=step3_badge,
        help=TERMS["workflow_step3"],
    )
    if not wf["step2_done"] or wf["profile"] is None:
        st.info(t("workflow.locked_step3"), icon=":material/lock:")
    else:
        prof = wf["profile"]
        ext_ds = prof.profile_id
        entities = discover_entity_slugs(ext_ds, root)

        if len(entities) > 1:
            e_idx = entities.index(wf["entity_slug"]) if wf["entity_slug"] in entities else 0
            picked = st.selectbox(
                t("workspace.entity_select_label"),
                options=entities,
                index=e_idx,
                help=TERMS["workspace_entity"],
                key="step3_entity_switch",
            )
            if picked != st.session_state.selected_entity_slug:
                st.session_state.selected_entity_slug = picked
                st.rerun()

        # Entity extraction / synthetic fallback when no entity parquet is ready yet
        if not wf["entity_ready"] and prof.source is not None and prof.entity_col is None:
            if st.button(
                t("dnd.prepare_single_entity_btn"),
                type="primary",
                icon=":material/play_arrow:",
                help=TERMS["extract_btn"],
                width="stretch",
                key="btn_auto_extract_default",
            ):
                try:
                    df_ent, ws_ent = mgr.extract_entity(ext_ds, None)
                    st.session_state.selected_dataset_id = ext_ds
                    st.session_state.selected_entity_slug = ws_ent.entity_slug
                    clear_artifact_caches()
                    st.success(t("explorer.extract_success", entity=ws_ent.entity_slug, rows=df_ent.height))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if prof.source is not None and prof.entity_col is not None:
            ext_exp = st.expander(
                t("workflow.extract_expander"),
                expanded=not wf["entity_ready"],
                on_change="rerun",
            )
            if ext_exp.open:
                with ext_exp:
                    ec1, ec2, ec3 = st.columns(3, vertical_alignment="bottom")
                    with ec1:
                        min_ev = st.number_input(
                            t("explorer.min_events_label"),
                            min_value=1,
                            max_value=10000,
                            value=20,
                            help=TERMS["min_events"],
                        )
                    with ec2:
                        top_k = st.number_input(
                            t("explorer.top_k_label"),
                            min_value=1,
                            max_value=200,
                            value=25,
                            help=TERMS["top_k"],
                        )
                    with ec3:
                        req_pos = st.toggle(
                            t("explorer.require_positive_label"),
                            value=bool(prof.label_col),
                            disabled=prof.label_col is None,
                            help=TERMS["require_positive_label"],
                        )
                    if st.button(
                        t("explorer.scan_entities_btn"),
                        icon=":material/search:",
                        help=TERMS["scan_entities_btn"],
                        key="btn_scan_entities",
                    ):
                        try:
                            with st.spinner(t("explorer.scanning_spinner")):
                                cand_df = load_candidate_entities(
                                    ext_ds,
                                    root_dir=root,
                                    min_events=int(min_ev),
                                    top_k=int(top_k),
                                    require_positive_label=bool(req_pos),
                                )
                            st.session_state[f"explorer_candidates_{ext_ds}"] = cand_df
                        except Exception as exc:  # noqa: BLE001
                            st.error(str(exc))

                    cand_df = st.session_state.get(f"explorer_candidates_{ext_ds}")
                    if isinstance(cand_df, pd.DataFrame) and not cand_df.empty:
                        st.dataframe(
                            cand_df,
                            hide_index=True,
                            alt="Candidate entities discovered from the registered data source",
                        )
                        ent_options = [str(v) for v in cand_df["entity_id"].tolist()]
                        pick_c1, pick_c2 = st.columns([3, 1], vertical_alignment="bottom")
                        with pick_c1:
                            picked_ent = st.selectbox(
                                t("explorer.choose_entity_label"),
                                options=ent_options,
                                help=TERMS["choose_entity"],
                                key="extract_entity_pick",
                            )
                        with pick_c2:
                            if st.button(
                                t("explorer.extract_btn"),
                                type="primary",
                                icon=":material/download:",
                                help=TERMS["extract_btn"],
                                width="stretch",
                                key="btn_do_extract",
                            ):
                                try:
                                    df_ent, ws_ent = mgr.extract_entity(ext_ds, str(picked_ent))
                                    st.session_state.selected_dataset_id = ext_ds
                                    st.session_state.selected_entity_slug = ws_ent.entity_slug
                                    clear_artifact_caches()
                                    st.success(
                                        t("explorer.extract_success", entity=ws_ent.entity_slug, rows=df_ent.height)
                                    )
                                    st.rerun()
                                except Exception as exc:  # noqa: BLE001
                                    st.error(str(exc))

        avail_scens = available_synthetic_scenarios(prof)
        synth_exp = st.expander(
            t("workflow.synth_expander"),
            expanded=(not wf["entity_ready"] and prof.source is None),
            on_change="rerun",
        )
        if synth_exp.open:
            with synth_exp:
                init_elastic_state()
                with st.form("synth_generate_form"):
                    sc1, sc2, sc3 = st.columns(3)
                    with sc1:
                        s_entity = st.text_input(
                            t("explorer.synth_entity_id_label"),
                            value="synth_01",
                            help=TERMS["synth_entity_id"],
                        )
                        s_num = st.number_input(
                            t("explorer.synth_num_events_label"),
                            min_value=60,
                            max_value=5000,
                            value=300,
                            help=TERMS["synth_num_events"],
                        )
                    with sc2:
                        s_scen = st.selectbox(
                            t("explorer.synth_scenario_label"),
                            options=avail_scens,
                            help=TERMS["ato_scenario"],
                        )
                        s_model = st.selectbox(
                            t("explorer.synth_model_label"),
                            options=list(SYNTHESIZER_CHOICES),
                            help=TERMS["sdv_synthesizer"],
                        )
                    with sc3:
                        s_seed = st.number_input(
                            "Seed",
                            min_value=0,
                            max_value=99999,
                            value=42,
                            help=TERMS["seed"],
                        )
                        s_epochs = st.number_input(
                            "SDV epochs",
                            min_value=10,
                            max_value=200,
                            value=30,
                            help=TERMS["sdv_epochs"],
                        )
                    s_push_es = st.checkbox(
                        t("siem.es_push_after_generate"),
                        value=False,
                        key="de_synth_push_es",
                    )
                    s_submit = st.form_submit_button(
                        t("explorer.synth_generate_btn"),
                        type="primary",
                        icon=":material/science:",
                        help=TERMS["synth_generate_btn"],
                        width="stretch",
                    )
                if s_submit:
                    try:
                        with st.spinner(t("explorer.synth_spinner")):
                            ws_target = mgr.workspace(prof.profile_id, s_entity.strip() or "synth_01")
                            df_s, _, sdv_rep = generate_synthetic_entity(
                                prof,
                                num_events=int(s_num),
                                scenario=str(s_scen),
                                entity_id=ws_target.entity_id,
                                seed=int(s_seed),
                                output_path=ws_target.events_path,
                                synthesizer=str(s_model),
                                sdv_epochs=int(s_epochs),
                            )
                        st.session_state.selected_dataset_id = prof.profile_id
                        st.session_state.selected_entity_slug = ws_target.entity_slug
                        clear_artifact_caches()
                        st.success(
                            t(
                                "explorer.synth_success",
                                dataset_id=prof.profile_id,
                                entity=ws_target.entity_slug,
                                rows=df_s.height,
                            )
                        )
                        if sdv_rep and "overall_quality_pct" in sdv_rep:
                            st.caption(
                                f"SDV Quality: {sdv_rep['overall_quality_pct']:.1f}% · "
                                f"Diagnostic: {sdv_rep['diagnostic_pct']:.1f}%"
                            )
                        if s_push_es:
                            try:
                                es_cfg = build_elastic_config()
                                with st.spinner(t("siem.es_sending_spinner")):
                                    push_res = index_dataframe_to_elasticsearch(
                                        df_s,
                                        prof,
                                        es_cfg,
                                        entity_id=ws_target.entity_id,
                                        align_to_now=bool(st.session_state.get("de_es_align_now", True)),
                                    )
                                st.success(
                                    t(
                                        "siem.es_send_success",
                                        count=push_res["indexed"],
                                        entity=ws_target.entity_id,
                                        index=push_res["index"],
                                    ),
                                    icon=":material/check_circle:",
                                )
                            except Exception as es_exc:  # noqa: BLE001
                                st.error(format_elasticsearch_error(es_exc), title=t("siem.es_send_err_title"))
                        else:
                            st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

                with st.expander(t("siem.es_direct_send_expander"), expanded=False):
                    env_c1, env_c2 = st.columns([4, 1], vertical_alignment="bottom")
                    with env_c1:
                        st.text_input(
                            t("siem.es_env_file_label"),
                            placeholder="elastic/elastic-start-local/.env",
                            key="es_env_file",
                        )
                    with env_c2:
                        if st.button(
                            t("siem.es_load_env_btn"),
                            icon=":material/upload_file:",
                            width="stretch",
                            key="de_es_btn_load_env",
                        ):
                            env_path = (st.session_state.get("es_env_file") or "").strip()
                            if not env_path:
                                st.warning(t("siem.es_env_path_missing"))
                            else:
                                try:
                                    loaded = load_elastic_env_file(env_path)
                                    st.session_state["es_url"] = loaded["url"]
                                    st.session_state["es_kibana_url"] = loaded["kibana_url"]
                                    st.session_state["es_verify_certs"] = bool(loaded["verify_certs"])
                                    st.session_state["es_source_index"] = loaded["source_index"]
                                    st.session_state["es_alert_index"] = loaded["alert_index"]
                                    if loaded.get("api_key"):
                                        st.session_state["es_api_key"] = loaded["api_key"]
                                        st.session_state["_es_saved_api_key"] = loaded["api_key"]
                                        st.session_state["es_auth_mode"] = "api_key"
                                    elif loaded.get("password"):
                                        uname = loaded.get("username") or "elastic"
                                        st.session_state["es_username"] = uname
                                        st.session_state["es_password"] = loaded["password"]
                                        st.session_state["_es_saved_username"] = uname
                                        st.session_state["_es_saved_password"] = loaded["password"]
                                        st.session_state["es_auth_mode"] = "basic"
                                    else:
                                        st.session_state["es_auth_mode"] = "none"
                                    st.success(t("siem.es_env_loaded_ok", path=env_path), icon=":material/check_circle:")
                                    st.rerun()
                                except Exception as exc:  # noqa: BLE001
                                    st.error(str(exc), title=t("siem.es_env_err_title"))

                    de_u1, de_u2, de_u3 = st.columns([2, 1.6, 1.4])
                    with de_u1:
                        st.text_input("Elasticsearch URL", key="es_url", help=TERMS["siem_es_url"])
                    with de_u2:
                        st.text_input(
                            t("siem.es_source_index_label"),
                            key="es_source_index",
                            help=TERMS["siem_es_source_index"],
                        )
                    with de_u3:
                        st.segmented_control(
                            t("siem.es_auth_mode_label"),
                            options=["none", "basic", "api_key"],
                            format_func=lambda m: {
                                "none": t("siem.es_auth_none"),
                                "basic": "Basic Auth",
                                "api_key": "API Key",
                            }[m],
                            required=True,
                            key="es_auth_mode",
                        )

                    de_auth = st.session_state.get("es_auth_mode", "none")
                    if de_auth == "basic":
                        if "es_username" not in st.session_state:
                            st.session_state["es_username"] = st.session_state.get("_es_saved_username", "elastic")
                        if "es_password" not in st.session_state:
                            st.session_state["es_password"] = st.session_state.get("_es_saved_password", "")
                        ac1, ac2 = st.columns(2)
                        with ac1:
                            st.text_input("Username", key="es_username")
                        with ac2:
                            st.text_input("Password", type="password", key="es_password")
                        st.session_state["_es_saved_username"] = st.session_state.get("es_username", "elastic")
                        st.session_state["_es_saved_password"] = st.session_state.get("es_password", "")
                    elif de_auth == "api_key":
                        if "es_api_key" not in st.session_state:
                            st.session_state["es_api_key"] = st.session_state.get("_es_saved_api_key", "")
                        st.text_input("API Key", type="password", key="es_api_key")
                        st.session_state["_es_saved_api_key"] = st.session_state.get("es_api_key", "")

                    de_opt1, de_opt2 = st.columns(2)
                    with de_opt1:
                        st.toggle(t("siem.es_verify_certs_label"), key="es_verify_certs")
                    with de_opt2:
                        de_align = st.toggle(
                            t("siem.es_align_now_label"),
                            value=True,
                            key="de_es_align_now",
                        )

                    de_b1, de_b2 = st.columns(2)
                    with de_b1:
                        if st.button(
                            t("siem.es_test_conn_btn"),
                            icon=":material/network_check:",
                            width="stretch",
                            key="de_es_btn_test",
                        ):
                            try:
                                es_cfg = build_elastic_config()
                                with st.spinner(t("siem.es_testing_spinner")):
                                    info = test_elasticsearch_connection(es_cfg)
                                src_label = (
                                    f"{info['source_doc_count']}"
                                    if info["source_index_exists"]
                                    else t("siem.es_index_missing")
                                )
                                alert_label = (
                                    f"{info['alert_doc_count']}"
                                    if info["alert_index_exists"]
                                    else t("siem.es_index_missing")
                                )
                                st.success(
                                    t(
                                        "siem.es_test_conn_ok",
                                        cluster=info["cluster_name"],
                                        version=info["version"],
                                        status=info["status"],
                                        nodes=info["number_of_nodes"],
                                        source_index=es_cfg.source_index,
                                        source_count=src_label,
                                        alert_index=es_cfg.alert_index,
                                        alert_count=alert_label,
                                    ),
                                    icon=":material/check_circle:",
                                )
                            except Exception as exc:  # noqa: BLE001
                                st.error(format_elasticsearch_error(exc), title=t("siem.es_test_conn_err"))
                    with de_b2:
                        if st.button(
                            t("siem.es_send_active_btn"),
                            type="primary",
                            icon=":material/send:",
                            width="stretch",
                            disabled=(not wf["entity_ready"] or wf["workspace"] is None),
                            key="de_es_btn_send_active",
                        ):
                            assert wf["workspace"] is not None
                            try:
                                es_cfg = build_elastic_config()
                                active_df = load_entity_parquet(wf["workspace"].events_path)
                                with st.spinner(t("siem.es_sending_spinner")):
                                    push_res = index_dataframe_to_elasticsearch(
                                        active_df,
                                        prof,
                                        es_cfg,
                                        entity_id=wf["workspace"].entity_id,
                                        align_to_now=bool(de_align),
                                    )
                                st.success(
                                    t(
                                        "siem.es_send_success",
                                        count=push_res["indexed"],
                                        entity=wf["workspace"].entity_id,
                                        index=push_res["index"],
                                    ),
                                    icon=":material/check_circle:",
                                )
                            except Exception as exc:  # noqa: BLE001
                                st.error(format_elasticsearch_error(exc), title=t("siem.es_send_err_title"))

        # Preprocess card once an entity Parquet is available
        if wf["entity_ready"] and wf["workspace"] is not None:
            active_ws = wf["workspace"]
            render_preprocess_card(
                active_ws.events_path,
                prof,
                active_ws.processed_dir,
                active_ws.model_dir,
                on_complete_rerun=True,
            )

            preview_exp = st.expander(
                t("explorer.preview_title"),
                expanded=False,
                on_change="rerun",
            )
            if preview_exp.open:
                with preview_exp:
                    raw_df = load_entity_parquet(active_ws.events_path)
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric(
                        t("explorer.metric_rows"),
                        f"{raw_df.height}",
                        help=TERMS["explorer_metric_rows"],
                        border=True,
                        height="stretch",
                    )
                    k2.metric(
                        t("explorer.metric_cols"),
                        f"{raw_df.width}",
                        help=TERMS["explorer_metric_cols"],
                        border=True,
                        height="stretch",
                    )
                    k3.metric(
                        t("explorer.metric_packs"),
                        str(len(prof.active_semantic_packs())),
                        delta=", ".join(prof.active_semantic_packs()) or "generic",
                        delta_color="off",
                        help=TERMS["feature_packs"],
                        border=True,
                        height="stretch",
                    )
                    if prof.label_col and prof.label_col in raw_df.columns:
                        anom_cnt = int(normalize_binary_series(raw_df[prof.label_col]).sum())
                        k4.metric(
                            t("explorer.metric_anomalies"),
                            f"{anom_cnt}",
                            help=TERMS["explorer_metric_anomalies"],
                            border=True,
                            height="stretch",
                        )
                    else:
                        k4.metric(
                            t("explorer.metric_anomalies"),
                            "Unlabeled",
                            help=TERMS["explorer_metric_anomalies"],
                            border=True,
                            height="stretch",
                        )

                    view_mode = st.segmented_control(
                        t("explorer.preview_mode_label"),
                        options=["raw", "features"],
                        default="raw",
                        format_func=lambda k: t(f"explorer.preview_mode_{k}"),
                        required=True,
                        help=TERMS["causal_features"],
                        key="explorer_preview_mode",
                    )
                    if view_mode == "raw":
                        st.dataframe(
                            raw_df.head(200).to_pandas(),
                            hide_index=True,
                            height=320,
                            alt="First 200 chronological raw events for the active entity",
                        )
                    else:
                        feat_df, num_cols, cat_cols = load_engineered_features(active_ws.events_path, prof)
                        st.caption(
                            f"Numeric features: {len(num_cols)} · Embedded categoricals: {len(cat_cols)}",
                            help=TERMS["causal_features"],
                        )
                        st.dataframe(
                            feat_df.select([prof.timestamp_col, *num_cols[:20], *cat_cols]).head(200).to_pandas(),
                            hide_index=True,
                            height=320,
                            alt="Strictly causal engineered numeric and categorical features for the active entity",
                        )
        elif prof.source is None:
            st.info(t("workflow.no_source_use_step4"), icon=":material/science:")

# ==================================================================
# STEP 4: Launch Online-Learning SIEM (or optional Batch Model Studio)
# ==================================================================
step4_badge = (
    f":green-badge[:material/rocket_launch: {t('workflow.ready_launch_badge')}]"
    if wf["step4_ready"]
    else f":gray-badge[:material/lock: {t('workflow.locked_badge')}]"
)
with st.container(border=True):
    card_header(
        f"4. {t('workflow.step4_title')}",
        t("workflow.step4_caption"),
        badge=step4_badge,
        help=TERMS["workflow_step4"],
    )
    if not wf["step4_ready"]:
        st.info(t("workflow.locked_step4"), icon=":material/lock:")
    else:
        l_col, r_col = st.columns([3, 2])
        with l_col:  # noqa: SIM117
            with st.container(border=True):
                st.markdown(f"**{t('nav.siem_simulation_title')}**", help=t("nav.siem_simulation_help"))
                st.caption(t("nav.siem_simulation_help"))
                if st.button(
                    t("workflow.open_siem_btn"),
                    type="primary",
                    icon=":material/stream:",
                    help=t("nav.siem_simulation_help"),
                    width="stretch",
                    key="step4_go_siem",
                ):
                    st.switch_page("app_pages/siem_simulation.py")
        with r_col:
            with st.container(border=True):
                st.markdown(f"**{t('nav.model_studio_title')}**", help=t("nav.model_studio_help"))
                st.caption(t("nav.model_studio_help"))
                if st.button(
                    t("workflow.open_model_studio_btn"),
                    icon=":material/shield:",
                    help=t("nav.model_studio_help"),
                    width="stretch",
                    key="step4_go_model",
                ):
                    st.switch_page("app_pages/model_studio.py")
