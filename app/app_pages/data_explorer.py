"""Data Explorer & Adaptive DatasetProfile Manager: ingest, profile, edit schema, extract, and synthesize."""

from __future__ import annotations

import os
from dataclasses import replace

import pandas as pd
import streamlit as st

from app.utils.artifacts import (
    clear_artifact_caches,
    discover_dataset_ids,
    get_pipeline_manager,
    load_candidate_entities,
    load_engineered_features,
    load_entity_parquet,
)
from app.utils.i18n import t
from app.utils.ui import card_header, render_workspace_selector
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
from core.synthetic import available_synthetic_scenarios, generate_synthetic_entity

root = st.session_state.artifacts_root
mgr = get_pipeline_manager(root)

st.caption(t("explorer.page_caption"))

tab_profile, tab_extract, tab_synth = st.tabs(
    [
        t("explorer.tab_profile"),
        t("explorer.tab_extract"),
        t("explorer.tab_synthetic"),
    ],
    on_change="rerun",
)

# ------------------------------------------------------------------
# Tab 1: Register Dataset & Interactive DatasetProfile Editor
# ------------------------------------------------------------------
if tab_profile.open:
    with tab_profile:
        with st.container(border=True):
            card_header(t("explorer.register_title"), t("explorer.register_caption"))
            reg_mode = st.segmented_control(
                t("explorer.reg_mode_label"),
                options=["upload", "local", "preset"],
                default="preset",
                format_func=lambda k: t(f"explorer.reg_mode_{k}"),
                required=True,
                key="explorer_reg_mode",
            )

            if reg_mode == "upload":
                with st.form("register_upload_form"):
                    uploaded = st.file_uploader(
                        t("explorer.upload_file_label"),
                        type=["csv", "parquet", "jsonl", "ndjson"],
                    )
                    u_c1, u_c2 = st.columns(2)
                    with u_c1:
                        up_id = st.text_input(t("explorer.dataset_id_label"), value="")
                        up_ts = st.text_input(t("explorer.override_ts_label"), value="")
                    with u_c2:
                        up_entity = st.text_input(t("explorer.override_entity_label"), value="")
                        up_label = st.text_input(t("explorer.override_label_label"), value="")
                    up_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/upload_file:",
                        width="stretch",
                    )
                if up_submit:
                    if uploaded is None:
                        st.error(t("explorer.upload_missing_err"))
                    else:
                        try:
                            ds_slug = slugify_name(up_id or os.path.splitext(uploaded.name)[0])
                            raw_dir = os.path.join(root, "uploads", ds_slug)
                            os.makedirs(raw_dir, exist_ok=True)
                            saved_path = os.path.join(raw_dir, uploaded.name)
                            with open(saved_path, "wb") as f:
                                f.write(uploaded.getbuffer())
                            prof = mgr.register_dataset(
                                saved_path,
                                dataset_id=ds_slug,
                                timestamp_col=up_ts.strip() or None,
                                entity_col=up_entity.strip() or None,
                                label_col=up_label.strip() or None,
                            )
                            st.session_state.selected_dataset_id = prof.profile_id
                            clear_artifact_caches()
                            st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            elif reg_mode == "local":
                with st.form("register_local_form"):
                    local_path = st.text_input(
                        t("explorer.local_path_label"),
                        placeholder="data/events.parquet or logs/*.jsonl",
                    )
                    l_c1, l_c2 = st.columns(2)
                    with l_c1:
                        loc_id = st.text_input(t("explorer.dataset_id_label"), value="", key="loc_ds_id")
                        loc_ts = st.text_input(t("explorer.override_ts_label"), value="", key="loc_ts")
                    with l_c2:
                        loc_entity = st.text_input(t("explorer.override_entity_label"), value="", key="loc_ent")
                        loc_label = st.text_input(t("explorer.override_label_label"), value="", key="loc_lbl")
                    loc_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/folder_open:",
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
                        st.session_state.selected_dataset_id = prof.profile_id
                        clear_artifact_caches()
                        st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

            else:
                with st.form("register_preset_form"):
                    p_c1, p_c2 = st.columns(2)
                    with p_c1:
                        preset_name = st.selectbox(
                            t("explorer.preset_select_label"),
                            options=list_presets(),
                        )
                    with p_c2:
                        preset_id = st.text_input(
                            t("explorer.dataset_id_label"),
                            placeholder="Leave blank to use preset name",
                            key="preset_ds_id",
                        )
                    preset_source = st.text_input(
                        t("explorer.optional_source_label"),
                        placeholder="Optional local CSV/Parquet/JSONL path",
                    )
                    preset_submit = st.form_submit_button(
                        t("explorer.register_btn"),
                        type="primary",
                        icon=":material/add_box:",
                        width="stretch",
                    )
                if preset_submit:
                    try:
                        prof = mgr.register_dataset(
                            preset_source.strip() or None,
                            preset=str(preset_name),
                            dataset_id=preset_id.strip() or None,
                        )
                        st.session_state.selected_dataset_id = prof.profile_id
                        clear_artifact_caches()
                        st.success(t("explorer.register_success", dataset_id=prof.profile_id))
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        # Interactive DatasetProfile schema & custom rules editor
        registered_ds = discover_dataset_ids(root)
        if registered_ds:
            with st.container(border=True):
                card_header(t("explorer.editor_title"), t("explorer.editor_caption"))
                active_idx = (
                    registered_ds.index(st.session_state.selected_dataset_id)
                    if st.session_state.selected_dataset_id in registered_ds
                    else 0
                )
                edit_ds = st.selectbox(
                    t("workspace.dataset_select_label"),
                    options=registered_ds,
                    index=active_idx,
                    key="profile_editor_ds",
                )
                st.session_state.selected_dataset_id = edit_ds
                prof = mgr.load_profile(edit_ds)

                meta_c1, meta_c2, meta_c3 = st.columns(3)
                with meta_c1:
                    new_name = st.text_input(t("explorer.profile_name_label"), value=prof.name, key=f"pname_{edit_ds}")
                with meta_c2:
                    new_split = st.selectbox(
                        t("explorer.split_policy_label"),
                        options=sorted(VALID_SPLIT_POLICIES),
                        index=sorted(VALID_SPLIT_POLICIES).index(prof.split_policy),
                        key=f"psplit_{edit_ds}",
                    )
                with meta_c3:
                    new_packs = st.pills(
                        t("explorer.feature_packs_label"),
                        options=sorted(VALID_FEATURE_PACKS),
                        default=list(prof.feature_packs),
                        selection_mode="multi",
                        key=f"ppacks_{edit_ds}",
                    )

                col_df = pd.DataFrame([c.to_dict() for c in prof.columns])[
                    ["name", "dtype", "role", "embed", "track_novelty", "track_change", "distinct_24h", "log_scale"]
                ]
                edited_cols = st.data_editor(
                    col_df,
                    hide_index=True,
                    column_config={
                        "name": st.column_config.TextColumn("Column", disabled=True),
                        "dtype": st.column_config.SelectboxColumn("Dtype", options=sorted(VALID_COLUMN_DTYPES)),
                        "role": st.column_config.SelectboxColumn("Semantic role", options=sorted(VALID_SEMANTIC_ROLES)),
                        "embed": st.column_config.CheckboxColumn("Embed"),
                        "track_novelty": st.column_config.CheckboxColumn("Novelty"),
                        "track_change": st.column_config.CheckboxColumn("Changed"),
                        "distinct_24h": st.column_config.CheckboxColumn("Distinct 24h"),
                        "log_scale": st.column_config.CheckboxColumn("Log1p"),
                    },
                    key=f"col_editor_{edit_ds}",
                    alt="Editable column dtype, semantic role, and feature flags for the active DatasetProfile",
                )

                # Declarative custom rule quick-adder
                with st.expander(t("explorer.custom_rules_title"), on_change="rerun"):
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
                            alt="Active declarative post-inference rules for this dataset",
                        )
                    rc1, rc2, rc3, rc4, rc5 = st.columns(5, vertical_alignment="bottom")
                    with rc1:
                        r_id = st.text_input("Rule ID", value="custom_rule_1", key=f"rid_{edit_ds}")
                    with rc2:
                        r_feat = st.text_input("Feature", value="causal_z_amount", key=f"rfeat_{edit_ds}")
                    with rc3:
                        r_op = st.selectbox("Op", options=sorted(VALID_RULE_OPS), key=f"rop_{edit_ds}")
                    with rc4:
                        r_val = st.number_input("Value", value=3.0, key=f"rval_{edit_ds}")
                    with rc5:
                        r_tier = st.selectbox("Tier", options=sorted(VALID_RULE_TIERS), key=f"rtier_{edit_ds}")
                    if st.button(t("explorer.add_rule_btn"), icon=":material/add:", key=f"add_rule_{edit_ds}"):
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
                            st.success(t("explorer.profile_saved", schema_hash=updated.schema_hash()))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                if st.button(
                    t("explorer.save_profile_btn"),
                    type="primary",
                    icon=":material/save:",
                    key=f"save_prof_{edit_ds}",
                ):
                    try:
                        orig_map = {c.name: c for c in prof.columns}
                        rebuilt_cols: list[ColumnSpec] = []
                        ts_col = prof.timestamp_col
                        ent_col: str | None = None
                        lbl_col: str | None = None
                        for _, row in edited_cols.iterrows():
                            cname = str(row["name"])
                            cdtype = str(row["dtype"])
                            crole = str(row["role"])
                            if cdtype == "timestamp":
                                ts_col = cname
                            elif cdtype == "entity":
                                ent_col = cname
                            elif cdtype == "label":
                                lbl_col = cname
                            rebuilt_cols.append(
                                ColumnSpec(
                                    name=cname,
                                    dtype=cdtype,
                                    role=crole,
                                    embed=bool(row["embed"]),
                                    track_novelty=bool(row["track_novelty"]),
                                    track_change=bool(row["track_change"]),
                                    distinct_24h=bool(row["distinct_24h"]),
                                    log_scale=bool(row["log_scale"]),
                                    null_sentinels=orig_map[cname].null_sentinels,
                                )
                            )
                        updated_prof = replace(
                            prof,
                            name=new_name.strip() or prof.name,
                            timestamp_col=ts_col,
                            entity_col=ent_col,
                            label_col=lbl_col,
                            split_policy=str(new_split),
                            feature_packs=tuple(new_packs or ("temporal", "numeric", "categorical_novelty")),
                            columns=tuple(rebuilt_cols),
                        )
                        mgr.save_profile(updated_prof)
                        clear_artifact_caches()
                        st.success(t("explorer.profile_saved", schema_hash=updated_prof.schema_hash()))
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

# ------------------------------------------------------------------
# Tab 2: Entity Discovery & Extraction
# ------------------------------------------------------------------
if tab_extract.open:
    with tab_extract:
        registered_ds = discover_dataset_ids(root)
        if not registered_ds:
            st.info(t("explorer.register_first_info"), icon=":material/info:")
        else:
            with st.container(border=True):
                card_header(t("explorer.extract_title"), t("explorer.extract_caption"))
                ext_ds = st.selectbox(
                    t("workspace.dataset_select_label"),
                    options=registered_ds,
                    index=registered_ds.index(st.session_state.selected_dataset_id)
                    if st.session_state.selected_dataset_id in registered_ds
                    else 0,
                    key="extract_ds_select",
                )
                prof = mgr.load_profile(ext_ds)
                ec1, ec2, ec3 = st.columns([1, 1, 1], vertical_alignment="bottom")
                with ec1:
                    min_ev = st.number_input(t("explorer.min_events_label"), min_value=1, max_value=10000, value=20)
                with ec2:
                    top_k = st.number_input(t("explorer.top_k_label"), min_value=1, max_value=200, value=25)
                with ec3:
                    req_pos = st.toggle(
                        t("explorer.require_positive_label"),
                        value=bool(prof.label_col),
                        disabled=prof.label_col is None,
                    )
                if st.button(t("explorer.scan_entities_btn"), icon=":material/search:", key="btn_scan_entities"):
                    try:
                        with st.spinner(t("explorer.scanning_spinner")):
                            cand_df = load_candidate_entities(
                                ext_ds,
                                root_dir=root,
                                min_events=int(min_ev),
                                top_k=int(top_k),
                                require_positive_label=bool(req_pos),
                            )
                        st.session_state["explorer_candidates"] = cand_df
                    except Exception as exc:
                        st.error(str(exc))

                cand_df = st.session_state.get("explorer_candidates")
                if isinstance(cand_df, pd.DataFrame) and not cand_df.empty:
                    st.dataframe(
                        cand_df,
                        hide_index=True,
                        alt="Candidate entities ranked by event volume and anomaly counts",
                    )
                    ent_options = [str(v) for v in cand_df["entity_id"].tolist()]
                    pick_c1, pick_c2 = st.columns([3, 1], vertical_alignment="bottom")
                    with pick_c1:
                        picked_ent = st.selectbox(
                            t("explorer.choose_entity_label"),
                            options=ent_options,
                            key="extract_entity_pick",
                        )
                    with pick_c2:
                        if st.button(
                            t("explorer.extract_btn"),
                            type="primary",
                            icon=":material/download:",
                            width="stretch",
                            key="btn_do_extract",
                        ):
                            try:
                                df_ent, ws_ent = mgr.extract_entity(ext_ds, str(picked_ent))
                                st.session_state.selected_dataset_id = ext_ds
                                st.session_state.selected_entity_slug = ws_ent.entity_slug
                                clear_artifact_caches()
                                st.success(
                                    t(
                                        "explorer.extract_success",
                                        entity=ws_ent.entity_slug,
                                        rows=df_ent.height,
                                    )
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

# ------------------------------------------------------------------
# Tab 3: Profile-Driven Synthetic Entity Generator
# ------------------------------------------------------------------
if tab_synth.open:
    with tab_synth:
        with st.container(border=True):
            card_header(t("explorer.synth_title"), t("explorer.synth_caption"))
            registered_ds = discover_dataset_ids(root)
            source_choices = registered_ds + [f"preset:{p}" for p in list_presets() if p not in registered_ds]
            chosen_target = st.selectbox(
                t("explorer.synth_profile_label"),
                options=source_choices,
                key="synth_target_profile",
            )
            if chosen_target.startswith("preset:"):
                from core.presets import get_preset

                target_prof = get_preset(chosen_target.removeprefix("preset:"))
            else:
                target_prof = mgr.load_profile(chosen_target)

            avail_scens = available_synthetic_scenarios(target_prof)
            with st.form("synth_generate_form"):
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    s_entity = st.text_input(t("explorer.synth_entity_id_label"), value="synth_01")
                    s_num = st.number_input(t("explorer.synth_num_events_label"), min_value=60, max_value=5000, value=300)
                with sc2:
                    s_scen = st.selectbox(t("explorer.synth_scenario_label"), options=avail_scens)
                    s_model = st.selectbox(t("explorer.synth_model_label"), options=list(SYNTHESIZER_CHOICES))
                with sc3:
                    s_seed = st.number_input("Seed", min_value=0, max_value=99999, value=42)
                    s_epochs = st.number_input("SDV epochs", min_value=10, max_value=200, value=30)
                s_submit = st.form_submit_button(
                    t("explorer.synth_generate_btn"),
                    type="primary",
                    icon=":material/science:",
                    width="stretch",
                )
            if s_submit:
                try:
                    with st.spinner(t("explorer.synth_spinner")):
                        mgr.save_profile(target_prof)
                        ws_target = mgr.workspace(target_prof.profile_id, s_entity.strip() or "synth_01")
                        df_s, _, sdv_rep = generate_synthetic_entity(
                            target_prof,
                            num_events=int(s_num),
                            scenario=str(s_scen),
                            entity_id=ws_target.entity_id,
                            seed=int(s_seed),
                            output_path=ws_target.events_path,
                            synthesizer=str(s_model),
                            sdv_epochs=int(s_epochs),
                        )
                    st.session_state.selected_dataset_id = target_prof.profile_id
                    st.session_state.selected_entity_slug = ws_target.entity_slug
                    clear_artifact_caches()
                    st.success(
                        t(
                            "explorer.synth_success",
                            dataset_id=target_prof.profile_id,
                            entity=ws_target.entity_slug,
                            rows=df_s.height,
                        )
                    )
                    if sdv_rep and "overall_quality_pct" in sdv_rep:
                        st.caption(
                            f"SDV Quality: {sdv_rep['overall_quality_pct']:.1f}% · "
                            f"Diagnostic: {sdv_rep['diagnostic_pct']:.1f}%"
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

# ------------------------------------------------------------------
# Active Workspace Preview & Causal Feature Inspector
# ------------------------------------------------------------------
st.divider()
with st.container(border=True):
    card_header(t("explorer.preview_title"), t("explorer.preview_caption"))
    ds_id, ent_slug, active_prof, active_ws = render_workspace_selector("explorer_preview")
    if active_prof is not None and active_ws is not None and os.path.isfile(active_ws.events_path):
        raw_df = load_entity_parquet(active_ws.events_path)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(t("explorer.metric_rows"), f"{raw_df.height}", border=True, height="stretch")
        k2.metric(t("explorer.metric_cols"), f"{raw_df.width}", border=True, height="stretch")
        k3.metric(
            t("explorer.metric_packs"),
            str(len(active_prof.active_semantic_packs())),
            delta=", ".join(active_prof.active_semantic_packs()) or "generic",
            delta_color="off",
            border=True,
            height="stretch",
        )
        if active_prof.label_col and active_prof.label_col in raw_df.columns:
            from core.features.parsing import normalize_binary_series

            anom_cnt = int(normalize_binary_series(raw_df[active_prof.label_col]).sum())
            k4.metric(t("explorer.metric_anomalies"), f"{anom_cnt}", border=True, height="stretch")
        else:
            k4.metric(t("explorer.metric_anomalies"), "Unlabeled", border=True, height="stretch")

        view_mode = st.segmented_control(
            t("explorer.preview_mode_label"),
            options=["raw", "features"],
            default="raw",
            format_func=lambda k: t(f"explorer.preview_mode_{k}"),
            required=True,
            key="explorer_preview_mode",
        )
        if view_mode == "raw":
            st.dataframe(
                raw_df.head(200).to_pandas(),
                hide_index=True,
                height=340,
                alt="First 200 raw chronological events for the selected entity",
            )
        else:
            feat_df, num_cols, cat_cols = load_engineered_features(active_ws.events_path, active_prof)
            st.caption(f"Numeric features: {len(num_cols)} · Embedded categoricals: {len(cat_cols)}")
            st.dataframe(
                feat_df.select([active_prof.timestamp_col, *num_cols[:20], *cat_cols]).head(200).to_pandas(),
                hide_index=True,
                height=340,
                alt="Engineered causal numeric and categorical features for the selected entity",
            )
    else:
        st.info(t("explorer.no_entity_preview"), icon=":material/info:")
