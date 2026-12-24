use super::DashboardState;
use crate::db::ScriptUpdate;
use crate::format::is_branded_bot_message;
use crate::generator::{
    accept_and_apply_fix_proposal, approve_and_refine_proposal_context, approve_proposal_context,
    ask_about_scripts, create_script_proposal, deny_proposal_context,
    discover_and_sanitize_samples_for_script_edit_tier1,
    discover_relevant_group_samples_for_proposal, generate_new_script, implement_proposal,
    import_script_to_scope, normalize_and_validate_cron, revise_existing_script_with_samples,
    self_check_script_on_message, steer_fix_proposal, steer_script_proposal, ImportMode,
};
use crate::sandbox::capabilities::{capability_warnings, parse_capabilities};
use crate::sandbox::db::SandboxDb;
use crate::sandbox::{validate_script, EntryPoint};
use crate::tg::{HistoryQuery, ScriptScope, TgMessage};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{Html, IntoResponse},
    Json,
};
use regex::Regex;
use serde::Deserialize;
use std::sync::Arc;

const INDEX_HTML: &str = include_str!("index.html");

pub async fn index_html() -> Html<&'static str> {
    Html(INDEX_HTML)
}

pub async fn healthz(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    let uptime_secs = state.started_at.elapsed().as_secs();
    let auth = state.auth.status().await;
    let scripts = state.runner.db.list_scripts().await.unwrap_or_default();
    let active_scripts = scripts.iter().filter(|s| s.status == "active").count();
    let draft_scripts = scripts.iter().filter(|s| s.status == "draft").count();
    let pending_proposals = state
        .runner
        .db
        .list_proposals(100)
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.status == "pending")
        .count();
    let pending_fixes = state
        .runner
        .db
        .list_fix_proposals(100)
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|f| f.status == "pending")
        .count();
    let llm_summary = state.runner.db.llm_usage_summary().await.ok();
    let control_status = state.runner.control_bot.status().await;
    let workers_online = state.runner.worker_pool.active_aliases().await;

    match state.runner.db.health_check().await {
        Ok(()) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ok",
                "db": "ok",
                "uptime_secs": uptime_secs,
                "auth": auth,
                "llm_provider": state.runner.llm.provider_name(),
                "llm_model": state.runner.llm.model_name(),
                "llm_configured": state.runner.llm.has_api_key(),
                "anthropic_configured": state.runner.llm.has_anthropic_override(),
                "anthropic_model": state.runner.llm.anthropic_default_model(),
                "control_bot": control_status,
                "worker_bots_online": workers_online,
                "web_search_backend": state.runner.web_search.active_backend_name(),
                "scripts_total": scripts.len(),
                "scripts_active": active_scripts,
                "scripts_draft": draft_scripts,
                "pending_proposals": pending_proposals,
                "pending_fixes": pending_fixes,
                "llm_usage": llm_summary,
            })),
        ),
        Err(err) => {
            tracing::error!(error = %err, "Health check failed");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "status": "degraded",
                    "db": "error",
                    "uptime_secs": uptime_secs,
                })),
            )
        }
    }
}

// ── Headless MTProto Auth Endpoints ──────────────────────────────────────

pub async fn auth_status(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    let summary = state.auth.status().await;
    (StatusCode::OK, Json(serde_json::to_value(summary).unwrap()))
}

#[derive(Deserialize)]
pub struct PhoneBody {
    pub phone: String,
}

pub async fn auth_phone(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<PhoneBody>,
) -> impl IntoResponse {
    match state.auth.request_code(&body.phone).await {
        Ok(summary) => (StatusCode::OK, Json(serde_json::to_value(summary).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct CodeBody {
    pub code: String,
}

pub async fn auth_code(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<CodeBody>,
) -> impl IntoResponse {
    match state.auth.submit_code(&body.code).await {
        Ok(summary) => (StatusCode::OK, Json(serde_json::to_value(summary).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct PasswordBody {
    pub password: String,
}

pub async fn auth_password(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<PasswordBody>,
) -> impl IntoResponse {
    match state.auth.submit_password(&body.password).await {
        Ok(summary) => (StatusCode::OK, Json(serde_json::to_value(summary).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Chats & Forum Topics ─────────────────────────────────────────────────

pub async fn list_chats(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.list_chats().await {
        Ok(chats) => (StatusCode::OK, Json(serde_json::to_value(chats).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn refresh_chats(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.tg.list_dialogs(150).await {
        Ok(chats) => (StatusCode::OK, Json(serde_json::to_value(chats).unwrap())),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct RefreshQuery {
    #[serde(default)]
    pub refresh: bool,
}

pub async fn list_topics(
    State(state): State<Arc<DashboardState>>,
    Path(chat_id): Path<i64>,
    Query(q): Query<RefreshQuery>,
) -> impl IntoResponse {
    if q.refresh {
        if let Err(err) = state.runner.tg.list_forum_topics(chat_id, 100).await {
            tracing::warn!(chat_id, error = %err, "Failed live forum topic fetch; falling back to cache");
        }
    }
    match state.runner.db.list_topics(chat_id).await {
        Ok(topics) => (StatusCode::OK, Json(serde_json::to_value(topics).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Scripts CRUD, Synthesis, Approval & Execution ────────────────────────

pub async fn list_scripts(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.list_scripts().await {
        Ok(scripts) => {
            let mut enriched = Vec::with_capacity(scripts.len());
            for s in scripts {
                let caps = parse_capabilities(&s.capabilities()).unwrap_or_default();
                let warnings = capability_warnings(&caps);
                let scopes = state
                    .runner
                    .db
                    .list_script_scopes(s.id)
                    .await
                    .unwrap_or_default();
                enriched.push(serde_json::json!({
                    "script": s,
                    "capabilities": s.capabilities(),
                    "warnings": warnings,
                    "scopes": scopes,
                }));
            }
            (StatusCode::OK, Json(serde_json::Value::Array(enriched)))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn get_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.get_script(id).await {
        Ok(Some(script)) => {
            let caps = parse_capabilities(&script.capabilities()).unwrap_or_default();
            let warnings = capability_warnings(&caps);
            let revisions = state
                .runner
                .db
                .list_script_revisions(id)
                .await
                .unwrap_or_default();
            let traces = state
                .runner
                .db
                .list_build_traces(Some("script"), Some(id), 30)
                .await
                .unwrap_or_default();
            let scopes = state
                .runner
                .db
                .list_script_scopes(id)
                .await
                .unwrap_or_default();
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "script": script,
                    "capabilities": script.capabilities(),
                    "warnings": warnings,
                    "revisions": revisions,
                    "traces": traces,
                    "scopes": scopes,
                })),
            )
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct GenerateBody {
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub prompt: String,
}

pub async fn generate_script(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<GenerateBody>,
) -> impl IntoResponse {
    if body.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Prompt must not be empty" })),
        );
    }

    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);
    match generate_new_script(
        &state.runner.db,
        &state.runner.llm,
        Some(state.runner.tg.clone()),
        body.chat_id,
        body.thread_id,
        &body.prompt,
        state.runner.config.script_max_writes_per_run,
        &limits,
        state.runner.config.harness_max_attempts,
    )
    .await
    {
        Ok(res) => (StatusCode::CREATED, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Natural-Language Proposals (Propose -> Steer -> Confirm / Deny) ──────

pub async fn list_proposals(
    State(state): State<Arc<DashboardState>>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_proposals(q.limit).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct CreateProposalBody {
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub prompt: String,
    pub reply_to_msg_id: Option<i32>,
    #[serde(default)]
    pub llm_override: Option<String>,
}

pub async fn create_proposal(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<CreateProposalBody>,
) -> impl IntoResponse {
    if body.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Prompt must not be empty" })),
        );
    }
    let active_llm = match state
        .runner
        .llm
        .resolve_for_prompt(&body.prompt, body.llm_override.as_deref())
        .await
    {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };
    let replied_msg = match body.reply_to_msg_id {
        Some(mid) => state
            .runner
            .tg
            .get_message_by_id(body.chat_id, mid)
            .await
            .ok()
            .flatten(),
        None => None,
    };
    match create_script_proposal(
        &state.runner.db,
        &active_llm,
        body.chat_id,
        body.thread_id,
        &body.prompt,
        replied_msg.as_ref(),
    )
    .await
    {
        Ok(mut res) => {
            if let Ok((updated, _)) = discover_relevant_group_samples_for_proposal(
                &state.runner.db,
                &state.runner.tg,
                res.proposal.id,
                None,
                None,
            )
            .await
            {
                res.proposal = updated;
            }
            (StatusCode::CREATED, Json(serde_json::to_value(res).unwrap()))
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct SteerBody {
    pub feedback: String,
    #[serde(default)]
    pub llm_override: Option<String>,
}

pub async fn steer_proposal(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<SteerBody>,
) -> impl IntoResponse {
    if body.feedback.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Steering feedback must not be empty" })),
        );
    }
    let active_llm = match state
        .runner
        .llm
        .resolve_for_prompt(&body.feedback, body.llm_override.as_deref())
        .await
    {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };
    match steer_script_proposal(&state.runner.db, &active_llm, id, &body.feedback, None).await {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn confirm_proposal(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);
    match implement_proposal(
        &state.runner.db,
        &state.runner.llm,
        Some(state.runner.tg.clone()),
        id,
        state.runner.config.script_max_writes_per_run,
        &limits,
        state.runner.config.harness_max_attempts,
    )
    .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn deny_proposal(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.set_proposal_status(id, "denied").await {
        Ok(row) => (StatusCode::OK, Json(serde_json::to_value(row).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct FetchContextBody {
    #[serde(default)]
    pub chat_ids: Vec<i64>,
    #[serde(default)]
    pub query: Option<String>,
}

pub async fn fetch_proposal_context(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<FetchContextBody>,
) -> impl IntoResponse {
    let scopes = if body.chat_ids.is_empty() {
        None
    } else {
        Some(
            body.chat_ids
                .into_iter()
                .map(|cid| ScriptScope {
                    chat_id: cid,
                    thread_id: None,
                })
                .collect(),
        )
    };
    match discover_relevant_group_samples_for_proposal(
        &state.runner.db,
        &state.runner.tg,
        id,
        scopes,
        body.query.as_deref(),
    )
    .await
    {
        Ok((proposal, samples)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "proposal": proposal,
                "samples": samples,
            })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct ApproveContextBody {
    #[serde(default)]
    pub msg_ids: Option<Vec<i32>>,
    #[serde(default)]
    pub refine: bool,
    #[serde(default)]
    pub llm_override: Option<String>,
}

pub async fn approve_proposal_context_api(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<ApproveContextBody>,
) -> impl IntoResponse {
    if body.refine {
        let active_llm = match state
            .runner
            .llm
            .resolve_for_prompt("", body.llm_override.as_deref())
            .await
        {
            Ok(c) => c,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err.to_string() })),
                );
            }
        };
        return match approve_and_refine_proposal_context(
            &state.runner.db,
            &active_llm,
            id,
            body.msg_ids.as_deref(),
        )
        .await
        {
            Ok((res, approved_count)) => (
                StatusCode::OK,
                Json(serde_json::json!({
                    "proposal": res.proposal,
                    "approved_count": approved_count,
                    "refined": true,
                })),
            ),
            Err(err) => (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            ),
        };
    }

    match approve_proposal_context(&state.runner.db, id, body.msg_ids.as_deref()).await {
        Ok((proposal, samples)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "proposal": proposal,
                "approved_count": samples.len(),
                "refined": false,
            })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn deny_proposal_context_api(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match deny_proposal_context(&state.runner.db, id).await {
        Ok(proposal) => (StatusCode::OK, Json(serde_json::to_value(proposal).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Runtime Error Fix Proposals ──────────────────────────────────────────

pub async fn list_fixes(
    State(state): State<Arc<DashboardState>>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_fix_proposals(q.limit).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn accept_fix(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);
    match accept_and_apply_fix_proposal(
        &state.runner.db,
        &state.runner.llm,
        Some(state.runner.tg.clone()),
        id,
        &limits,
        state.runner.config.harness_max_attempts,
    )
    .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn steer_fix(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<SteerBody>,
) -> impl IntoResponse {
    if body.feedback.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Steering hint must not be empty" })),
        );
    }
    match steer_fix_proposal(&state.runner.db, &state.runner.llm, id, &body.feedback).await {
        Ok(row) => (StatusCode::OK, Json(serde_json::to_value(row).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn dismiss_fix(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.set_fix_proposal_status(id, "dismissed").await {
        Ok(row) => (StatusCode::OK, Json(serde_json::to_value(row).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct ReviseBody {
    pub instruction: String,
    #[serde(default)]
    pub llm_override: Option<String>,
    #[serde(default)]
    pub include_sanitized_samples: bool,
}

pub async fn revise_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<ReviseBody>,
) -> impl IntoResponse {
    if body.instruction.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Revision instruction must not be empty" })),
        );
    }
    let active_llm = match state
        .runner
        .llm
        .resolve_for_prompt(&body.instruction, body.llm_override.as_deref())
        .await
    {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let sanitized_samples = if body.include_sanitized_samples {
        match state.runner.db.get_script(id).await {
            Ok(Some(script)) => match discover_and_sanitize_samples_for_script_edit_tier1(
                &state.runner.db,
                &state.runner.tg,
                &state.runner.llm,
                &script,
                None,
                &body.instruction,
                None,
            )
            .await
            {
                Ok(res) => res.samples,
                Err(err) => {
                    tracing::warn!(script_id = id, error = %err, "Tier 1 sample discovery failed during API revise");
                    Vec::new()
                }
            },
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };

    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);
    match revise_existing_script_with_samples(
        &state.runner.db,
        &active_llm,
        Some(state.runner.tg.clone()),
        id,
        &body.instruction,
        None,
        &sanitized_samples,
        &limits,
        state.runner.config.harness_max_attempts,
    )
    .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn list_script_revisions(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.list_script_revisions(id).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct RollbackBody {
    pub version: i64,
}

pub async fn rollback_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<RollbackBody>,
) -> impl IntoResponse {
    match state
        .runner
        .db
        .rollback_script_to_version(id, body.version)
        .await
    {
        Ok(script) => (StatusCode::OK, Json(serde_json::to_value(script).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct ManualUpdateBody {
    pub name: String,
    pub description: String,
    pub code: String,
    pub trigger_kind: String,
    pub cron_expr: Option<String>,
    pub match_regex: Option<String>,
    pub capabilities: Vec<String>,
    pub max_writes_per_run: Option<i64>,
}

pub async fn update_script_manual(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<ManualUpdateBody>,
) -> impl IntoResponse {
    let caps_set = match parse_capabilities(&body.capabilities) {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let normalized_cron = match body.cron_expr.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(expr) => match normalize_and_validate_cron(expr) {
            Ok(c) => Some(c),
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err.to_string() })),
                );
            }
        },
        None => None,
    };

    let clean_regex = match body.match_regex.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(re) => match Regex::new(re) {
            Ok(_) => Some(re.to_string()),
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": format!("Invalid match_regex: {err}") })),
                );
            }
        },
        None => None,
    };

    if let Err(err) = validate_script(&body.code, &body.trigger_kind).await {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        );
    }

    let existing = match state.runner.db.get_script(id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();
    let upd = ScriptUpdate {
        name: body.name.trim().to_string(),
        description: body.description.trim().to_string(),
        prompt: existing.prompt,
        code: body.code,
        trigger_kind: body.trigger_kind.trim().to_lowercase(),
        cron_expr: normalized_cron,
        match_regex: clean_regex,
        capabilities: canonical_caps,
        max_writes_per_run: body
            .max_writes_per_run
            .unwrap_or(existing.max_writes_per_run)
            .clamp(1, 25),
    };

    match state
        .runner
        .db
        .revise_script_with_meta(id, &upd, "Manual code edit", "manual_edit", None, false)
        .await
    {
        Ok(script) => {
            let warnings = capability_warnings(&caps_set);
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "script": script,
                    "warnings": warnings,
                })),
            )
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn approve_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.approve_script(id).await {
        Ok(script) => (StatusCode::OK, Json(serde_json::to_value(script).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn pause_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.set_script_status(id, "paused").await {
        Ok(script) => (StatusCode::OK, Json(serde_json::to_value(script).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct RunQuery {
    #[serde(default)]
    pub dry_run: bool,
}

pub async fn run_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Query(q): Query<RunQuery>,
) -> impl IntoResponse {
    let script = match state.runner.db.get_script(id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    if !q.dry_run && script.status != "active" {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": format!("Script #{id} has status '{}'; approve it before running live (or use dry_run=true)", script.status)
            })),
        );
    }

    let entry = match script.trigger_kind.as_str() {
        "cron" => EntryPoint::OnSchedule,
        "on_message" => EntryPoint::OnMessage,
        _ => EntryPoint::Run,
    };

    let incoming = if entry == EntryPoint::OnMessage {
        let scope = ScriptScope {
            chat_id: script.chat_id,
            thread_id: script.thread_id,
        };
        let recent = state
            .runner
            .tg
            .get_messages(
                &scope,
                HistoryQuery {
                    limit: 10,
                    ..Default::default()
                },
            )
            .await
            .ok()
            .and_then(|msgs| {
                msgs.into_iter()
                    .find(|m| !m.is_forwarded && !is_branded_bot_message(&m.text))
            });
        Some(recent.unwrap_or_else(|| TgMessage {
            id: 1,
            chat_id: script.chat_id,
            thread_id: script.thread_id.unwrap_or(0),
            sender_id: Some(1001),
            sender_name: "SampleUser".into(),
            sender_username: Some("sample".into()),
            sender_is_bot: false,
            text: "Sample dry-run message".into(),
            date_unix: chrono::Utc::now().timestamp(),
            outgoing: false,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        }))
    } else {
        None
    };

    match state
        .runner
        .execute_and_record(
            &script,
            entry,
            if q.dry_run { "web_dry_run" } else { "web_manual" },
            incoming,
            q.dry_run,
        )
        .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct CheckScriptBody {
    pub msg_id: i32,
    #[serde(default)]
    pub chat_id: Option<i64>,
    #[serde(default)]
    pub expected_note: Option<String>,
    #[serde(default)]
    pub llm_override: Option<String>,
}

pub async fn check_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<CheckScriptBody>,
) -> impl IntoResponse {
    let script = match state.runner.db.get_script(id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let active_llm = match state
        .runner
        .llm
        .resolve_for_prompt(
            body.expected_note.as_deref().unwrap_or(""),
            body.llm_override.as_deref(),
        )
        .await
    {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let target_chat_id = body.chat_id.unwrap_or(script.chat_id);
    let target_msg = match state
        .runner
        .tg
        .get_message_by_id(target_chat_id, body.msg_id)
        .await
    {
        Ok(Some(m)) => m,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "error": format!("Message #{} not found in chat {}", body.msg_id, target_chat_id)
                })),
            );
        }
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);
    match self_check_script_on_message(
        &state.runner.db,
        &active_llm,
        state.runner.tg.clone(),
        &script,
        &target_msg,
        body.expected_note.as_deref(),
        &limits,
    )
    .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct AskBody {
    #[serde(default)]
    pub script_id: Option<i64>,
    #[serde(default)]
    pub script_name: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub chat_id: Option<i64>,
    #[serde(default)]
    pub thread_id: Option<i64>,
    pub question: String,
}

pub async fn ask_scripts(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<AskBody>,
) -> impl IntoResponse {
    if body.question.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "Question must not be empty" })),
        );
    }

    let limits = state
        .runner
        .sandbox_limits(state.runner.config.script_job_timeout_secs);

    // Support explicit v2 multi-source scope (`auto`, `chat`, `script`, `db`, `web`)
    if let Some(ref raw_scope) = body.scope {
        let resolved_name = if let Some(ref sn) = body.script_name {
            Some(sn.clone())
        } else if let Some(sid) = body.script_id {
            state
                .runner
                .db
                .get_script(sid)
                .await
                .ok()
                .flatten()
                .map(|s| s.name)
        } else {
            None
        };
        let scope = match raw_scope.trim().to_lowercase().as_str() {
            "chat" => crate::generator::AskScope::Chat,
            "web" => crate::generator::AskScope::Web,
            "script" => match resolved_name {
                Some(n) => crate::generator::AskScope::Script(n),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "error": "script scope requires script_id or script_name" })),
                    );
                }
            },
            "db" => match resolved_name {
                Some(n) => crate::generator::AskScope::Db(n),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "error": "db scope requires script_id or script_name" })),
                    );
                }
            },
            _ => crate::generator::AskScope::Auto,
        };

        return match crate::generator::ask_multi_source(
            &state.runner.db,
            &state.runner.llm,
            Some(state.runner.tg.clone()),
            &state.runner.web_search,
            &limits,
            scope,
            &body.question,
            body.chat_id,
            body.thread_id,
        )
        .await
        {
            Ok((scope_used, res)) => {
                let mut val = serde_json::to_value(res).unwrap();
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("scope_used".into(), serde_json::json!(scope_used));
                }
                (StatusCode::OK, Json(val))
            }
            Err(err) => (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            ),
        };
    }

    match ask_about_scripts(
        &state.runner.db,
        &state.runner.llm,
        Some(state.runner.tg.clone()),
        body.script_id,
        body.chat_id,
        body.thread_id,
        &body.question,
        None,
        &limits,
    )
    .await
    {
        Ok(res) => (StatusCode::OK, Json(serde_json::to_value(res).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct ImportScriptBody {
    pub chat_id: i64,
    #[serde(default)]
    pub thread_id: Option<i64>,
    #[serde(default)]
    pub mode: Option<ImportMode>,
    #[serde(default)]
    pub name: Option<String>,
}

pub async fn import_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<ImportScriptBody>,
) -> impl IntoResponse {
    let mode = body.mode.unwrap_or(ImportMode::Clone);
    match import_script_to_scope(
        &state.runner.db,
        id,
        body.chat_id,
        body.thread_id,
        mode,
        body.name.as_deref(),
    )
    .await
    {
        Ok(res) => {
            let status = match res.mode {
                ImportMode::Shared => StatusCode::OK,
                ImportMode::Clone => StatusCode::CREATED,
            };
            (status, Json(serde_json::to_value(res).unwrap()))
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn delete_script_scope(
    State(state): State<Arc<DashboardState>>,
    Path((id, scope_id)): Path<(i64, i64)>,
) -> impl IntoResponse {
    match state.runner.db.remove_script_scope(id, scope_id).await {
        Ok(true) => {
            let scopes = state
                .runner
                .db
                .list_script_scopes(id)
                .await
                .unwrap_or_default();
            (
                StatusCode::OK,
                Json(serde_json::json!({ "detached": true, "scopes": scopes })),
            )
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("Scope #{scope_id} not found on script #{id}") })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn delete_script(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.delete_script(id).await {
        Ok(true) => {
            let _ = SandboxDb::reset_script_db(&state.runner.config.sandbox_db_dir, id);
            (StatusCode::OK, Json(serde_json::json!({ "deleted": true })))
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Per-Sandbox SQLite DB Explorer ───────────────────────────────────────

pub async fn inspect_script_db(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match SandboxDb::inspect_stats(
        &state.runner.config.sandbox_db_dir,
        id,
        state.runner.config.script_db_max_mb,
    )
    .await
    {
        Ok(stats) => (StatusCode::OK, Json(serde_json::to_value(stats).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct DbQueryBody {
    pub sql: String,
}

pub async fn query_script_db(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<DbQueryBody>,
) -> impl IntoResponse {
    let db = match SandboxDb::open_for_script(
        &state.runner.config.sandbox_db_dir,
        id,
        state.runner.config.script_db_max_mb,
        true,
    )
    .await
    {
        Ok(d) => d,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };
    match db.query(&body.sql, &[], true).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::json!({ "rows": rows }))),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn reset_script_db(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match SandboxDb::reset_script_db(&state.runner.config.sandbox_db_dir, id) {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({ "reset": true }))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Runs & KV Inspector ──────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct LimitQuery {
    #[serde(default = "default_limit")]
    pub limit: i64,
}

fn default_limit() -> i64 {
    25
}

pub async fn list_script_runs(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_script_runs(id, q.limit).await {
        Ok(runs) => (StatusCode::OK, Json(serde_json::to_value(runs).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn list_script_kv(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.kv_list(id, None).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn delete_script_kv(
    State(state): State<Arc<DashboardState>>,
    Path((id, key)): Path<(i64, String)>,
) -> impl IntoResponse {
    match state.runner.db.kv_delete(id, &key).await {
        Ok(deleted) => (StatusCode::OK, Json(serde_json::json!({ "deleted": deleted }))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Build Logs & LLM CoT Traces ──────────────────────────────────────────

#[derive(Deserialize)]
pub struct TraceQuery {
    pub entity_kind: Option<String>,
    pub entity_id: Option<i64>,
    #[serde(default = "default_limit")]
    pub limit: i64,
}

pub async fn list_build_traces(
    State(state): State<Arc<DashboardState>>,
    Query(q): Query<TraceQuery>,
) -> impl IntoResponse {
    match state
        .runner
        .db
        .list_build_traces(q.entity_kind.as_deref(), q.entity_id, q.limit)
        .await
    {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn clear_build_traces(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.clear_build_traces().await {
        Ok(cleared) => (StatusCode::OK, Json(serde_json::json!({ "cleared": cleared }))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── Admin Errors ─────────────────────────────────────────────────────────

pub async fn admin_errors(
    State(state): State<Arc<DashboardState>>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_error_logs(q.limit).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn admin_clear_errors(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.clear_error_logs().await {
        Ok(cleared) => (StatusCode::OK, Json(serde_json::json!({ "cleared": cleared }))),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

// ── v2 Architecture Endpoints: Control Bot, Worker Pool, Runners, Shadow Mode, Confirmations ──

pub async fn control_bot_status(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    let status = state.runner.control_bot.status().await;
    (StatusCode::OK, Json(serde_json::to_value(status).unwrap()))
}

pub async fn list_workers(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.list_worker_bots().await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct UpsertWorkerBody {
    pub alias: String,
    #[serde(default)]
    pub token: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

pub async fn upsert_worker(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<UpsertWorkerBody>,
) -> impl IntoResponse {
    match state
        .runner
        .db
        .upsert_worker_bot(&body.alias, &body.token, body.enabled)
        .await
    {
        Ok(_) => {
            let _ = state.runner.worker_pool.restart_worker(&body.alias).await;
            match state.runner.db.get_worker_bot(&body.alias).await {
                Ok(Some(row)) => (StatusCode::OK, Json(serde_json::to_value(row).unwrap())),
                _ => (StatusCode::OK, Json(serde_json::json!({ "ok": true }))),
            }
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct TestWorkerBody {
    pub token: String,
}

pub async fn test_worker_token(
    State(state): State<Arc<DashboardState>>,
    Json(body): Json<TestWorkerBody>,
) -> impl IntoResponse {
    match state.runner.worker_pool.test_token(&body.token).await {
        Ok(me) => (StatusCode::OK, Json(serde_json::to_value(me).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn delete_worker(
    State(state): State<Arc<DashboardState>>,
    Path(alias): Path<String>,
) -> impl IntoResponse {
    match state.runner.db.delete_worker_bot(&alias).await {
        Ok(deleted) => {
            state.runner.worker_pool.reconcile().await;
            (
                StatusCode::OK,
                Json(serde_json::json!({ "deleted": deleted, "alias": alias })),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct MigrateRunnerBody {
    pub runner: String,
    #[serde(default)]
    pub confirmed_elevated: bool,
}

pub async fn migrate_script_runner(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<MigrateRunnerBody>,
) -> impl IntoResponse {
    let script = match state.runner.db.get_script(id).await {
        Ok(Some(s)) => s,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("Script #{id} not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };

    let target = body.runner.trim();
    let caps = match parse_capabilities(&script.capabilities()) {
        Ok(c) => c,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };
    if let Err(err) = crate::sandbox::capabilities::validate_runner_and_capabilities(target, &caps) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        );
    }

    if let Some(alias) = target.strip_prefix("bot:") {
        if state
            .runner
            .db
            .get_worker_bot(alias)
            .await
            .ok()
            .flatten()
            .is_none()
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": format!("Worker bot 'bot:{alias}' is not registered yet")
                })),
            );
        }
    }

    if target == "userbot:active" && !body.confirmed_elevated {
        return (
            StatusCode::PRECONDITION_REQUIRED,
            Json(serde_json::json!({
                "error": "Elevated confirmation required for userbot:active (pass confirmed_elevated: true)",
                "requires_confirmation": true
            })),
        );
    }

    let shadow_default = target == "userbot:active";
    match state
        .runner
        .db
        .set_script_runner(id, target, shadow_default, target == "userbot:active")
        .await
    {
        Ok(updated) => (StatusCode::OK, Json(serde_json::to_value(updated).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
pub struct ToggleShadowBody {
    pub shadow_mode: bool,
}

pub async fn toggle_script_shadow(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Json(body): Json<ToggleShadowBody>,
) -> impl IntoResponse {
    match state
        .runner
        .db
        .set_script_shadow_mode(id, body.shadow_mode)
        .await
    {
        Ok(updated) => (StatusCode::OK, Json(serde_json::to_value(updated).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn list_script_shadow_outputs(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_shadow_outputs(Some(id), q.limit).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn list_all_shadow_outputs(
    State(state): State<Arc<DashboardState>>,
    Query(q): Query<LimitQuery>,
) -> impl IntoResponse {
    match state.runner.db.list_shadow_outputs(None, q.limit).await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn list_confirmations(State(state): State<Arc<DashboardState>>) -> impl IntoResponse {
    match state.runner.db.list_pending_confirmations().await {
        Ok(rows) => (StatusCode::OK, Json(serde_json::to_value(rows).unwrap())),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}

pub async fn approve_confirmation(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    let conf = match state.runner.db.get_confirmation(id).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("Confirmation #{id} not found") })),
            );
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": err.to_string() })),
            );
        }
    };
    let _ = state.runner.db.resolve_confirmation(id, "approved").await;
    match conf.kind.as_str() {
        "activate_userbot_active" | "migrate_runner_active" => {
            let _ = state
                .runner
                .db
                .set_script_runner(conf.script_id, "userbot:active", true, true)
                .await;
            let _ = state.runner.approve_script(conf.script_id).await;
        }
        "delete_script_data" => {
            let _ = crate::sandbox::db::SandboxDb::reset_script_db(
                &state.runner.config.sandbox_db_dir,
                conf.script_id,
            );
            let _ = state.runner.db.delete_script(conf.script_id).await;
        }
        _ => {}
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({ "approved": true, "id": id, "kind": conf.kind })),
    )
}

pub async fn cancel_confirmation(
    State(state): State<Arc<DashboardState>>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    match state.runner.db.resolve_confirmation(id, "cancelled").await {
        Ok(row) => (StatusCode::OK, Json(serde_json::to_value(row).unwrap())),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err.to_string() })),
        ),
    }
}
