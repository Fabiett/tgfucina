pub mod api;

use crate::runner::Runner;
use crate::tg::AuthManager;
use axum::{
    routing::{delete, get, post},
    Router,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;
use tower_http::trace::TraceLayer;

pub struct DashboardState {
    pub runner: Arc<Runner>,
    pub auth: Arc<AuthManager>,
    pub started_at: Instant,
}

pub fn build_router(state: Arc<DashboardState>) -> Router {
    Router::new()
        .route("/", get(api::index_html))
        .route("/admin/errors", get(api::index_html))
        .route("/healthz", get(api::healthz))
        .route("/api/auth/status", get(api::auth_status))
        .route("/api/auth/phone", post(api::auth_phone))
        .route("/api/auth/code", post(api::auth_code))
        .route("/api/auth/password", post(api::auth_password))
        .route("/api/chats", get(api::list_chats))
        .route("/api/chats/refresh", post(api::refresh_chats))
        .route("/api/chats/{chat_id}/topics", get(api::list_topics))
        .route("/api/proposals", get(api::list_proposals).post(api::create_proposal))
        .route("/api/proposals/{id}/steer", post(api::steer_proposal))
        .route("/api/proposals/{id}/confirm", post(api::confirm_proposal))
        .route("/api/proposals/{id}/deny", post(api::deny_proposal))
        .route("/api/proposals/{id}/context/fetch", post(api::fetch_proposal_context))
        .route("/api/proposals/{id}/context/approve", post(api::approve_proposal_context_api))
        .route("/api/proposals/{id}/context/deny", post(api::deny_proposal_context_api))
        .route("/api/fixes", get(api::list_fixes))
        .route("/api/fixes/{id}/accept", post(api::accept_fix))
        .route("/api/fixes/{id}/steer", post(api::steer_fix))
        .route("/api/fixes/{id}/dismiss", post(api::dismiss_fix))
        .route("/api/scripts", get(api::list_scripts))
        .route("/api/scripts/generate", post(api::generate_script))
        .route(
            "/api/scripts/{id}",
            get(api::get_script)
                .put(api::update_script_manual)
                .delete(api::delete_script),
        )
        .route("/api/scripts/{id}/revise", post(api::revise_script))
        .route("/api/scripts/{id}/import", post(api::import_script))
        .route("/api/scripts/{id}/runner", post(api::migrate_script_runner))
        .route("/api/scripts/{id}/shadow", post(api::toggle_script_shadow))
        .route("/api/scripts/{id}/shadow-outputs", get(api::list_script_shadow_outputs))
        .route("/api/shadow-outputs", get(api::list_all_shadow_outputs))
        .route("/api/control-bot", get(api::control_bot_status))
        .route("/api/workers", get(api::list_workers).post(api::upsert_worker))
        .route("/api/workers/test", post(api::test_worker_token))
        .route("/api/workers/{alias}", delete(api::delete_worker))
        .route("/api/confirmations", get(api::list_confirmations))
        .route("/api/confirmations/{id}/approve", post(api::approve_confirmation))
        .route("/api/confirmations/{id}/cancel", post(api::cancel_confirmation))
        .route(
            "/api/scripts/{id}/scopes/{scope_id}",
            delete(api::delete_script_scope),
        )
        .route("/api/scripts/{id}/revisions", get(api::list_script_revisions))
        .route("/api/scripts/{id}/rollback", post(api::rollback_script))
        .route("/api/scripts/{id}/approve", post(api::approve_script))
        .route("/api/scripts/{id}/pause", post(api::pause_script))
        .route("/api/scripts/{id}/run", post(api::run_script))
        .route("/api/scripts/{id}/check", post(api::check_script))
        .route("/api/ask", post(api::ask_scripts))
        .route("/api/scripts/{id}/runs", get(api::list_script_runs))
        .route("/api/scripts/{id}/kv", get(api::list_script_kv))
        .route("/api/scripts/{id}/kv/{key}", delete(api::delete_script_kv))
        .route("/api/scripts/{id}/db", get(api::inspect_script_db))
        .route("/api/scripts/{id}/db/query", post(api::query_script_db))
        .route("/api/scripts/{id}/db/reset", post(api::reset_script_db))
        .route("/api/traces", get(api::list_build_traces))
        .route("/api/traces/clear", post(api::clear_build_traces))
        .route("/api/admin/errors", get(api::admin_errors))
        .route("/api/admin/errors/clear", post(api::admin_clear_errors))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

pub async fn serve(bind: SocketAddr, state: Arc<DashboardState>) -> anyhow::Result<()> {
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(addr = %bind, "tgfucina Tailscale dashboard listening");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::db::{Db, NewScript};
    use crate::llm::LlmClient;
    use crate::tg::MockTgGateway;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tokio::sync::watch;
    use tower::ServiceExt;

    #[tokio::test]
    async fn dashboard_routes_and_approval_flow_work() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm =
            LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let started_at = Instant::now();
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, started_at);
        let auth = Arc::new(AuthManager::new(None, "hash".into(), false));

        let script = db
            .create_script(&NewScript {
                name: "hello-board".into(),
                description: "Posts greeting".into(),
                prompt: "Say hello".into(),
                code: "async function run(ctx) { await tg.sendMessage('Hi!'); }".into(),
                chat_id: -10099,
                thread_id: Some(5),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["send_message".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();

        let state = Arc::new(DashboardState {
            runner,
            auth,
            started_at,
        });
        let app = build_router(state);

        // /healthz
        let res = app
            .clone()
            .oneshot(Request::builder().uri("/healthz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // Live run on draft script must be rejected (409 Conflict)
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/run", script.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::CONFLICT);

        // Dry run on draft script succeeds and simulates action
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/run?dry_run=true", script.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["ok"], true);
        assert_eq!(json["dry_run"], true);
        assert!(tg.state.lock().await.sent_actions.is_empty());

        // Approve then live run succeeds and calls MockTgGateway
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/approve", script.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/run", script.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(tg.state.lock().await.sent_actions.len(), 1);

        // Import script in SHARED mode attaches channel to the SAME script & sandbox
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/import", script.id))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"chat_id":-100777,"thread_id":12,"mode":"shared"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "shared");
        assert_eq!(json["script"]["id"], script.id);
        assert_eq!(json["scopes"].as_array().unwrap().len(), 2);
        let extra_scope_id = json["scopes"][1]["id"].as_i64().unwrap();

        // Detach the extra shared scope
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/scripts/{}/scopes/{}", script.id, extra_scope_id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // Import script in default CLONE mode creates a fresh draft instance locked to another channel
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/scripts/{}/import", script.id))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"chat_id":-100888,"thread_id":null,"name":"hello-other-channel"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::CREATED);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "clone");
        assert_eq!(json["script"]["chat_id"], -100888);
        assert_eq!(json["script"]["status"], "draft");
        assert_eq!(json["script"]["name"], "hello-other-channel");
        assert_eq!(json["source_script_id"], script.id);
    }
}
