use anyhow::{Context, Result};
use grammers_client::update::Update;
use grammers_client::{Client, SenderPool};
use grammers_mtsender::UpdatesConfiguration;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;
use tgfucina::commands;
use tgfucina::config::{Config, LogFormat};
use tgfucina::dashboard::{self, DashboardState};
use tgfucina::db::Db;
use tgfucina::llm::{AnthropicOverrideConfig, LlmClient};
use tgfucina::runner::Runner;
use tgfucina::scheduler;
use tgfucina::tg::{convert_grammers_message, AuthManager, FileSession, GrammersGateway, TgGateway};
use tgfucina::worker_pool::{convert_bot_message, WorkerEventSink};
use tokio::sync::watch;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    let config = Config::from_env()?;
    init_logging(config.log_format);

    let cli_login_mode = std::env::args().nth(1).as_deref() == Some("login");

    let db = Db::connect(&config.database_url).await?;
    let mut llm = LlmClient::new(
        &config.llm_provider,
        config.llm_model.clone(),
        config.llm_api_key.expose().to_string(),
        config.llm_base_url.clone(),
        config.http_force_ipv4,
    )
    .context("Failed to initialize LLM client")?
    .with_reasoning_effort(config.llm_reasoning_effort.clone());

    if let Some(ref ant_key) = config.anthropic_api_key {
        llm = llm.with_anthropic_override(AnthropicOverrideConfig::new(
            ant_key.expose().to_string(),
            config.anthropic_model.clone(),
            config.anthropic_sonnet_model.clone(),
            config.anthropic_haiku_model.clone(),
            config.anthropic_base_url.clone(),
        ));
        tracing::info!(
            anthropic_default_model = %config.anthropic_model,
            "Secondary Anthropic override enabled (used only on explicit prompt/UI request)"
        );
    }

    if !llm.has_api_key() {
        tracing::warn!(
            provider = llm.provider_name(),
            "LLM_API_KEY is empty — prompt-to-script generation will fail until configured"
        );
    }

    // Open crash-safe 0600 file-backed MTProto session
    let session = Arc::new(FileSession::open(&config.tg_session_path)?);
    let pool = SenderPool::new(Arc::clone(&session), config.tg_api_id);
    let client = Client::new(pool.handle);
    let updates_rx = pool.updates;
    let pool_runner = pool.runner;

    // Drive MTProto network I/O in background
    let pool_task = tokio::spawn(async move {
        pool_runner.run().await;
    });

    if cli_login_mode {
        run_cli_login(&client, config.tg_api_hash.expose()).await?;
        pool_task.abort();
        return Ok(());
    }

    let initially_authorized = client.is_authorized().await.unwrap_or(false);
    let auth_manager = Arc::new(AuthManager::new(
        Some(client.clone()),
        config.tg_api_hash.expose().to_string(),
        initially_authorized,
    ));

    let tg_gateway: Arc<dyn TgGateway> = Arc::new(GrammersGateway::new(
        client.clone(),
        db.clone(),
        config.tg_write_rate_limit_per_min,
    ));

    let started_at = Instant::now();
    let (shutdown_tx, mut shutdown_rx) = watch::channel(None);

    let runner = Runner::new(
        config.clone(),
        db.clone(),
        tg_gateway.clone(),
        llm,
        shutdown_tx,
        started_at,
    );

    // Always start Tailscale Web Dashboard immediately (allows headless MTProto login if unauthorized)
    let dashboard_state = Arc::new(DashboardState {
        runner: runner.clone(),
        auth: auth_manager.clone(),
        started_at,
    });
    let dashboard_bind = config.dashboard_bind;
    tokio::spawn(async move {
        if let Err(err) = dashboard::serve(dashboard_bind, dashboard_state).await {
            tracing::error!(error = %err, "Dashboard server exited with error");
        }
    });

    // Wait until Telegram account is authorized (either existing session or via Web UI /api/auth/*)
    let mut auth_rx = auth_manager.subscribe_authorized();
    if !*auth_rx.borrow() {
        tracing::info!(
            addr = %dashboard_bind,
            "Telegram MTProto session not authorized yet — open the Tailscale dashboard to sign in (or run `tgfucina login`)"
        );
        tokio::select! {
            _ = async {
                while !*auth_rx.borrow() {
                    if auth_rx.changed().await.is_err() {
                        std::future::pending::<()>().await;
                    }
                }
            } => {}
            reason = wait_for_shutdown_signal() => {
                tracing::info!(reason, "Shutdown signal received before authorization");
                pool_task.abort();
                return Ok(());
            }
        }
    }

    let me = tg_gateway.self_user().await?;
    tracing::info!(
        user_id = me.id,
        username = ?me.username,
        "Authorized MTProto userbot session"
    );

    // Cache dialogs once on startup so peers and update states are primed
    if let Err(err) = tg_gateway.list_dialogs(150).await {
        tracing::warn!(error = %err, "Initial dialog refresh failed");
    }

    // Initialize Control Bot (Threaded DM Interface, 6 dedicated owner topics)
    runner.control_bot.initialize(me.id).await;
    let control_bot_id = runner.control_bot.bot_id().await;

    // Initialize Worker Bot Pool (`bot:<alias>`) — shares getUpdates stream if same token as Control Bot
    runner
        .worker_pool
        .set_shared_control_bot_id(control_bot_id)
        .await;
    runner.worker_pool.set_sink(runner.clone()).await;
    runner
        .worker_pool
        .seed_and_start_all(&config.worker_bots_env)
        .await;

    if runner.control_bot.is_configured() {
        let cb_runner = runner.clone();
        let owner_uid = me.id;
        tokio::spawn(async move {
            let mut offset: i64 = 0;
            loop {
                match cb_runner.control_bot.poll_updates(offset).await {
                    Ok(updates) => {
                        for upd in updates {
                            offset = upd.update_id + 1;
                            // Multiplex group/channel updates to WorkerPool when sharing token with Control Bot
                            if let Some(cb_bot_id) = cb_runner.control_bot.bot_id().await {
                                if let Some(alias) =
                                    cb_runner.worker_pool.alias_for_bot_id(cb_bot_id).await
                                {
                                    if let Some(ref msg) = upd.message {
                                        if msg.chat.id != owner_uid {
                                            if !msg.is_forwarded()
                                                && !msg
                                                    .from
                                                    .as_ref()
                                                    .is_some_and(|u| u.id == cb_bot_id)
                                            {
                                                let tg_msg = convert_bot_message(msg);
                                                cb_runner.on_worker_message(&alias, tg_msg).await;
                                            }
                                            continue;
                                        }
                                    }
                                    if let Some(ref cb) = upd.callback_query {
                                        if cb
                                            .message
                                            .as_ref()
                                            .is_some_and(|m| m.chat.id != owner_uid)
                                        {
                                            cb_runner.on_worker_callback(&alias, cb.clone()).await;
                                            continue;
                                        }
                                    }
                                }
                            }
                            commands::handle_control_bot_update(&cb_runner, upd).await;
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "Control Bot getUpdates error; retrying in 5s");
                        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                    }
                }
            }
        });
    }

    // Start cron scheduler & maintenance tasks
    scheduler::spawn_background_tasks(runner.clone());

    // Notify Control Bot (or Saved Messages fallback) that tgfucina is online
    commands::notify_online(&runner).await;

    // Stream MTProto updates until shutdown signal or .restart command
    let mut stream = client
        .stream_updates(
            updates_rx,
            UpdatesConfiguration { catch_up: false },
        )
        .await
        .map_err(|e| anyhow::anyhow!("Failed to start MTProto update stream: {e}"))?;

    tracing::info!("MTProto update stream active");

    let shutdown_reason: String = loop {
        tokio::select! {
            upd = stream.next() => {
                match upd {
                    Ok(Update::NewMessage(msg)) => {
                        let converted = convert_grammers_message(&msg);
                        let runner_clone = runner.clone();
                        let self_id = me.id;
                        tokio::spawn(async move {
                            runner_clone.handle_incoming_message(converted, self_id).await;
                        });
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(error = %err, "Error reading MTProto update");
                        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    }
                }
            }
            reason = wait_for_shutdown_signal() => {
                break reason.to_string();
            }
            reason = wait_for_admin_shutdown(&mut shutdown_rx) => {
                break reason;
            }
        }
    };

    tracing::info!(reason = %shutdown_reason, "Shutting down tgfucina cleanly");
    if let Err(err) = stream.sync_update_state().await {
        tracing::warn!(error = %err, "Failed syncing MTProto update state on shutdown");
    }
    commands::notify_offline(&runner, &shutdown_reason).await;
    pool_task.abort();
    Ok(())
}

async fn run_cli_login(client: &Client, api_hash: &str) -> Result<()> {
    if client.is_authorized().await? {
        let me = client.get_me().await?;
        println!(
            "Already authorized as {} (id={})",
            me.first_name().unwrap_or("User"),
            me.id().bot_api_dialog_id().unwrap_or(0)
        );
        return Ok(());
    }

    let phone = prompt_line("Enter your Telegram phone number (with country code, e.g. +15551234567): ")?;
    let token = client.request_login_code(&phone, api_hash).await?;
    let code = prompt_line("Enter the login code Telegram sent you: ")?;

    match client.sign_in(&token, &code).await {
        Ok(user) => {
            println!(
                "Signed in as {}!",
                user.first_name().unwrap_or("User")
            );
            Ok(())
        }
        Err(grammers_client::SignInError::PasswordRequired(pw_token)) => {
            let hint = pw_token.hint().unwrap_or("none");
            let pw = prompt_line(&format!("Enter your 2FA password (hint: {hint}): "))?;
            let user = client.check_password(pw_token, pw.as_bytes()).await?;
            println!(
                "Signed in with 2FA as {}!",
                user.first_name().unwrap_or("User")
            );
            Ok(())
        }
        Err(err) => Err(anyhow::anyhow!("Sign-in failed: {err}")),
    }
}

fn prompt_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

async fn wait_for_admin_shutdown(rx: &mut watch::Receiver<Option<String>>) -> String {
    loop {
        if let Some(reason) = rx.borrow().clone() {
            return reason;
        }
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

async fn wait_for_shutdown_signal() -> &'static str {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("Failed to register SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => "SIGINT (Ctrl+C)",
            _ = sigterm.recv() => "SIGTERM (container stop/restart)",
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        "SIGINT (Ctrl+C)"
    }
}

fn init_logging(format: LogFormat) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("tgfucina=info,grammers=warn,tower_http=info"));

    match format {
        LogFormat::Json => {
            tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer().json().flatten_event(true))
                .init();
        }
        LogFormat::Pretty => {
            tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer().compact())
                .init();
        }
    }
}
