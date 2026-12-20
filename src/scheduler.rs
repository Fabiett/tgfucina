use crate::runner::Runner;
use crate::sandbox::EntryPoint;
use chrono::Utc;
use std::sync::Arc;
use std::time::Duration;

/// Spawns the background cron scheduler and periodic maintenance pruning tasks.
pub fn spawn_background_tasks(runner: Arc<Runner>) {
    // 1. Cron scheduler tick (every 15 seconds)
    let sched_runner = runner.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(15));
        loop {
            interval.tick().await;
            if let Err(err) = run_due_jobs(&sched_runner).await {
                tracing::warn!(error = %err, "Cron scheduler tick encountered an error");
            }
        }
    });

    // 2. Hourly pruning of script_runs older than 30 days
    let prune_db = runner.db.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3600));
        loop {
            interval.tick().await;
            match prune_db.prune_old_runs(30).await {
                Ok(n) if n > 0 => tracing::info!(pruned = n, "Pruned expired script run logs"),
                Err(err) => tracing::warn!(error = %err, "Failed periodic script_runs prune"),
                _ => {}
            }
        }
    });
}

pub async fn run_due_jobs(runner: &Arc<Runner>) -> anyhow::Result<usize> {
    let now = Utc::now().to_rfc3339();
    let due = runner.db.list_due_cron_scripts(&now).await?;
    let count = due.len();
    for script in due {
        tracing::info!(script_id = script.id, name = %script.name, "Triggering scheduled cron script");
        if let Err(err) = runner
            .execute_and_record(&script, EntryPoint::OnSchedule, "cron", None, false)
            .await
        {
            tracing::warn!(script_id = script.id, error = %err, "Scheduled cron execution failed");
        }
    }
    Ok(count)
}
