use crate::tg::types::{AuthStateSummary, TgUser};
use anyhow::{anyhow, bail, Result};
use grammers_client::client::{LoginToken, PasswordToken};
use grammers_client::{Client, SignInError};
use tokio::sync::{watch, Mutex};

enum PendingAuth {
    None,
    AwaitingCode { phone: String, token: LoginToken },
    AwaitingPassword { token: PasswordToken },
}

/// Coordinates headless MTProto login from either CLI or the Tailscale Web Dashboard.
pub struct AuthManager {
    client: Option<Client>,
    api_hash: String,
    pending: Mutex<PendingAuth>,
    authorized_tx: watch::Sender<bool>,
    authorized_rx: watch::Receiver<bool>,
}

impl AuthManager {
    pub fn new(client: Option<Client>, api_hash: String, initially_authorized: bool) -> Self {
        let (authorized_tx, authorized_rx) = watch::channel(initially_authorized);
        Self {
            client,
            api_hash,
            pending: Mutex::new(PendingAuth::None),
            authorized_tx,
            authorized_rx,
        }
    }

    pub fn subscribe_authorized(&self) -> watch::Receiver<bool> {
        self.authorized_rx.clone()
    }

    pub async fn status(&self) -> AuthStateSummary {
        let Some(client) = &self.client else {
            return AuthStateSummary::Disconnected;
        };

        if let Ok(true) = client.is_authorized().await {
            let _ = self.authorized_tx.send(true);
            if let Ok(me) = client.get_me().await {
                return AuthStateSummary::Authorized {
                    user: user_from_grammers(&me),
                };
            }
        }

        let guard = self.pending.lock().await;
        match &*guard {
            PendingAuth::AwaitingCode { phone, .. } => AuthStateSummary::AwaitingCode {
                phone: phone.clone(),
            },
            PendingAuth::AwaitingPassword { token } => AuthStateSummary::AwaitingPassword {
                hint: token.hint().map(str::to_string),
            },
            PendingAuth::None => AuthStateSummary::Unauthorized,
        }
    }

    pub async fn request_code(&self, phone: &str) -> Result<AuthStateSummary> {
        let client = self
            .client
            .as_ref()
            .ok_or_else(|| anyhow!("MTProto client is not connected"))?;
        let phone = phone.trim().to_string();
        if phone.is_empty() {
            bail!("Phone number is required (include country code, e.g. +15551234567)");
        }

        let token = client
            .request_login_code(&phone, &self.api_hash)
            .await
            .map_err(|e| anyhow!("Failed to request login code: {e}"))?;

        let mut guard = self.pending.lock().await;
        *guard = PendingAuth::AwaitingCode {
            phone: phone.clone(),
            token,
        };
        Ok(AuthStateSummary::AwaitingCode { phone })
    }

    pub async fn submit_code(&self, code: &str) -> Result<AuthStateSummary> {
        let client = self
            .client
            .as_ref()
            .ok_or_else(|| anyhow!("MTProto client is not connected"))?;
        let code = code.trim();
        if code.is_empty() {
            bail!("Login code is required");
        }

        let mut guard = self.pending.lock().await;
        let PendingAuth::AwaitingCode { phone, token } =
            std::mem::replace(&mut *guard, PendingAuth::None)
        else {
            bail!("No pending login code request; submit phone number first");
        };

        match client.sign_in(&token, code).await {
            Ok(user) => {
                let _ = self.authorized_tx.send(true);
                Ok(AuthStateSummary::Authorized {
                    user: user_from_grammers(&user),
                })
            }
            Err(SignInError::PasswordRequired(pw_token)) => {
                let hint = pw_token.hint().map(str::to_string);
                *guard = PendingAuth::AwaitingPassword { token: pw_token };
                Ok(AuthStateSummary::AwaitingPassword { hint })
            }
            Err(SignInError::InvalidCode) => {
                *guard = PendingAuth::AwaitingCode { phone, token };
                bail!("Invalid Telegram login code")
            }
            Err(err) => bail!("Sign-in failed: {err}"),
        }
    }

    pub async fn submit_password(&self, password: &str) -> Result<AuthStateSummary> {
        let client = self
            .client
            .as_ref()
            .ok_or_else(|| anyhow!("MTProto client is not connected"))?;

        let mut guard = self.pending.lock().await;
        let PendingAuth::AwaitingPassword { token } =
            std::mem::replace(&mut *guard, PendingAuth::None)
        else {
            bail!("No pending 2FA password prompt");
        };

        match client.check_password(token, password.as_bytes()).await {
            Ok(user) => {
                let _ = self.authorized_tx.send(true);
                Ok(AuthStateSummary::Authorized {
                    user: user_from_grammers(&user),
                })
            }
            Err(SignInError::InvalidPassword(pw_token)) => {
                *guard = PendingAuth::AwaitingPassword { token: pw_token };
                bail!("Invalid 2FA password")
            }
            Err(err) => bail!("2FA authentication failed: {err}"),
        }
    }
}

pub fn user_from_grammers(user: &grammers_client::peer::User) -> TgUser {
    TgUser {
        id: user.id().bot_api_dialog_id().unwrap_or(0),
        first_name: user.first_name().unwrap_or("").to_string(),
        last_name: user.last_name().map(str::to_string),
        username: user.username().map(str::to_string),
        is_bot: user.is_bot(),
    }
}
