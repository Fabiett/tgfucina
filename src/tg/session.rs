use anyhow::{Context, Result};
use grammers_session::types::{ChannelState, DcOption, PeerId, PeerInfo, UpdateState, UpdatesState};
use grammers_session::{BoxFuture, Session, SessionData};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Serialize, Deserialize)]
struct PersistedSession {
    home_dc: i32,
    dc_options: Vec<DcOption>,
    peer_infos: Vec<PeerInfo>,
    updates_state: UpdatesState,
}

impl From<&SessionData> for PersistedSession {
    fn from(s: &SessionData) -> Self {
        Self {
            home_dc: s.home_dc,
            dc_options: s.dc_options.values().cloned().collect(),
            peer_infos: s.peer_infos.values().cloned().collect(),
            updates_state: s.updates_state.clone(),
        }
    }
}

impl From<PersistedSession> for SessionData {
    fn from(p: PersistedSession) -> Self {
        let mut dc_options: HashMap<i32, DcOption> = SessionData::default().dc_options;
        for opt in p.dc_options {
            dc_options.insert(opt.id, opt);
        }
        let mut peer_infos = HashMap::new();
        for info in p.peer_infos {
            peer_infos.insert(info.id(), info);
        }
        Self {
            home_dc: p.home_dc,
            dc_options,
            peer_infos,
            updates_state: p.updates_state,
        }
    }
}

/// Crash-safe, JSON-backed `grammers_session::Session` that persists atomically with `0600` permissions.
/// Avoids native `sqlite3` link conflicts with `sqlx`'s `libsqlite3-sys`.
pub struct FileSession {
    path: PathBuf,
    data: Mutex<SessionData>,
}

#[derive(Debug)]
pub enum FileSessionError {
    Poisoned,
    Io(String),
}

impl std::error::Error for FileSessionError {}

impl fmt::Display for FileSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Poisoned => write!(f, "session mutex poisoned"),
            Self::Io(e) => write!(f, "session persistence error: {e}"),
        }
    }
}

impl FileSession {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create parent directory for {}", path.display())
                })?;
            }
        }

        let data = if path.exists() {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("Failed to read session file {}", path.display()))?;
            if raw.trim().is_empty() {
                SessionData::default()
            } else {
                let persisted: PersistedSession = serde_json::from_str(&raw)
                    .with_context(|| format!("Failed to parse session JSON at {}", path.display()))?;
                SessionData::from(persisted)
            }
        } else {
            SessionData::default()
        };

        Ok(Self {
            path,
            data: Mutex::new(data),
        })
    }

    fn save_locked(&self, data: &SessionData) -> Result<(), FileSessionError> {
        let persisted = PersistedSession::from(data);
        let serialized = serde_json::to_vec(&persisted)
            .map_err(|e| FileSessionError::Io(format!("serialize failed: {e}")))?;

        let tmp_path = self.path.with_extension("session.tmp");
        write_private_file(&tmp_path, &serialized)
            .map_err(|e| FileSessionError::Io(format!("write tmp failed: {e}")))?;
        fs::rename(&tmp_path, &self.path)
            .map_err(|e| FileSessionError::Io(format!("atomic rename failed: {e}")))?;
        Ok(())
    }
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::write(path, bytes)
    }
}

impl Session for FileSession {
    type Error = FileSessionError;

    fn home_dc_id(&self) -> Result<i32, Self::Error> {
        let guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
        Ok(guard.home_dc)
    }

    fn set_home_dc_id(&self, dc_id: i32) -> BoxFuture<'_, Result<(), Self::Error>> {
        Box::pin(async move {
            let mut guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            guard.home_dc = dc_id;
            self.save_locked(&guard)
        })
    }

    fn dc_option(&self, dc_id: i32) -> Result<Option<DcOption>, Self::Error> {
        let guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
        Ok(guard.dc_options.get(&dc_id).cloned())
    }

    fn set_dc_option(&self, dc_option: &DcOption) -> BoxFuture<'_, Result<(), Self::Error>> {
        let dc_option = dc_option.clone();
        Box::pin(async move {
            let mut guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            guard.dc_options.insert(dc_option.id, dc_option);
            self.save_locked(&guard)
        })
    }

    fn peer(&self, peer: PeerId) -> BoxFuture<'_, Result<Option<PeerInfo>, Self::Error>> {
        Box::pin(async move {
            let guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            Ok(guard.peer_infos.get(&peer).cloned())
        })
    }

    fn cache_peer(&self, peer: PeerInfo) -> BoxFuture<'_, Result<(), Self::Error>> {
        Box::pin(async move {
            let mut guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            guard
                .peer_infos
                .entry(peer.id())
                .or_insert_with(|| peer.clone())
                .extend_info(&peer);
            self.save_locked(&guard)
        })
    }

    fn updates_state(&self) -> BoxFuture<'_, Result<UpdatesState, Self::Error>> {
        Box::pin(async move {
            let guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            Ok(guard.updates_state.clone())
        })
    }

    fn set_update_state(&self, update: UpdateState) -> BoxFuture<'_, Result<(), Self::Error>> {
        Box::pin(async move {
            let mut guard = self.data.lock().map_err(|_| FileSessionError::Poisoned)?;
            match update {
                UpdateState::All(updates_state) => {
                    guard.updates_state = updates_state;
                }
                UpdateState::Primary { pts, date, seq } => {
                    guard.updates_state.pts = pts;
                    guard.updates_state.date = date;
                    guard.updates_state.seq = seq;
                }
                UpdateState::Secondary { qts } => {
                    guard.updates_state.qts = qts;
                }
                UpdateState::Channel { id, pts } => {
                    guard.updates_state.channels.retain(|c| c.id != id);
                    guard.updates_state.channels.push(ChannelState { id, pts });
                }
            }
            self.save_locked(&guard)
        })
    }
}
