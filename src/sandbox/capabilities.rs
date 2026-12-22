use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    ReadHistory,
    SendMessage,
    React,
    NotifyOwner,
    KvStorage,
    DbStorage,
    LlmCall,
}

impl Capability {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "read_history" => Some(Self::ReadHistory),
            "send_message" => Some(Self::SendMessage),
            "react" => Some(Self::React),
            "notify_owner" | "notify" => Some(Self::NotifyOwner),
            "kv_storage" => Some(Self::KvStorage),
            "db_storage" => Some(Self::DbStorage),
            "llm_call" => Some(Self::LlmCall),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ReadHistory => "read_history",
            Self::SendMessage => "send_message",
            Self::React => "react",
            Self::NotifyOwner => "notify_owner",
            Self::KvStorage => "kv_storage",
            Self::DbStorage => "db_storage",
            Self::LlmCall => "llm_call",
        }
    }

    pub fn is_high_privilege(&self) -> bool {
        matches!(self, Self::LlmCall)
    }

    pub fn warning_note(&self) -> Option<&'static str> {
        match self {
            Self::LlmCall => Some(
                "EXPLICIT AI COST: Script can invoke llm.complete() using the server LLM key (daily budget-capped and logged on every call).",
            ),
            _ => None,
        }
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validates and deduplicates raw capability strings into canonical sorted names.
/// Permanently rejects `delete_message` (non-impersonation / safety invariant).
pub fn parse_capabilities(raw: &[String]) -> Result<BTreeSet<Capability>> {
    let mut set = BTreeSet::new();
    for item in raw {
        if item.trim().eq_ignore_ascii_case("delete_message") {
            bail!(
                "Capability 'delete_message' is permanently forbidden: tgfucina cannot delete messages on your behalf."
            );
        }
        let Some(cap) = Capability::parse(item) else {
            bail!(
                "Unknown capability '{item}'. Allowed: read_history, send_message, react, notify_owner, kv_storage, db_storage, llm_call"
            );
        };
        set.insert(cap);
    }
    Ok(set)
}

/// Validates runner identifier (`userbot:silent`, `userbot:active`, or `bot:<alias>`)
/// and ensures its capabilities satisfy the runner's mandatory guardrails.
pub fn validate_runner_and_capabilities(
    runner: &str,
    caps: &BTreeSet<Capability>,
) -> Result<()> {
    let trimmed = runner.trim();
    match trimmed {
        "userbot:silent" => {
            if caps.contains(&Capability::SendMessage) || caps.contains(&Capability::React) {
                bail!(
                    "Runner 'userbot:silent' is passive-only and cannot grant 'send_message' or 'react' capabilities (use 'notify_owner' for private Control Bot alerts, or choose 'bot:<alias>' / 'userbot:active')."
                );
            }
            Ok(())
        }
        "userbot:active" => Ok(()),
        other => {
            if let Some(alias) = other.strip_prefix("bot:") {
                if !alias.is_empty()
                    && alias
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    return Ok(());
                }
            }
            bail!(
                "Invalid runner '{other}'. Expected 'userbot:silent', 'userbot:active', or 'bot:<alias>'."
            );
        }
    }
}

pub fn capability_warnings(caps: &BTreeSet<Capability>) -> Vec<String> {
    caps.iter()
        .filter_map(|c| c.warning_note().map(str::to_string))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_capabilities_and_forbids_delete_message() {
        let caps = parse_capabilities(&[
            "read_history".into(),
            "db_storage".into(),
            "llm_call".into(),
            "react".into(),
        ])
        .unwrap();
        assert!(caps.contains(&Capability::DbStorage));
        assert!(caps.contains(&Capability::LlmCall));
        assert_eq!(capability_warnings(&caps).len(), 1);
        assert!(parse_capabilities(&["delete_message".into()]).is_err());
        assert!(parse_capabilities(&["shell_exec".into()]).is_err());
    }
}
