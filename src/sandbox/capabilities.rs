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
    DeleteMessage,
    KvStorage,
    LlmCall,
}

impl Capability {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "read_history" => Some(Self::ReadHistory),
            "send_message" => Some(Self::SendMessage),
            "react" => Some(Self::React),
            "delete_message" => Some(Self::DeleteMessage),
            "kv_storage" => Some(Self::KvStorage),
            "llm_call" => Some(Self::LlmCall),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ReadHistory => "read_history",
            Self::SendMessage => "send_message",
            Self::React => "react",
            Self::DeleteMessage => "delete_message",
            Self::KvStorage => "kv_storage",
            Self::LlmCall => "llm_call",
        }
    }

    pub fn is_high_privilege(&self) -> bool {
        matches!(self, Self::DeleteMessage | Self::LlmCall)
    }

    pub fn warning_note(&self) -> Option<&'static str> {
        match self {
            Self::DeleteMessage => {
                Some("HIGH PRIVILEGE: Script can permanently delete messages in the target chat/topic.")
            }
            Self::LlmCall => {
                Some("EXPLICIT AI COST: Script can invoke llm.complete() using the server LLM key (daily budget-capped and logged on every call).")
            }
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
pub fn parse_capabilities(raw: &[String]) -> Result<BTreeSet<Capability>> {
    let mut set = BTreeSet::new();
    for item in raw {
        let Some(cap) = Capability::parse(item) else {
            bail!("Unknown capability '{item}'. Allowed: read_history, send_message, react, delete_message, kv_storage, llm_call");
        };
        set.insert(cap);
    }
    Ok(set)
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
    fn parses_and_flags_high_privilege_capabilities() {
        let caps = parse_capabilities(&[
            "read_history".into(),
            "llm_call".into(),
            "delete_message".into(),
        ])
        .unwrap();
        assert!(caps.contains(&Capability::LlmCall));
        assert_eq!(capability_warnings(&caps).len(), 2);
        assert!(parse_capabilities(&["shell_exec".into()]).is_err());
    }
}
