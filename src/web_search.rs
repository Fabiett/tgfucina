use crate::config::Config;
use crate::format::truncate_chars;
use anyhow::{bail, Context, Result};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSearchOutput {
    pub backend: String,
    pub query: String,
    pub hits: Vec<WebSearchHit>,
}

#[derive(Clone)]
pub struct WebSearchClient {
    http: Client,
    searxng_url: Option<String>,
    brave_api_key: Option<String>,
    tavily_api_key: Option<String>,
}

impl WebSearchClient {
    pub fn from_config(cfg: &Config) -> Self {
        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(6))
            .timeout(Duration::from_secs(12))
            .user_agent("tgfucina/0.2 (+https://github.com/Fabiett/tgfucina)");
        if cfg.http_force_ipv4 {
            builder = builder.local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        }
        let http = builder.build().unwrap_or_else(|_| Client::new());
        Self {
            http,
            searxng_url: cfg.searxng_url.clone(),
            brave_api_key: cfg
                .brave_search_api_key
                .as_ref()
                .map(|s| s.expose().to_string()),
            tavily_api_key: cfg.tavily_api_key.as_ref().map(|s| s.expose().to_string()),
        }
    }

    pub fn with_searxng(url: impl Into<String>) -> Self {
        Self {
            http: Client::new(),
            searxng_url: Some(url.into().trim_end_matches('/').to_string()),
            brave_api_key: None,
            tavily_api_key: None,
        }
    }

    pub fn active_backend_name(&self) -> &'static str {
        if self.searxng_url.is_some() {
            "searxng"
        } else if self.brave_api_key.is_some() {
            "brave"
        } else if self.tavily_api_key.is_some() {
            "tavily"
        } else {
            "duckduckgo_lite"
        }
    }

    pub async fn search(&self, query: &str, max_results: usize) -> Result<WebSearchOutput> {
        let q = query.trim();
        if q.is_empty() {
            bail!("Search query must not be empty");
        }
        let limit = max_results.clamp(1, 10);

        if let Some(ref base) = self.searxng_url {
            return self.search_searxng(base, q, limit).await;
        }
        if let Some(ref key) = self.brave_api_key {
            return self.search_brave(key, q, limit).await;
        }
        if let Some(ref key) = self.tavily_api_key {
            return self.search_tavily(key, q, limit).await;
        }
        self.search_ddg_lite(q, limit).await
    }

    async fn search_searxng(
        &self,
        base_url: &str,
        query: &str,
        limit: usize,
    ) -> Result<WebSearchOutput> {
        let url = format!("{}/search", base_url.trim_end_matches('/'));
        let resp = self
            .http
            .get(&url)
            .query(&[("q", query), ("format", "json")])
            .send()
            .await
            .with_context(|| format!("SearXNG request failed at {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "SearXNG returned HTTP {status}: {}",
                truncate_chars(&body, 200)
            );
        }
        let parsed: serde_json::Value =
            serde_json::from_str(&body).context("Invalid JSON from SearXNG")?;
        let mut hits = Vec::new();
        if let Some(arr) = parsed.get("results").and_then(|v| v.as_array()) {
            for item in arr.iter().take(limit) {
                let title = item
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let link = item
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let snippet = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if !title.is_empty() && !link.is_empty() {
                    hits.push(WebSearchHit {
                        title: truncate_chars(title, 180),
                        url: link.to_string(),
                        snippet: truncate_chars(snippet, 360),
                    });
                }
            }
        }
        Ok(WebSearchOutput {
            backend: "searxng".into(),
            query: query.into(),
            hits,
        })
    }

    async fn search_brave(
        &self,
        api_key: &str,
        query: &str,
        limit: usize,
    ) -> Result<WebSearchOutput> {
        let resp = self
            .http
            .get("https://api.search.brave.com/res/v1/web/search")
            .header("X-Subscription-Token", api_key)
            .header("Accept", "application/json")
            .query(&[("q", query), ("count", &limit.to_string())])
            .send()
            .await
            .context("Brave Search request failed")?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "Brave Search HTTP {status}: {}",
                truncate_chars(&body, 200)
            );
        }
        let parsed: serde_json::Value = serde_json::from_str(&body)?;
        let mut hits = Vec::new();
        if let Some(arr) = parsed
            .get("web")
            .and_then(|w| w.get("results"))
            .and_then(|r| r.as_array())
        {
            for item in arr.iter().take(limit) {
                let title = item
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let link = item
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let snippet = item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if !title.is_empty() && !link.is_empty() {
                    hits.push(WebSearchHit {
                        title: truncate_chars(title, 180),
                        url: link.to_string(),
                        snippet: truncate_chars(snippet, 360),
                    });
                }
            }
        }
        Ok(WebSearchOutput {
            backend: "brave".into(),
            query: query.into(),
            hits,
        })
    }

    async fn search_tavily(
        &self,
        api_key: &str,
        query: &str,
        limit: usize,
    ) -> Result<WebSearchOutput> {
        let resp = self
            .http
            .post("https://api.tavily.com/search")
            .json(&serde_json::json!({
                "api_key": api_key,
                "query": query,
                "max_results": limit,
            }))
            .send()
            .await
            .context("Tavily Search request failed")?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "Tavily Search HTTP {status}: {}",
                truncate_chars(&body, 200)
            );
        }
        let parsed: serde_json::Value = serde_json::from_str(&body)?;
        let mut hits = Vec::new();
        if let Some(arr) = parsed.get("results").and_then(|v| v.as_array()) {
            for item in arr.iter().take(limit) {
                let title = item
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let link = item
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let snippet = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if !title.is_empty() && !link.is_empty() {
                    hits.push(WebSearchHit {
                        title: truncate_chars(title, 180),
                        url: link.to_string(),
                        snippet: truncate_chars(snippet, 360),
                    });
                }
            }
        }
        Ok(WebSearchOutput {
            backend: "tavily".into(),
            query: query.into(),
            hits,
        })
    }

    async fn search_ddg_lite(&self, query: &str, limit: usize) -> Result<WebSearchOutput> {
        let resp = self
            .http
            .post("https://lite.duckduckgo.com/lite/")
            .form(&[("q", query)])
            .send()
            .await
            .context("DuckDuckGo Lite search failed")?;
        let html = resp.text().await.unwrap_or_default();
        let link_re =
            Regex::new(r#"(?is)<a[^>]*class=['"]result-link['"][^>]*href=['"]([^'"]+)['"][^>]*>(.*?)</a>"#)?;
        let snip_re =
            Regex::new(r#"(?is)<td[^>]*class=['"]result-snippet['"][^>]*>(.*?)</td>"#)?;
        let tag_re = Regex::new(r"(?is)<[^>]+>")?;

        let snippets: Vec<String> = snip_re
            .captures_iter(&html)
            .map(|c| {
                let clean = tag_re.replace_all(c.get(1).map_or("", |m| m.as_str()), " ");
                decode_html_entities(&clean)
            })
            .collect();

        let mut hits = Vec::new();
        for (idx, cap) in link_re.captures_iter(&html).take(limit).enumerate() {
            let url = cap.get(1).map_or("", |m| m.as_str()).trim().to_string();
            let raw_title = tag_re.replace_all(cap.get(2).map_or("", |m| m.as_str()), " ");
            let title = decode_html_entities(&raw_title);
            let snippet = snippets.get(idx).cloned().unwrap_or_default();
            if !url.is_empty() && !title.is_empty() {
                hits.push(WebSearchHit {
                    title: truncate_chars(&title, 180),
                    url,
                    snippet: truncate_chars(&snippet, 360),
                });
            }
        }
        Ok(WebSearchOutput {
            backend: "duckduckgo_lite".into(),
            query: query.into(),
            hits,
        })
    }
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn searxng_search_parses_results() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("format", "json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [
                    {
                        "title": "Rust 1.90 Release Notes",
                        "url": "https://blog.rust-lang.org/2026/rust",
                        "content": "Rust 1.90 introduces faster builds."
                    }
                ]
            })))
            .mount(&server)
            .await;

        let client = WebSearchClient::with_searxng(server.uri());
        let out = client.search("rust release", 5).await.unwrap();
        assert_eq!(out.backend, "searxng");
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].title, "Rust 1.90 Release Notes");
    }
}
