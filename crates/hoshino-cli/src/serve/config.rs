//! Service configuration: flags/env for the `serve` subcommand.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub bind: SocketAddr,
    pub model: Option<PathBuf>,
    pub repo: Option<String>,
    pub file: Option<String>,
    pub ctx: usize,
    /// Bounded request queue: one generation in flight plus this many waiting.
    pub queue: usize,
    pub body_limit: usize,
    pub request_timeout: Duration,
    /// Runtime sizing knobs shared with the generate/chat/bench subcommands.
    pub runtime: crate::RuntimeArgs,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8080".parse().expect("valid default bind"),
            model: None,
            repo: None,
            file: None,
            ctx: 2048,
            queue: 2,
            body_limit: 1024 * 1024,
            request_timeout: Duration::from_secs(120),
            runtime: crate::RuntimeArgs::default(),
        }
    }
}
