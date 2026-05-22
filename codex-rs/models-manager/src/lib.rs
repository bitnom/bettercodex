pub(crate) mod cache;
pub mod collaboration_mode_presets;
pub(crate) mod config;
pub mod manager;
pub mod model_info;
pub mod model_presets;
pub mod test_support;

pub use codex_app_server_protocol::AuthMode;
use codex_protocol::CODEX_OPENAI_REQUEST_VERSION;
pub use config::ModelsManagerConfig;

/// Load the bundled model catalog shipped with `codex-models-manager`.
pub fn bundled_models_response()
-> std::result::Result<codex_protocol::openai_models::ModelsResponse, serde_json::Error> {
    serde_json::from_str(include_str!("../models.json"))
}

/// Version sent to OpenAI model-list requests and used to key the models cache.
pub fn client_version_to_whole() -> String {
    CODEX_OPENAI_REQUEST_VERSION.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_version_uses_openai_request_version() {
        assert_eq!(client_version_to_whole(), CODEX_OPENAI_REQUEST_VERSION);
    }
}
