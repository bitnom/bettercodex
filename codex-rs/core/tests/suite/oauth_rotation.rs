use base64::Engine;
use codex_config::types::AuthCredentialsStoreMode;
use codex_core::ModelClient;
use codex_core::Prompt;
use codex_core::ResponseEvent;
use codex_core::config::Config;
use codex_core::test_support::construct_model_info_offline;
use codex_core::test_support::get_model_offline;
use codex_login::AuthManager;
use codex_login::REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR;
use codex_login::TokenData;
use codex_login::auth::add_oauth_account;
use codex_login::auth::list_oauth_accounts;
use codex_login::token_data::IdTokenInfo;
use codex_model_provider_info::ModelProviderInfo;
use codex_model_provider_info::WireApi;
use codex_model_provider_info::built_in_model_providers;
use codex_otel::SessionTelemetry;
use codex_otel::TelemetryAuthMode;
use codex_protocol::ThreadId;
use codex_protocol::config_types::ReasoningSummary;
use codex_protocol::error::CodexErr;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::SessionSource;
use codex_rollout_trace::InferenceTraceContext;
use core_test_support::load_default_config_for_test;
use core_test_support::load_sse_fixture_with_id_from_str;
use futures::StreamExt;
use http::StatusCode;
use httpdate::fmt_http_date;
use serial_test::serial;
use std::ffi::OsString;
use std::sync::Arc;
use std::time::Duration;
use std::time::SystemTime;
use tempfile::TempDir;
use wiremock::Mock;
use wiremock::MockServer;
use wiremock::ResponseTemplate;
use wiremock::matchers::header;
use wiremock::matchers::method;
use wiremock::matchers::path;

fn sse_completed(id: &str) -> String {
    let raw = r##"[
        {"type":"response.output_item.added", "item":{
            "type":"message", "role":"assistant",
            "content":[{"type":"output_text","text":""}]
        }},
        {"type":"response.output_text.delta", "delta":"ok"},
        {"type":"response.output_item.done", "item":{
            "type":"message", "role":"assistant",
            "content":[{"type":"output_text","text":"ok"}]
        }},
        {"type":"response.completed", "response": {"id": "__ID__"}}
    ]"##;
    load_sse_fixture_with_id_from_str(raw, id)
}

fn sse_usage_limit_failed(id: &str) -> String {
    let raw = r##"[
        {"type":"response.created","response":{"id":"__ID__"}},
        {"type":"response.failed","response":{
            "id":"__ID__",
            "status":"failed",
            "error":{
                "type":"usage_limit_reached",
                "message":"limit reached",
                "plan_type":"pro",
                "resets_at":1704067242
            }
        }}
    ]"##;
    load_sse_fixture_with_id_from_str(raw, id)
}

fn sse_usage_limit_failed_after_output_item_added(id: &str) -> String {
    let raw = r##"[
        {"type":"response.created","response":{"id":"__ID__"}},
        {"type":"response.output_item.added","item":{
            "type":"message","role":"assistant",
            "content":[{"type":"output_text","text":""}]
        }},
        {"type":"response.failed","response":{
            "id":"__ID__",
            "status":"failed",
            "error":{
                "type":"usage_limit_reached",
                "message":"limit reached",
                "plan_type":"pro",
                "resets_at":1704067242
            }
        }}
    ]"##;
    load_sse_fixture_with_id_from_str(raw, id)
}

fn token_data(access: &str, refresh: &str) -> TokenData {
    let id_token = IdTokenInfo {
        raw_jwt: minimal_jwt(),
        ..Default::default()
    };
    TokenData {
        id_token,
        access_token: access.to_string(),
        refresh_token: refresh.to_string(),
        account_id: None,
    }
}

fn token_data_with_account(access: &str, refresh: &str, account_id: &str) -> TokenData {
    let mut data = token_data(access, refresh);
    data.account_id = Some(account_id.to_string());
    data
}

fn add_test_oauth_account(codex_home: &TempDir, tokens: TokenData, message: &str) -> String {
    add_oauth_account(
        codex_home.path(),
        AuthCredentialsStoreMode::File,
        tokens,
        /*last_refresh*/ None,
        /*label*/ None,
    )
    .expect(message)
}

fn minimal_jwt() -> String {
    #[derive(serde::Serialize)]
    struct Header {
        alg: &'static str,
        typ: &'static str,
    }
    let header = Header {
        alg: "none",
        typ: "JWT",
    };
    let payload = serde_json::json!({ "sub": "user-123" });

    fn b64(data: &[u8]) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(data)
    }

    let header_bytes =
        serde_json::to_vec(&header).unwrap_or_else(|err| panic!("serialize header: {err}"));
    let payload_bytes =
        serde_json::to_vec(&payload).unwrap_or_else(|err| panic!("serialize payload: {err}"));
    let header_b64 = b64(&header_bytes);
    let payload_b64 = b64(&payload_bytes);
    let signature_b64 = b64(b"sig");
    format!("{header_b64}.{payload_b64}.{signature_b64}")
}

async fn build_client_session(
    codex_home: &TempDir,
    provider: ModelProviderInfo,
    auth_manager: Arc<AuthManager>,
) -> TestHarness {
    build_client_session_with_config(codex_home, provider, auth_manager, |_| {}).await
}

struct TestHarness {
    client_session: codex_core::ModelClientSession,
    model_info: codex_protocol::openai_models::ModelInfo,
    session_telemetry: SessionTelemetry,
    effort: Option<codex_protocol::openai_models::ReasoningEffort>,
    summary: ReasoningSummary,
}

async fn build_client_session_with_config<F>(
    codex_home: &TempDir,
    provider: ModelProviderInfo,
    auth_manager: Arc<AuthManager>,
    configure: F,
) -> TestHarness
where
    F: FnOnce(&mut Config),
{
    let mut config = load_default_config_for_test(codex_home).await;
    configure(&mut config);
    config.model_provider_id = provider.name.clone();
    config.model_provider = provider.clone();
    let effort = config.model_reasoning_effort;
    let summary = config
        .model_reasoning_summary
        .unwrap_or(ReasoningSummary::Auto);
    let model = get_model_offline(config.model.as_deref());
    config.model = Some(model.clone());
    let config = Arc::new(config);
    let model_info = construct_model_info_offline(model.as_str(), &config);
    let conversation_id = ThreadId::new();
    let session_telemetry = SessionTelemetry::new(
        conversation_id,
        model.as_str(),
        model_info.slug.as_str(),
        /*account_id*/ None,
        Some("test@test.com".to_string()),
        auth_manager.auth_mode().map(TelemetryAuthMode::from),
        "test_originator".to_string(),
        /*log_user_prompts*/ false,
        "test".to_string(),
        SessionSource::Exec,
    );

    let client = ModelClient::new(
        Some(auth_manager),
        conversation_id,
        /*installation_id*/ "11111111-1111-4111-8111-111111111111".to_string(),
        provider,
        SessionSource::Exec,
        config.model_verbosity,
        /*enable_request_compression*/ false,
        /*include_timing_metrics*/ false,
        /*beta_features_header*/ None,
        config.oauth_rotation.clone(),
    );
    TestHarness {
        client_session: client.new_session(),
        model_info,
        session_telemetry,
        effort,
        summary,
    }
}

fn sample_prompt() -> Prompt {
    let mut prompt = Prompt::default();
    prompt.input = vec![ResponseItem::Message {
        id: None,
        role: "user".into(),
        content: vec![ContentItem::InputText {
            text: "hello".into(),
        }],
        end_turn: None,
        phase: None,
    }];
    prompt
}

async fn drain_stream(mut stream: codex_core::ResponseStream) {
    while let Some(event) = stream.next().await {
        if matches!(event, Ok(ResponseEvent::Completed { .. })) {
            break;
        }
    }
}

async fn stream_prompt(
    harness: &mut TestHarness,
    prompt: &Prompt,
) -> Result<codex_core::ResponseStream, CodexErr> {
    let disabled_trace = InferenceTraceContext::disabled();
    harness
        .client_session
        .stream(
            prompt,
            &harness.model_info,
            &harness.session_telemetry,
            harness.effort,
            harness.summary,
            /*service_tier*/ None,
            /*turn_metadata_header*/ None,
            &disabled_trace,
        )
        .await
}

fn openai_provider(server: &MockServer) -> ModelProviderInfo {
    let mut provider = built_in_model_providers(/*openai_base_url*/ None)["openai"].clone();
    provider.base_url = Some(format!("{}/v1", server.uri()));
    provider.request_max_retries = Some(0);
    provider.stream_max_retries = Some(0);
    provider.stream_idle_timeout_ms = Some(5_000);
    provider.supports_websockets = false;
    provider.wire_api = WireApi::Responses;
    provider
}

struct EnvGuard {
    key: &'static str,
    original: Option<OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: String) -> Self {
        let original = std::env::var_os(key);
        unsafe {
            std::env::set_var(key, &value);
        }
        Self { key, original }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.original {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotates_on_429_and_uses_next_account() {
    let server = MockServer::start().await;

    let a1_access = "access-1";
    let a2_access = "access-2";

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {a1_access}")))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {a2_access}")))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp2"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data(a1_access, "refresh-1"),
        "add account 1",
    );
    let record2 = add_test_oauth_account(
        &codex_home,
        token_data(a2_access, "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let ordered_ids: Vec<String> = accounts.iter().map(|a| a.record_id.clone()).collect();
    assert_eq!(ordered_ids, vec![record2, record1.clone()]);
    let _record1_account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oauth_rotation_skips_accounts_on_cooldown() {
    let server = MockServer::start().await;

    let cooled_access = "access-cooled";
    let limited_access = "access-limited";
    let ready_access = "access-ready";

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {cooled_access}")))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {limited_access}")))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {ready_access}")))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(sse_completed("resp-ready"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let cooled_record = add_test_oauth_account(
        &codex_home,
        token_data(cooled_access, "refresh-cooled"),
        "add cooled account",
    );
    let _limited_record = add_test_oauth_account(
        &codex_home,
        token_data(limited_access, "refresh-limited"),
        "add limited account",
    );
    let _ready_record = add_test_oauth_account(
        &codex_home,
        token_data(ready_access, "refresh-ready"),
        "add ready account",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    auth_manager
        .oauth_record_outcome(
            &cooled_record,
            /*status_code*/ 429,
            /*ok*/ false,
            Some(chrono::Utc::now() + chrono::Duration::hours(1)),
        )
        .expect("mark cooled account");

    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(auth_refresh)]
async fn refreshes_on_401_and_reuses_same_account() {
    let server = MockServer::start().await;
    let _env = EnvGuard::set(
        REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR,
        format!("{}/oauth/token", server.uri()),
    );

    let bad_access = "access-bad";
    let refreshed_access = "access-refreshed";

    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "access_token": refreshed_access,
            "refresh_token": "refresh-refreshed",
            "id_token": minimal_jwt(),
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {bad_access}")))
        .respond_with(ResponseTemplate::new(401))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header(
            "authorization",
            format!("Bearer {refreshed_access}"),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp1"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data(bad_access, "refresh-1"),
        "add account 1",
    );
    let record2 = add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let ordered_ids: Vec<String> = accounts.iter().map(|a| a.record_id.clone()).collect();
    assert_eq!(ordered_ids, vec![record1.clone(), record2]);

    let refreshed_auth = auth_manager
        .auth_for_record(&record1)
        .expect("record should exist");
    let refreshed_tokens = refreshed_auth
        .get_token_data()
        .expect("token data should exist");
    assert_eq!(refreshed_tokens.access_token, refreshed_access);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(auth_refresh)]
async fn refreshes_on_403_and_reuses_same_account() {
    let server = MockServer::start().await;
    let _env = EnvGuard::set(
        REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR,
        format!("{}/oauth/token", server.uri()),
    );

    let bad_access = "access-forbidden";
    let refreshed_access = "access-refreshed-403";

    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "access_token": refreshed_access,
            "refresh_token": "refresh-refreshed-403",
            "id_token": minimal_jwt(),
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", format!("Bearer {bad_access}")))
        .respond_with(ResponseTemplate::new(403))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header(
            "authorization",
            format!("Bearer {refreshed_access}"),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp403"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data(bad_access, "refresh-403"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let ordered_ids: Vec<String> = accounts.iter().map(|a| a.record_id.clone()).collect();
    assert_eq!(
        ordered_ids.first().map(String::as_str),
        Some(record1.as_str())
    );

    let refreshed_auth = auth_manager
        .auth_for_record(&record1)
        .expect("record should exist");
    let refreshed_tokens = refreshed_auth
        .get_token_data()
        .expect("token data should exist");
    assert_eq!(refreshed_tokens.access_token, refreshed_access);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(auth_refresh)]
async fn rotates_when_refresh_fails() {
    let server = MockServer::start().await;
    let _env = EnvGuard::set(
        REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR,
        format!("{}/oauth/token", server.uri()),
    );

    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
            "error": { "code": "refresh_token_expired" }
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-bad"))
        .respond_with(ResponseTemplate::new(401))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-good"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp2"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-bad", "refresh-1"),
        "add account 1",
    );
    let record2 = add_test_oauth_account(
        &codex_home,
        token_data("access-good", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let ordered_ids: Vec<String> = accounts.iter().map(|a| a.record_id.clone()).collect();
    assert_eq!(ordered_ids, vec![record2, record1.clone()]);
    let record1_account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(record1_account.health.requires_relogin);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotates_on_non_auth_failure() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(ResponseTemplate::new(402))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp2"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    let record2 = add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let ordered_ids: Vec<String> = accounts.iter().map(|a| a.record_id.clone()).collect();
    assert_eq!(ordered_ids, vec![record2, record1]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn respects_retry_after_http_date() {
    let server = MockServer::start().await;

    let retry_at = SystemTime::now() + Duration::from_secs(5);
    let retry_header = fmt_http_date(retry_at);

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", retry_header))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse_completed("resp2"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let record = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    let cooldown = record
        .health
        .cooldown_until
        .expect("cooldown should be set");

    let retry_at = chrono::DateTime::<chrono::Utc>::from(retry_at);
    let delta = cooldown - retry_at;
    assert!(
        delta.num_seconds().abs() <= 5,
        "expected cooldown to be near retry-at (delta {}s)",
        delta.num_seconds()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn network_retries_apply_per_account() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);

    let codex_home = TempDir::new().expect("temp dir");
    add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );

    let mut provider = built_in_model_providers(/*openai_base_url*/ None)["openai"].clone();
    provider.base_url = Some(format!("http://{addr}/v1"));
    provider.request_max_retries = Some(0);
    provider.stream_max_retries = Some(0);
    provider.stream_idle_timeout_ms = Some(1_000);
    provider.wire_api = WireApi::Responses;

    let mut harness = build_client_session_with_config(
        &codex_home,
        provider,
        Arc::clone(&auth_manager),
        |config| {
            config.oauth_rotation.network_retry_attempts = Some(2);
            config.oauth_rotation.max_attempts = Some(2);
        },
    )
    .await;

    let prompt = sample_prompt();
    let err = match stream_prompt(&mut harness, &prompt).await {
        Ok(_) => panic!("expected error"),
        Err(err) => err,
    };
    match err {
        CodexErr::Stream(_, _)
        | CodexErr::ConnectionFailed(_)
        | CodexErr::ResponseStreamFailed(_)
        | CodexErr::Timeout => {}
        other => panic!("unexpected error: {other:?}"),
    }

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    assert!(
        accounts
            .iter()
            .all(|account| account.health.failure_count == 3),
        "expected each account to record 3 failures, got {accounts:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_when_all_accounts_rate_limited() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let err = match stream_prompt(&mut harness, &prompt).await {
        Ok(_) => panic!("expected error"),
        Err(err) => err,
    };
    match err {
        CodexErr::RetryLimit(limit) => {
            assert_eq!(limit.status, StatusCode::TOO_MANY_REQUESTS);
        }
        CodexErr::UsageLimitReached(_) => {}
        other => panic!("unexpected error: {other:?}"),
    }

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    assert!(
        accounts
            .iter()
            .all(|account| account.health.cooldown_until.is_some()),
        "expected all accounts to enter cooldown"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_account_fallback_does_not_set_cooldown() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let err = match stream_prompt(&mut harness, &prompt).await {
        Ok(_) => panic!("expected error"),
        Err(err) => err,
    };
    match err {
        CodexErr::RetryLimit(limit) => {
            assert_eq!(limit.status, StatusCode::TOO_MANY_REQUESTS);
        }
        CodexErr::UsageLimitReached(_) => {}
        other => panic!("unexpected error: {other:?}"),
    }

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    assert_eq!(accounts.len(), 1);
    let account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(account.health.cooldown_until.is_none());
    assert_eq!(account.health.failure_count, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotates_on_payment_required_deactivated_workspace() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(
            ResponseTemplate::new(StatusCode::PAYMENT_REQUIRED.as_u16())
                .insert_header("x-openai-authorization-error", "402")
                .set_body_json(serde_json::json!({
                    "detail": {
                        "code": "deactivated_workspace"
                    }
                })),
        )
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_completed("resp-ok"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt)
        .await
        .expect("second account should succeed");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(account.health.exhausted_until.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotates_on_early_stream_usage_limit_failure() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(
                    sse_usage_limit_failed("resp-rate-limited"),
                    "text/event-stream",
                ),
        )
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_completed("resp-ok"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt)
        .await
        .expect("second account should succeed");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(account.health.cooldown_until.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotates_on_usage_limit_after_output_item_added() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-1"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(
                    sse_usage_limit_failed_after_output_item_added("resp-rate-limited"),
                    "text/event-stream",
                ),
        )
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-2"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_completed("resp-ok"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data("access-1", "refresh-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data("access-2", "refresh-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt)
        .await
        .expect("second account should succeed");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(account.health.cooldown_until.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(auth_refresh)]
async fn relogin_overrides_quarantined_account_by_account_id() {
    let server = MockServer::start().await;
    let _env = EnvGuard::set(
        REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR,
        format!("{}/oauth/token", server.uri()),
    );

    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
            "error": { "code": "refresh_token_reused" }
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-bad"))
        .respond_with(ResponseTemplate::new(401))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(header("authorization", "Bearer access-good"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(sse_completed("resp-relogin"), "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let codex_home = TempDir::new().expect("temp dir");
    let record1 = add_test_oauth_account(
        &codex_home,
        token_data_with_account("access-bad", "refresh-1", "acct-1"),
        "add account 1",
    );
    add_test_oauth_account(
        &codex_home,
        token_data_with_account("access-good", "refresh-2", "acct-2"),
        "add account 2",
    );

    let auth_manager = AuthManager::shared(
        codex_home.path().to_path_buf(),
        /*enable_codex_api_key_env*/ false,
        AuthCredentialsStoreMode::File,
        /*chatgpt_base_url*/ None,
    );
    let provider = openai_provider(&server);
    let mut harness = build_client_session(&codex_home, provider, Arc::clone(&auth_manager)).await;

    let prompt = sample_prompt();
    let stream = stream_prompt(&mut harness, &prompt).await.expect("stream");
    drain_stream(stream).await;

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let record1_account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(record1_account.health.requires_relogin);

    let updated_record = add_test_oauth_account(
        &codex_home,
        token_data_with_account("access-new", "refresh-new", "acct-1"),
        "update account",
    );
    assert_eq!(updated_record, record1);

    let accounts = list_oauth_accounts(codex_home.path(), AuthCredentialsStoreMode::File)
        .expect("list accounts");
    let record1_account = accounts
        .iter()
        .find(|account| account.record_id == record1)
        .expect("record should exist");
    assert!(!record1_account.health.requires_relogin);
}
