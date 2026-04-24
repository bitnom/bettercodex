use async_trait::async_trait;
use chrono::DateTime;
use chrono::Utc;
use reqwest::StatusCode;
use serde::Deserialize;
use serde::Serialize;
#[cfg(test)]
use serial_test::serial;
use std::collections::HashSet;
use std::env;
use std::fmt::Debug;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::RwLock;
use std::time::Duration;
use std::time::Instant;

use codex_app_server_protocol::AuthMode as ApiAuthMode;
use codex_protocol::config_types::ForcedLoginMethod;

use crate::auth::error::RefreshTokenFailedError;
use crate::auth::error::RefreshTokenFailedReason;
pub use crate::auth::storage::AuthCredentialsStoreMode;
pub use crate::auth::storage::AuthDotJson;
use crate::auth::storage::AuthProviderEntry;
use crate::auth::storage::AuthStorageBackend;
use crate::auth::storage::AuthStore;
pub use crate::auth::storage::DEFAULT_OAUTH_NAMESPACE;
use crate::auth::storage::DEFAULT_OAUTH_PROVIDER_ID;
use crate::auth::storage::OAuthHealth;
use crate::auth::storage::OAuthProvider;
use crate::auth::storage::OAuthRecord;
use crate::auth::storage::auth_dot_json_from_store;
use crate::auth::storage::auth_store_from_legacy;
use crate::auth::storage::create_auth_storage;
use crate::auth::storage::normalize_oauth_namespace;
use crate::auth::util::try_parse_error_message;
use crate::default_client::create_client;
use crate::token_data::KnownPlan as InternalKnownPlan;
use crate::token_data::PlanType as InternalPlanType;
use crate::token_data::TokenData;
use crate::token_data::parse_chatgpt_jwt_claims;
use codex_client::CodexHttpClient;
use codex_protocol::account::PlanType as AccountPlanType;
use serde_json::Value;
use thiserror::Error;

const STORE_LOCK_TIMEOUT_MS: u64 = 5_000;
const STORE_LOCK_STALE_MS: u64 = 30_000;
const STORE_LOCK_RETRY_MS: u64 = 25;
const STORE_LOCK_BEST_EFFORT_TIMEOUT_MS: u64 = 250;
const STORE_LOCK_BEST_EFFORT_RETRY_MS: u64 = 10;

/// Authentication mechanism used by the current user.
#[derive(Debug, Clone)]
pub enum CodexAuth {
    ApiKey(ApiKeyAuth),
    Chatgpt(ChatgptAuth),
    ChatgptAuthTokens(ChatgptAuthTokens),
}

#[derive(Debug, Clone)]
pub struct ApiKeyAuth {
    api_key: String,
}

#[derive(Debug, Clone)]
pub struct ChatgptAuth {
    state: ChatgptAuthState,
    storage: Arc<dyn AuthStorageBackend>,
}

#[derive(Debug, Clone)]
pub struct ChatgptAuthTokens {
    state: ChatgptAuthState,
}

#[derive(Debug, Clone)]
struct ChatgptAuthState {
    auth_dot_json: Arc<Mutex<Option<AuthDotJson>>>,
    client: CodexHttpClient,
    record_id: Option<String>,
}

impl PartialEq for CodexAuth {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ApiKey(left), Self::ApiKey(right)) => left.api_key == right.api_key,
            (Self::Chatgpt(left), Self::Chatgpt(right)) => {
                left.state.record_id == right.state.record_id
            }
            (Self::ChatgptAuthTokens(left), Self::ChatgptAuthTokens(right)) => {
                left.state.record_id == right.state.record_id
                    && left.current_auth_json() == right.current_auth_json()
            }
            _ => false,
        }
    }
}

// TODO(pakrym): use token exp field to check for expiration instead
const TOKEN_REFRESH_INTERVAL: i64 = 8;

const REFRESH_TOKEN_EXPIRED_MESSAGE: &str = "Your access token could not be refreshed because your refresh token has expired. Please log out and sign in again.";
const REFRESH_TOKEN_REUSED_MESSAGE: &str = "Your access token could not be refreshed because your refresh token was already used. Please log out and sign in again.";
const REFRESH_TOKEN_INVALIDATED_MESSAGE: &str = "Your access token could not be refreshed because your refresh token was revoked. Please log out and sign in again.";
const REFRESH_TOKEN_UNKNOWN_MESSAGE: &str =
    "Your access token could not be refreshed. Please log out and sign in again.";
const REFRESH_TOKEN_ACCOUNT_MISMATCH_MESSAGE: &str = "Your access token could not be refreshed because you have since logged out or signed in to another account. Please sign in again.";
const REFRESH_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
pub const REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR: &str = "CODEX_REFRESH_TOKEN_URL_OVERRIDE";

#[derive(Debug, Error)]
pub enum RefreshTokenError {
    #[error("{0}")]
    Permanent(#[from] RefreshTokenFailedError),
    #[error(transparent)]
    Transient(#[from] std::io::Error),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalAuthTokens {
    pub access_token: String,
    pub chatgpt_account_id: String,
    pub chatgpt_plan_type: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalAuthRefreshReason {
    Unauthorized,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalAuthRefreshContext {
    pub reason: ExternalAuthRefreshReason,
    pub previous_account_id: Option<String>,
}

#[async_trait]
pub trait ExternalAuthRefresher: Send + Sync {
    async fn refresh(
        &self,
        context: ExternalAuthRefreshContext,
    ) -> std::io::Result<ExternalAuthTokens>;
}

impl RefreshTokenError {
    pub fn failed_reason(&self) -> Option<RefreshTokenFailedReason> {
        match self {
            Self::Permanent(error) => Some(error.reason),
            Self::Transient(_) => None,
        }
    }
}

impl From<RefreshTokenError> for std::io::Error {
    fn from(err: RefreshTokenError) -> Self {
        match err {
            RefreshTokenError::Permanent(failed) => std::io::Error::other(failed),
            RefreshTokenError::Transient(inner) => inner,
        }
    }
}

#[derive(Clone, Copy)]
struct StoreLockOptions {
    timeout: Duration,
    stale: Duration,
    retry: Duration,
}

fn default_lock_options() -> StoreLockOptions {
    StoreLockOptions {
        timeout: Duration::from_millis(STORE_LOCK_TIMEOUT_MS),
        stale: Duration::from_millis(STORE_LOCK_STALE_MS),
        retry: Duration::from_millis(STORE_LOCK_RETRY_MS),
    }
}

fn best_effort_lock_options() -> StoreLockOptions {
    StoreLockOptions {
        timeout: Duration::from_millis(STORE_LOCK_BEST_EFFORT_TIMEOUT_MS),
        stale: Duration::from_millis(STORE_LOCK_STALE_MS),
        retry: Duration::from_millis(STORE_LOCK_BEST_EFFORT_RETRY_MS),
    }
}

struct StoreLock {
    path: PathBuf,
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn store_lock_path(codex_home: &Path) -> PathBuf {
    codex_home.join("auth.json.lock")
}

fn acquire_store_lock(codex_home: &Path, options: StoreLockOptions) -> std::io::Result<StoreLock> {
    let lock_path = store_lock_path(codex_home);
    if let Some(parent) = lock_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let start = Instant::now();
    loop {
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(file) => {
                drop(file);
                return Ok(StoreLock { path: lock_path });
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let stale = std::fs::metadata(&lock_path)
                    .and_then(|meta| meta.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .map(|elapsed| elapsed > options.stale)
                    .unwrap_or(false);
                if stale {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() > options.timeout {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "timed out waiting for auth store lock",
                    ));
                }
                std::thread::sleep(options.retry);
            }
            Err(err) => return Err(err),
        }
    }
}

fn with_store_lock<T>(
    codex_home: &Path,
    options: StoreLockOptions,
    f: impl FnOnce() -> std::io::Result<T>,
) -> std::io::Result<T> {
    let _lock = acquire_store_lock(codex_home, options)?;
    f()
}

fn update_auth_store<T>(
    codex_home: &Path,
    storage: &Arc<dyn AuthStorageBackend>,
    options: StoreLockOptions,
    f: impl FnOnce(&mut AuthStore) -> std::io::Result<(T, bool)>,
) -> std::io::Result<T> {
    with_store_lock(codex_home, options, || {
        let mut store = storage.load()?.unwrap_or_default();
        let (value, changed) = f(&mut store)?;
        if changed {
            storage.save(&store)?;
        }
        Ok(value)
    })
}

fn update_auth_store_best_effort(
    codex_home: &Path,
    storage: &Arc<dyn AuthStorageBackend>,
    f: impl FnOnce(&mut AuthStore) -> std::io::Result<bool>,
) -> std::io::Result<()> {
    match update_auth_store(codex_home, storage, best_effort_lock_options(), |store| {
        let changed = f(store)?;
        Ok(((), changed))
    }) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::TimedOut => {
            tracing::warn!("best-effort auth store update timed out: {err}");
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn ensure_oauth_provider<'a>(store: &'a mut AuthStore, provider_id: &str) -> &'a mut OAuthProvider {
    match store.providers.entry(provider_id.to_string()) {
        std::collections::hash_map::Entry::Occupied(entry) => {
            let entry = entry.into_mut();
            if !matches!(entry, AuthProviderEntry::Oauth(_)) {
                *entry = AuthProviderEntry::Oauth(OAuthProvider::default());
            }
            match entry {
                AuthProviderEntry::Oauth(provider) => provider,
                _ => unreachable!("entry was converted to oauth provider"),
            }
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            match entry.insert(AuthProviderEntry::Oauth(OAuthProvider::default())) {
                AuthProviderEntry::Oauth(provider) => provider,
                _ => unreachable!("just inserted oauth provider"),
            }
        }
    }
}

fn normalize_record_order(ids: &[String], order: &[String]) -> Vec<String> {
    let mut ordered = Vec::new();
    for id in order {
        if ids.iter().any(|candidate| candidate == id) && !ordered.contains(id) {
            ordered.push(id.clone());
        }
    }
    for id in ids {
        if !ordered.contains(id) {
            ordered.push(id.clone());
        }
    }
    ordered
}

fn record_ids_for_namespace(provider: &OAuthProvider, namespace: &str) -> Vec<String> {
    let ids: Vec<String> = provider
        .records
        .iter()
        .filter(|record| record.namespace == namespace)
        .map(|record| record.id.clone())
        .collect();
    let order = provider.order.get(namespace).cloned().unwrap_or_default();
    normalize_record_order(&ids, &order)
}

fn active_record_id(provider: &OAuthProvider, namespace: &str) -> Option<String> {
    provider.active.get(namespace).cloned().or_else(|| {
        provider
            .order
            .get(namespace)
            .and_then(|order| order.first().cloned())
    })
}

fn preferred_record_id(
    provider: &OAuthProvider,
    namespace: &str,
    now: DateTime<Utc>,
) -> Option<String> {
    let active = active_record_id(provider, namespace);
    let ordered = record_ids_for_namespace(provider, namespace);
    let candidates = active.into_iter().chain(ordered);

    let mut seen = HashSet::new();
    let mut fallback = None;

    for record_id in candidates {
        if !seen.insert(record_id.clone()) {
            continue;
        }
        let Some(record) = find_record(provider, &record_id) else {
            continue;
        };
        if fallback.is_none() {
            fallback = Some(record_id.clone());
        }
        let health = &record.health;
        if health.requires_relogin {
            continue;
        }
        if health.exhausted_until.is_some_and(|until| until > now) {
            continue;
        }
        if health.cooldown_until.is_some_and(|until| until > now) {
            continue;
        }
        return Some(record_id);
    }

    fallback
}

fn find_record_mut<'a>(
    provider: &'a mut OAuthProvider,
    record_id: &str,
) -> Option<&'a mut OAuthRecord> {
    provider
        .records
        .iter_mut()
        .find(|record| record.id == record_id)
}

fn find_record<'a>(provider: &'a OAuthProvider, record_id: &str) -> Option<&'a OAuthRecord> {
    provider
        .records
        .iter()
        .find(|record| record.id == record_id)
}

impl CodexAuth {
    fn from_auth_dot_json(
        codex_home: &Path,
        auth_dot_json: AuthDotJson,
        auth_credentials_store_mode: AuthCredentialsStoreMode,
    ) -> std::io::Result<Self> {
        let auth_mode = auth_dot_json.resolved_mode();
        let client = create_client();
        if auth_mode == ApiAuthMode::ApiKey {
            let Some(api_key) = auth_dot_json.openai_api_key.as_deref() else {
                return Err(std::io::Error::other("API key auth is missing a key."));
            };
            return Ok(Self::from_api_key(api_key));
        }

        let storage_mode = auth_dot_json.storage_mode(auth_credentials_store_mode);
        let state = ChatgptAuthState {
            auth_dot_json: Arc::new(Mutex::new(Some(auth_dot_json))),
            client,
            record_id: None,
        };

        match auth_mode {
            ApiAuthMode::Chatgpt => {
                let storage = create_auth_storage(codex_home.to_path_buf(), storage_mode);
                Ok(Self::Chatgpt(ChatgptAuth { state, storage }))
            }
            ApiAuthMode::ChatgptAuthTokens => {
                Ok(Self::ChatgptAuthTokens(ChatgptAuthTokens { state }))
            }
            ApiAuthMode::ApiKey => unreachable!("api key mode is handled above"),
        }
    }

    pub fn from_auth_storage(
        codex_home: &Path,
        auth_credentials_store_mode: AuthCredentialsStoreMode,
    ) -> std::io::Result<Option<Self>> {
        load_auth(
            codex_home,
            /*enable_codex_api_key_env*/ false,
            auth_credentials_store_mode,
        )
    }

    pub fn auth_mode(&self) -> crate::AuthMode {
        match self {
            Self::ApiKey(_) => crate::AuthMode::ApiKey,
            Self::Chatgpt(_) | Self::ChatgptAuthTokens(_) => crate::AuthMode::Chatgpt,
        }
    }

    pub fn api_auth_mode(&self) -> ApiAuthMode {
        match self {
            Self::ApiKey(_) => ApiAuthMode::ApiKey,
            Self::Chatgpt(_) => ApiAuthMode::Chatgpt,
            Self::ChatgptAuthTokens(_) => ApiAuthMode::ChatgptAuthTokens,
        }
    }

    pub fn is_api_key_auth(&self) -> bool {
        self.auth_mode() == crate::AuthMode::ApiKey
    }

    pub fn is_chatgpt_auth(&self) -> bool {
        self.auth_mode() == crate::AuthMode::Chatgpt
    }

    pub fn is_external_chatgpt_tokens(&self) -> bool {
        matches!(self, Self::ChatgptAuthTokens(_))
    }

    /// Returns `None` if `auth_mode() != AuthMode::ApiKey`.
    pub fn api_key(&self) -> Option<&str> {
        match self {
            Self::ApiKey(auth) => Some(auth.api_key.as_str()),
            Self::Chatgpt(_) | Self::ChatgptAuthTokens(_) => None,
        }
    }

    /// Returns `Err` if `is_chatgpt_auth()` is false.
    pub fn get_token_data(&self) -> Result<TokenData, std::io::Error> {
        let auth_dot_json: Option<AuthDotJson> = self.get_current_auth_json();
        match auth_dot_json {
            Some(AuthDotJson {
                tokens: Some(tokens),
                last_refresh: Some(_),
                ..
            }) => Ok(tokens),
            _ => Err(std::io::Error::other("Token data is not available.")),
        }
    }

    /// Returns the token string used for bearer authentication.
    pub fn get_token(&self) -> Result<String, std::io::Error> {
        match self {
            Self::ApiKey(auth) => Ok(auth.api_key.clone()),
            Self::Chatgpt(_) | Self::ChatgptAuthTokens(_) => {
                let access_token = self.get_token_data()?.access_token;
                Ok(access_token)
            }
        }
    }

    /// Returns `None` if `is_chatgpt_auth()` is false.
    pub fn get_account_id(&self) -> Option<String> {
        self.get_current_token_data().and_then(|t| t.account_id)
    }

    /// Returns `None` if `is_chatgpt_auth()` is false.
    pub fn get_account_email(&self) -> Option<String> {
        self.get_current_token_data().and_then(|t| t.id_token.email)
    }

    /// Returns `None` if `is_chatgpt_auth()` is false.
    pub fn get_chatgpt_user_id(&self) -> Option<String> {
        self.get_current_token_data()
            .and_then(|t| t.id_token.chatgpt_user_id)
    }

    pub fn oauth_record_id(&self) -> Option<&str> {
        match self {
            Self::Chatgpt(auth) => auth.record_id(),
            Self::ApiKey(_) | Self::ChatgptAuthTokens(_) => None,
        }
    }

    /// Account-facing plan classification derived from the current token.
    /// Returns a high-level `AccountPlanType` (e.g., Free/Plus/Pro/Team/…)
    /// mapped from the ID token's internal plan value. Prefer this when you
    /// need to make UI or product decisions based on the user's subscription.
    /// When ChatGPT auth is active but the token omits the plan claim, report
    /// `Unknown` instead of treating the account as invalid.
    pub fn account_plan_type(&self) -> Option<AccountPlanType> {
        let map_known = |kp: &InternalKnownPlan| match kp {
            InternalKnownPlan::Free => AccountPlanType::Free,
            InternalKnownPlan::Go => AccountPlanType::Go,
            InternalKnownPlan::Plus => AccountPlanType::Plus,
            InternalKnownPlan::Pro => AccountPlanType::Pro,
            InternalKnownPlan::Team => AccountPlanType::Team,
            InternalKnownPlan::Business => AccountPlanType::Business,
            InternalKnownPlan::Enterprise => AccountPlanType::Enterprise,
            InternalKnownPlan::Edu => AccountPlanType::Edu,
        };

        self.get_current_token_data().map(|t| {
            t.id_token
                .chatgpt_plan_type
                .map(|pt| match pt {
                    InternalPlanType::Known(k) => map_known(&k),
                    InternalPlanType::Unknown(_) => AccountPlanType::Unknown,
                })
                .unwrap_or(AccountPlanType::Unknown)
        })
    }

    /// Returns `None` if `is_chatgpt_auth()` is false.
    fn get_current_auth_json(&self) -> Option<AuthDotJson> {
        let state = match self {
            Self::Chatgpt(auth) => &auth.state,
            Self::ChatgptAuthTokens(auth) => &auth.state,
            Self::ApiKey(_) => return None,
        };
        #[expect(clippy::unwrap_used)]
        state.auth_dot_json.lock().unwrap().clone()
    }

    /// Returns `None` if `is_chatgpt_auth()` is false.
    fn get_current_token_data(&self) -> Option<TokenData> {
        self.get_current_auth_json().and_then(|t| t.tokens)
    }

    /// Consider this private to integration tests.
    pub fn create_dummy_chatgpt_auth_for_testing() -> Self {
        let auth_dot_json = AuthDotJson {
            auth_mode: Some(ApiAuthMode::Chatgpt),
            openai_api_key: None,
            tokens: Some(TokenData {
                id_token: Default::default(),
                access_token: "Access Token".to_string(),
                refresh_token: "test".to_string(),
                account_id: Some("account_id".to_string()),
            }),
            last_refresh: Some(Utc::now()),
        };

        let client = create_client();
        let state = ChatgptAuthState {
            auth_dot_json: Arc::new(Mutex::new(Some(auth_dot_json))),
            client,
            record_id: Some("test-record".to_string()),
        };
        let storage = create_auth_storage(PathBuf::new(), AuthCredentialsStoreMode::File);
        Self::Chatgpt(ChatgptAuth { state, storage })
    }

    pub fn from_api_key(api_key: &str) -> Self {
        Self::ApiKey(ApiKeyAuth {
            api_key: api_key.to_owned(),
        })
    }
}

impl ChatgptAuth {
    fn current_auth_json(&self) -> Option<AuthDotJson> {
        #[expect(clippy::unwrap_used)]
        self.state.auth_dot_json.lock().unwrap().clone()
    }

    fn current_token_data(&self) -> Option<TokenData> {
        self.current_auth_json().and_then(|auth| auth.tokens)
    }

    fn storage(&self) -> &Arc<dyn AuthStorageBackend> {
        &self.storage
    }

    fn client(&self) -> &CodexHttpClient {
        &self.state.client
    }

    fn record_id(&self) -> Option<&str> {
        self.state.record_id.as_deref()
    }
}

impl ChatgptAuthTokens {
    fn current_auth_json(&self) -> Option<AuthDotJson> {
        #[expect(clippy::unwrap_used)]
        self.state.auth_dot_json.lock().unwrap().clone()
    }
}

pub const OPENAI_API_KEY_ENV_VAR: &str = "OPENAI_API_KEY";
pub const CODEX_API_KEY_ENV_VAR: &str = "CODEX_API_KEY";

pub fn read_openai_api_key_from_env() -> Option<String> {
    env::var(OPENAI_API_KEY_ENV_VAR)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn read_codex_api_key_from_env() -> Option<String> {
    env::var(CODEX_API_KEY_ENV_VAR)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Delete the auth.json file inside `codex_home` if it exists. Returns `Ok(true)`
/// if a file was removed, `Ok(false)` if no auth file was present.
pub fn logout(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<bool> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    storage.delete()
}

/// Writes an `auth.json` that contains only the API key.
pub fn login_with_api_key(
    codex_home: &Path,
    api_key: &str,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<()> {
    set_openai_api_key(
        codex_home,
        auth_credentials_store_mode,
        Some(api_key.to_string()),
    )
}

/// Writes an in-memory auth payload for externally managed ChatGPT tokens.
pub fn login_with_chatgpt_auth_tokens(
    codex_home: &Path,
    access_token: &str,
    chatgpt_account_id: &str,
    chatgpt_plan_type: Option<&str>,
) -> std::io::Result<()> {
    let auth_dot_json = AuthDotJson::from_external_access_token(
        access_token,
        chatgpt_account_id,
        chatgpt_plan_type,
    )?;
    save_auth(
        codex_home,
        &auth_dot_json,
        AuthCredentialsStoreMode::Ephemeral,
    )
}

/// Persist the provided auth payload using the specified backend.
pub fn save_auth(
    codex_home: &Path,
    auth: &AuthDotJson,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<()> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    let store = auth_store_from_legacy(auth.clone());
    with_store_lock(codex_home, default_lock_options(), || storage.save(&store))
}

/// Load CLI auth data using the configured credential store backend.
/// Returns `None` when no credentials are stored. This function is
/// provided only for tests. Production code should not directly load
/// from the auth.json storage. It should use the AuthManager abstraction
/// instead.
pub fn load_auth_dot_json(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<Option<AuthDotJson>> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    let Some(store) = storage.load()? else {
        return Ok(None);
    };
    Ok(
        auth_dot_json_from_store(&store, DEFAULT_OAUTH_PROVIDER_ID, DEFAULT_OAUTH_NAMESPACE).or(
            Some(AuthDotJson {
                auth_mode: store.auth_mode,
                openai_api_key: store.openai_api_key,
                tokens: None,
                last_refresh: None,
            }),
        ),
    )
}

#[derive(Debug, Clone)]
pub struct OAuthHealthSummary {
    pub cooldown_until: Option<DateTime<Utc>>,
    pub exhausted_until: Option<DateTime<Utc>>,
    pub requires_relogin: bool,
    pub last_status_code: Option<u16>,
    pub last_error_at: Option<DateTime<Utc>>,
    pub success_count: u64,
    pub failure_count: u64,
}

#[derive(Debug, Clone)]
pub struct OAuthAccountSummary {
    pub record_id: String,
    pub namespace: String,
    pub label: Option<String>,
    pub email: Option<String>,
    pub account_id: Option<String>,
    pub last_refresh: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub health: OAuthHealthSummary,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct OAuthRotationSummary {
    pub total: usize,
    pub ready: usize,
    pub cooldown: usize,
    pub exhausted: usize,
    pub requires_relogin: usize,
}

impl OAuthRotationSummary {
    pub fn format_compact(&self) -> String {
        format!(
            "{}/{} ready, {} cooldown, {} exhausted, {} relogin",
            self.ready, self.total, self.cooldown, self.exhausted, self.requires_relogin
        )
    }
}

#[derive(Debug, Clone)]
pub struct OAuthPoolRecord {
    pub id: String,
}

#[derive(Debug, Clone)]
pub struct OAuthPoolSnapshot {
    pub records: Vec<OAuthPoolRecord>,
    pub ordered_ids: Vec<String>,
}

fn record_account_id(record: &OAuthRecord) -> Option<&str> {
    record
        .tokens
        .account_id
        .as_deref()
        .or(record.tokens.id_token.chatgpt_account_id.as_deref())
}

fn record_email(record: &OAuthRecord) -> Option<&str> {
    record.tokens.id_token.email.as_deref()
}

fn unique_record_match<F>(
    provider: &OAuthProvider,
    namespace: &str,
    mut predicate: F,
) -> Option<String>
where
    F: FnMut(&OAuthRecord) -> bool,
{
    let mut matched: Option<&OAuthRecord> = None;
    for record in &provider.records {
        if record.namespace != namespace || !predicate(record) {
            continue;
        }
        if matched.is_some() {
            return None;
        }
        matched = Some(record);
    }
    matched.map(|record| record.id.clone())
}

pub fn add_oauth_account(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
    mut tokens: TokenData,
    last_refresh: Option<DateTime<Utc>>,
    label: Option<String>,
) -> std::io::Result<String> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    let namespace = DEFAULT_OAUTH_NAMESPACE.to_string();
    update_auth_store(codex_home, &storage, default_lock_options(), |store| {
        let provider = ensure_oauth_provider(store, DEFAULT_OAUTH_PROVIDER_ID);
        let now = Utc::now();

        if tokens.account_id.is_none() {
            tokens.account_id = tokens.id_token.chatgpt_account_id.clone();
        }
        let account_id = tokens.account_id.as_deref();
        let email = tokens.id_token.email.as_deref();

        let existing_id = provider
            .records
            .iter()
            .find(|record| {
                record.namespace == namespace && record.tokens.refresh_token == tokens.refresh_token
            })
            .map(|record| record.id.clone());
        let existing_id = existing_id
            .or_else(|| {
                account_id.and_then(|id| {
                    unique_record_match(provider, &namespace, |record| {
                        record_account_id(record) == Some(id)
                    })
                })
            })
            .or_else(|| {
                email.and_then(|value| {
                    unique_record_match(provider, &namespace, |record| {
                        record_email(record) == Some(value)
                    })
                })
            });

        let record_id = if let Some(existing_id) = existing_id {
            if let Some(record) = find_record_mut(provider, &existing_id) {
                record.tokens = tokens;
                record.last_refresh = last_refresh.or(Some(now));
                record.updated_at = now;
                record.health.requires_relogin = false;
                if label.is_some() {
                    record.label = label;
                }
            }
            existing_id
        } else {
            let record_id = uuid::Uuid::new_v4().to_string();
            provider.records.push(OAuthRecord {
                id: record_id.clone(),
                namespace: namespace.clone(),
                label: label.or_else(|| tokens.id_token.email.clone()),
                tokens,
                last_refresh: last_refresh.or(Some(now)),
                created_at: now,
                updated_at: now,
                health: OAuthHealth::default(),
            });
            record_id
        };

        let order = provider.order.entry(namespace.clone()).or_default();
        if !order.contains(&record_id) {
            order.push(record_id.clone());
        }
        provider.active.insert(namespace.clone(), record_id.clone());
        store.auth_mode.get_or_insert(ApiAuthMode::Chatgpt);

        Ok((record_id, true))
    })
}

pub fn set_openai_api_key(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
    api_key: Option<String>,
) -> std::io::Result<()> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    with_store_lock(codex_home, default_lock_options(), || {
        let mut force_save = false;
        let mut store = match storage.load() {
            Ok(Some(store)) => store,
            Ok(None) => AuthStore::default(),
            Err(err) => {
                tracing::warn!("Failed to load auth store while setting API key: {err}");
                force_save = true;
                AuthStore::default()
            }
        };
        let changed = store.openai_api_key != api_key;
        store.openai_api_key = api_key;
        if store.openai_api_key.is_some() {
            store.auth_mode = Some(ApiAuthMode::ApiKey);
        } else if store.auth_mode == Some(ApiAuthMode::ApiKey) {
            store.auth_mode = None;
        }
        if changed || force_save {
            storage.save(&store)?;
        }
        Ok(())
    })
}

pub fn list_oauth_accounts(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<Vec<OAuthAccountSummary>> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    let store = storage.load()?.unwrap_or_default();
    let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
        Some(AuthProviderEntry::Oauth(provider)) => provider,
        _ => return Ok(Vec::new()),
    };

    let namespace = DEFAULT_OAUTH_NAMESPACE;
    let ordered = record_ids_for_namespace(provider, namespace);
    let active = active_record_id(provider, namespace);

    let mut out = Vec::new();
    for id in ordered {
        if let Some(record) = find_record(provider, &id) {
            let health = OAuthHealthSummary {
                cooldown_until: record.health.cooldown_until,
                exhausted_until: record.health.exhausted_until,
                requires_relogin: record.health.requires_relogin,
                last_status_code: record.health.last_status_code,
                last_error_at: record.health.last_error_at,
                success_count: record.health.success_count,
                failure_count: record.health.failure_count,
            };
            out.push(OAuthAccountSummary {
                record_id: record.id.clone(),
                namespace: record.namespace.clone(),
                label: record.label.clone(),
                email: record.tokens.id_token.email.clone(),
                account_id: record.tokens.account_id.clone(),
                last_refresh: record.last_refresh,
                created_at: record.created_at,
                updated_at: record.updated_at,
                health,
                active: Some(record.id.clone()) == active,
            });
        }
    }

    Ok(out)
}

pub fn remove_oauth_account(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
    record_id: &str,
) -> std::io::Result<bool> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    update_auth_store(codex_home, &storage, default_lock_options(), |store| {
        let mut remove_provider = false;
        let changed = match store.providers.get_mut(DEFAULT_OAUTH_PROVIDER_ID) {
            Some(AuthProviderEntry::Oauth(provider)) => {
                let before = provider.records.len();
                provider.records.retain(|record| record.id != record_id);
                if provider.records.len() == before {
                    return Ok((false, false));
                }

                let mut namespaces: Vec<String> = provider
                    .order
                    .keys()
                    .chain(provider.active.keys())
                    .map(std::string::ToString::to_string)
                    .collect();
                namespaces.sort();
                namespaces.dedup();

                for namespace in namespaces {
                    let ids = record_ids_for_namespace(provider, &namespace);
                    if ids.is_empty() {
                        provider.order.remove(&namespace);
                        provider.active.remove(&namespace);
                        continue;
                    }
                    provider.order.insert(namespace.clone(), ids.clone());
                    let next_active = match provider.active.get(&namespace) {
                        Some(active_id) if ids.contains(active_id) => active_id.clone(),
                        _ => ids[0].clone(),
                    };
                    provider.active.insert(namespace.clone(), next_active);
                }

                if provider.records.is_empty() {
                    remove_provider = true;
                }
                true
            }
            _ => return Ok((false, false)),
        };

        if remove_provider {
            store.providers.remove(DEFAULT_OAUTH_PROVIDER_ID);
        }
        Ok((changed, changed))
    })
}

pub fn remove_all_oauth_accounts(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<bool> {
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    update_auth_store(codex_home, &storage, default_lock_options(), |store| {
        let removed = store.providers.remove(DEFAULT_OAUTH_PROVIDER_ID).is_some();
        Ok((removed, removed))
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthConfig {
    pub codex_home: PathBuf,
    pub auth_credentials_store_mode: AuthCredentialsStoreMode,
    pub forced_login_method: Option<ForcedLoginMethod>,
    pub forced_chatgpt_workspace_id: Option<String>,
}

pub fn enforce_login_restrictions(config: &AuthConfig) -> std::io::Result<()> {
    let Some(auth) = load_auth(
        &config.codex_home,
        /*enable_codex_api_key_env*/ true,
        config.auth_credentials_store_mode,
    )?
    else {
        return Ok(());
    };

    if let Some(required_method) = config.forced_login_method {
        let method_violation = match (required_method, auth.auth_mode()) {
            (ForcedLoginMethod::Api, crate::AuthMode::ApiKey) => None,
            (ForcedLoginMethod::Chatgpt, crate::AuthMode::Chatgpt)
            | (ForcedLoginMethod::Chatgpt, crate::AuthMode::ChatgptAuthTokens) => None,
            (ForcedLoginMethod::Api, crate::AuthMode::Chatgpt)
            | (ForcedLoginMethod::Api, crate::AuthMode::ChatgptAuthTokens) => Some(
                "API key login is required, but ChatGPT is currently being used. Logging out."
                    .to_string(),
            ),
            (ForcedLoginMethod::Chatgpt, crate::AuthMode::ApiKey) => Some(
                "ChatGPT login is required, but an API key is currently being used. Logging out."
                    .to_string(),
            ),
        };

        if let Some(message) = method_violation {
            return logout_with_message(
                &config.codex_home,
                message,
                config.auth_credentials_store_mode,
            );
        }
    }

    if let Some(expected_account_id) = config.forced_chatgpt_workspace_id.as_deref() {
        if !auth.is_chatgpt_auth() {
            return Ok(());
        }

        let token_data = match auth.get_token_data() {
            Ok(data) => data,
            Err(err) => {
                return logout_with_message(
                    &config.codex_home,
                    format!(
                        "Failed to load ChatGPT credentials while enforcing workspace restrictions: {err}. Logging out."
                    ),
                    config.auth_credentials_store_mode,
                );
            }
        };

        // workspace is the external identifier for account id.
        let chatgpt_account_id = token_data.id_token.chatgpt_account_id.as_deref();
        if chatgpt_account_id != Some(expected_account_id) {
            let message = match chatgpt_account_id {
                Some(actual) => format!(
                    "Login is restricted to workspace {expected_account_id}, but current credentials belong to {actual}. Logging out."
                ),
                None => format!(
                    "Login is restricted to workspace {expected_account_id}, but current credentials lack a workspace identifier. Logging out."
                ),
            };
            return logout_with_message(
                &config.codex_home,
                message,
                config.auth_credentials_store_mode,
            );
        }
    }

    Ok(())
}

fn logout_with_message(
    codex_home: &Path,
    message: String,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<()> {
    // External auth tokens live in the ephemeral store, but persistent auth may still exist
    // from earlier logins. Clear both so a forced logout truly removes all active auth.
    let removal_result = logout_all_stores(codex_home, auth_credentials_store_mode);
    let error_message = match removal_result {
        Ok(_) => message,
        Err(err) => format!("{message}. Failed to remove auth.json: {err}"),
    };
    Err(std::io::Error::other(error_message))
}

fn logout_all_stores(
    codex_home: &Path,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<bool> {
    if auth_credentials_store_mode == AuthCredentialsStoreMode::Ephemeral {
        return logout(codex_home, AuthCredentialsStoreMode::Ephemeral);
    }
    let removed_ephemeral = logout(codex_home, AuthCredentialsStoreMode::Ephemeral)?;
    let removed_managed = logout(codex_home, auth_credentials_store_mode)?;
    Ok(removed_ephemeral || removed_managed)
}

fn chatgpt_auth_from_record(
    storage: Arc<dyn AuthStorageBackend>,
    record: &OAuthRecord,
) -> CodexAuth {
    let state = ChatgptAuthState {
        auth_dot_json: Arc::new(Mutex::new(Some(AuthDotJson {
            auth_mode: Some(ApiAuthMode::Chatgpt),
            openai_api_key: None,
            tokens: Some(record.tokens.clone()),
            last_refresh: record.last_refresh,
        }))),
        client: create_client(),
        record_id: Some(record.id.clone()),
    };
    CodexAuth::Chatgpt(ChatgptAuth { state, storage })
}

fn load_auth(
    codex_home: &Path,
    enable_codex_api_key_env: bool,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
) -> std::io::Result<Option<CodexAuth>> {
    // API key via env var takes precedence over any other auth method.
    if enable_codex_api_key_env && let Some(api_key) = read_codex_api_key_from_env() {
        return Ok(Some(CodexAuth::from_api_key(api_key.as_str())));
    }

    // External ChatGPT auth tokens live in the in-memory (ephemeral) store. Always check this
    // first so external auth takes precedence over any persisted credentials.
    let ephemeral_storage = create_auth_storage(
        codex_home.to_path_buf(),
        AuthCredentialsStoreMode::Ephemeral,
    );
    if let Some(store) = ephemeral_storage.load()? {
        let Some(auth_dot_json) =
            auth_dot_json_from_store(&store, DEFAULT_OAUTH_PROVIDER_ID, DEFAULT_OAUTH_NAMESPACE)
        else {
            return Ok(None);
        };
        let auth = CodexAuth::from_auth_dot_json(
            codex_home,
            auth_dot_json,
            AuthCredentialsStoreMode::Ephemeral,
        )?;
        return Ok(Some(auth));
    }

    // If the caller explicitly requested ephemeral auth, there is no persisted fallback.
    if auth_credentials_store_mode == AuthCredentialsStoreMode::Ephemeral {
        return Ok(None);
    }

    // Fall back to the configured persistent store (file/keyring/auto) for managed auth.
    let storage = create_auth_storage(codex_home.to_path_buf(), auth_credentials_store_mode);
    let store = match storage.load()? {
        Some(store) => store,
        None => return Ok(None),
    };
    if let Some(api_key) = &store.openai_api_key {
        return Ok(Some(CodexAuth::from_api_key(api_key)));
    }
    let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
        Some(AuthProviderEntry::Oauth(provider)) => provider,
        _ => return Ok(None),
    };
    let record_id = match preferred_record_id(provider, DEFAULT_OAUTH_NAMESPACE, Utc::now()) {
        Some(id) => id,
        None => return Ok(None),
    };
    let record = match find_record(provider, &record_id) {
        Some(record) => record,
        None => return Ok(None),
    };
    Ok(Some(chatgpt_auth_from_record(storage, record)))
}

// Persist refreshed tokens into auth storage and update last_refresh.
fn persist_tokens(
    codex_home: &Path,
    storage: &Arc<dyn AuthStorageBackend>,
    record_id: Option<&str>,
    id_token: Option<String>,
    access_token: Option<String>,
    refresh_token: Option<String>,
) -> std::io::Result<AuthDotJson> {
    update_auth_store(codex_home, storage, default_lock_options(), |store| {
        let openai_api_key = store.openai_api_key.clone();
        let (tokens, last_refresh) = {
            let provider = ensure_oauth_provider(store, DEFAULT_OAUTH_PROVIDER_ID);
            let namespace = DEFAULT_OAUTH_NAMESPACE;
            let mut target_id = record_id.map(std::string::ToString::to_string);
            if let Some(id) = &target_id
                && !provider.records.iter().any(|record| record.id == *id)
            {
                target_id = None;
            }
            if target_id.is_none()
                && let Some(refresh) = refresh_token.as_deref()
            {
                target_id = provider
                    .records
                    .iter()
                    .find(|record| {
                        record.namespace == namespace && record.tokens.refresh_token == refresh
                    })
                    .map(|record| record.id.clone());
            }
            if target_id.is_none() {
                target_id = active_record_id(provider, namespace);
            }

            let target_id =
                target_id.ok_or_else(|| std::io::Error::other("Token data is not available."))?;
            let record = find_record_mut(provider, &target_id)
                .ok_or_else(|| std::io::Error::other("Token data is not available."))?;
            if let Some(id_token) = id_token {
                record.tokens.id_token =
                    parse_chatgpt_jwt_claims(&id_token).map_err(std::io::Error::other)?;
            }
            if let Some(access_token) = access_token {
                record.tokens.access_token = access_token;
            }
            if let Some(refresh_token) = refresh_token {
                record.tokens.refresh_token = refresh_token;
            }
            record.last_refresh = Some(Utc::now());
            record.updated_at = Utc::now();
            (record.tokens.clone(), record.last_refresh)
        };

        Ok((
            AuthDotJson {
                auth_mode: store.auth_mode.or(Some(ApiAuthMode::Chatgpt)),
                openai_api_key,
                tokens: Some(tokens),
                last_refresh,
            },
            true,
        ))
    })
}

// Requests refreshed ChatGPT OAuth tokens from the auth service using a refresh token.
// The caller is responsible for persisting any returned tokens.
async fn request_chatgpt_token_refresh(
    refresh_token: String,
    client: &CodexHttpClient,
) -> Result<RefreshResponse, RefreshTokenError> {
    let refresh_request = RefreshRequest {
        client_id: CLIENT_ID,
        grant_type: "refresh_token",
        refresh_token,
    };

    let endpoint = refresh_token_endpoint();

    // Use shared client factory to include standard headers
    let response = client
        .post(endpoint.as_str())
        .header("Content-Type", "application/json")
        .json(&refresh_request)
        .send()
        .await
        .map_err(|err| RefreshTokenError::Transient(std::io::Error::other(err)))?;

    let status = response.status();
    if status.is_success() {
        let refresh_response = response
            .json::<RefreshResponse>()
            .await
            .map_err(|err| RefreshTokenError::Transient(std::io::Error::other(err)))?;
        Ok(refresh_response)
    } else {
        let body = response.text().await.unwrap_or_default();
        tracing::error!("Failed to refresh token: {status}: {body}");
        if status == StatusCode::UNAUTHORIZED {
            let failed = classify_refresh_token_failure(&body);
            Err(RefreshTokenError::Permanent(failed))
        } else {
            let message = try_parse_error_message(&body);
            Err(RefreshTokenError::Transient(std::io::Error::other(
                format!("Failed to refresh token: {status}: {message}"),
            )))
        }
    }
}

fn classify_refresh_token_failure(body: &str) -> RefreshTokenFailedError {
    let code = extract_refresh_token_error_code(body);

    let normalized_code = code.as_deref().map(str::to_ascii_lowercase);
    let reason = match normalized_code.as_deref() {
        Some("refresh_token_expired") => RefreshTokenFailedReason::Expired,
        Some("refresh_token_reused") => RefreshTokenFailedReason::Exhausted,
        Some("refresh_token_invalidated") => RefreshTokenFailedReason::Revoked,
        _ => RefreshTokenFailedReason::Other,
    };

    if reason == RefreshTokenFailedReason::Other {
        tracing::warn!(
            backend_code = normalized_code.as_deref(),
            backend_body = body,
            "Encountered unknown 401 response while refreshing token"
        );
    }

    let message = match reason {
        RefreshTokenFailedReason::Expired => REFRESH_TOKEN_EXPIRED_MESSAGE.to_string(),
        RefreshTokenFailedReason::Exhausted => REFRESH_TOKEN_REUSED_MESSAGE.to_string(),
        RefreshTokenFailedReason::Revoked => REFRESH_TOKEN_INVALIDATED_MESSAGE.to_string(),
        RefreshTokenFailedReason::Other => REFRESH_TOKEN_UNKNOWN_MESSAGE.to_string(),
    };

    RefreshTokenFailedError::new(reason, message)
}

fn extract_refresh_token_error_code(body: &str) -> Option<String> {
    if body.trim().is_empty() {
        return None;
    }

    let Value::Object(map) = serde_json::from_str::<Value>(body).ok()? else {
        return None;
    };

    if let Some(error_value) = map.get("error") {
        match error_value {
            Value::Object(obj) => {
                if let Some(code) = obj.get("code").and_then(Value::as_str) {
                    return Some(code.to_string());
                }
            }
            Value::String(code) => {
                return Some(code.to_string());
            }
            _ => {}
        }
    }

    map.get("code").and_then(Value::as_str).map(str::to_string)
}

#[derive(Serialize)]
struct RefreshRequest {
    client_id: &'static str,
    grant_type: &'static str,
    refresh_token: String,
}

#[derive(Deserialize, Clone)]
struct RefreshResponse {
    id_token: Option<String>,
    access_token: Option<String>,
    refresh_token: Option<String>,
}

// Shared constant for token refresh (client id used for oauth token refresh flow)
pub const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";

fn refresh_token_endpoint() -> String {
    std::env::var(REFRESH_TOKEN_URL_OVERRIDE_ENV_VAR)
        .unwrap_or_else(|_| REFRESH_TOKEN_URL.to_string())
}

impl AuthDotJson {
    fn from_external_tokens(external: &ExternalAuthTokens) -> std::io::Result<Self> {
        let mut token_info =
            parse_chatgpt_jwt_claims(&external.access_token).map_err(std::io::Error::other)?;
        token_info.chatgpt_account_id = Some(external.chatgpt_account_id.clone());
        token_info.chatgpt_plan_type = external
            .chatgpt_plan_type
            .as_deref()
            .map(InternalPlanType::from_raw_value)
            .or(token_info.chatgpt_plan_type)
            .or(Some(InternalPlanType::Unknown("unknown".to_string())));
        let tokens = TokenData {
            id_token: token_info,
            access_token: external.access_token.clone(),
            refresh_token: String::new(),
            account_id: Some(external.chatgpt_account_id.clone()),
        };

        Ok(Self {
            auth_mode: Some(ApiAuthMode::ChatgptAuthTokens),
            openai_api_key: None,
            tokens: Some(tokens),
            last_refresh: Some(Utc::now()),
        })
    }

    fn from_external_access_token(
        access_token: &str,
        chatgpt_account_id: &str,
        chatgpt_plan_type: Option<&str>,
    ) -> std::io::Result<Self> {
        let external = ExternalAuthTokens {
            access_token: access_token.to_string(),
            chatgpt_account_id: chatgpt_account_id.to_string(),
            chatgpt_plan_type: chatgpt_plan_type.map(str::to_string),
        };
        Self::from_external_tokens(&external)
    }

    fn resolved_mode(&self) -> ApiAuthMode {
        if let Some(mode) = self.auth_mode {
            return mode;
        }
        if self.openai_api_key.is_some() {
            return ApiAuthMode::ApiKey;
        }
        ApiAuthMode::Chatgpt
    }

    fn storage_mode(
        &self,
        auth_credentials_store_mode: AuthCredentialsStoreMode,
    ) -> AuthCredentialsStoreMode {
        if self.resolved_mode() == ApiAuthMode::ChatgptAuthTokens {
            AuthCredentialsStoreMode::Ephemeral
        } else {
            auth_credentials_store_mode
        }
    }
}

/// Internal cached auth state.
#[derive(Clone)]
struct CachedAuth {
    auth: Option<CodexAuth>,
    /// Callback used to refresh external auth by asking the parent app for new tokens.
    external_refresher: Option<Arc<dyn ExternalAuthRefresher>>,
}

impl Debug for CachedAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedAuth")
            .field(
                "auth_mode",
                &self.auth.as_ref().map(CodexAuth::api_auth_mode),
            )
            .field(
                "external_refresher",
                &self.external_refresher.as_ref().map(|_| "present"),
            )
            .finish()
    }
}

enum UnauthorizedRecoveryStep {
    Reload,
    RefreshToken,
    ExternalRefresh,
    Done,
}

enum ReloadOutcome {
    /// Reload was performed and the cached auth changed
    ReloadedChanged,
    /// Reload was performed and the cached auth remained the same
    ReloadedNoChange,
    /// Reload was skipped (missing or mismatched account id)
    Skipped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnauthorizedRecoveryMode {
    Managed,
    External,
}

// UnauthorizedRecovery is a state machine that handles an attempt to refresh the authentication when requests
// to API fail with 401 status code.
// The client calls next() every time it encounters a 401 error, one time per retry.
// For API key based authentication, we don't do anything and let the error bubble to the user.
//
// For ChatGPT based authentication, we:
// 1. Attempt to reload the auth data from disk. We only reload if the account id matches the one the current process is running as.
// 2. Attempt to refresh the token using OAuth token refresh flow.
// If after both steps the server still responds with 401 we let the error bubble to the user.
//
// For external ChatGPT auth tokens (chatgptAuthTokens), UnauthorizedRecovery does not touch disk or refresh
// tokens locally. Instead it calls the ExternalAuthRefresher (account/chatgptAuthTokens/refresh) to ask the
// parent app for new tokens, stores them in the ephemeral auth store, and retries once.
pub struct UnauthorizedRecovery {
    manager: Arc<AuthManager>,
    step: UnauthorizedRecoveryStep,
    expected_account_id: Option<String>,
    mode: UnauthorizedRecoveryMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnauthorizedRecoveryStepResult {
    auth_state_changed: Option<bool>,
}

impl UnauthorizedRecoveryStepResult {
    pub fn auth_state_changed(&self) -> Option<bool> {
        self.auth_state_changed
    }
}

impl UnauthorizedRecovery {
    fn new(manager: Arc<AuthManager>) -> Self {
        let cached_auth = manager.auth_cached();
        let expected_account_id = cached_auth.as_ref().and_then(CodexAuth::get_account_id);
        let mode = if cached_auth
            .as_ref()
            .is_some_and(CodexAuth::is_external_chatgpt_tokens)
        {
            UnauthorizedRecoveryMode::External
        } else {
            UnauthorizedRecoveryMode::Managed
        };
        let step = match mode {
            UnauthorizedRecoveryMode::Managed => UnauthorizedRecoveryStep::Reload,
            UnauthorizedRecoveryMode::External => UnauthorizedRecoveryStep::ExternalRefresh,
        };
        Self {
            manager,
            step,
            expected_account_id,
            mode,
        }
    }

    pub fn has_next(&self) -> bool {
        if !self
            .manager
            .auth_cached()
            .as_ref()
            .is_some_and(CodexAuth::is_chatgpt_auth)
        {
            return false;
        }

        if self.mode == UnauthorizedRecoveryMode::External
            && !self.manager.has_external_auth_refresher()
        {
            return false;
        }

        !matches!(self.step, UnauthorizedRecoveryStep::Done)
    }

    pub fn unavailable_reason(&self) -> &'static str {
        if !self
            .manager
            .auth_cached()
            .as_ref()
            .is_some_and(CodexAuth::is_chatgpt_auth)
        {
            return "not_chatgpt_auth";
        }

        if self.mode == UnauthorizedRecoveryMode::External
            && !self.manager.has_external_auth_refresher()
        {
            return "no_external_refresher";
        }

        if matches!(self.step, UnauthorizedRecoveryStep::Done) {
            return "recovery_exhausted";
        }

        "ready"
    }

    pub fn mode_name(&self) -> &'static str {
        match self.mode {
            UnauthorizedRecoveryMode::Managed => "managed",
            UnauthorizedRecoveryMode::External => "external",
        }
    }

    pub fn step_name(&self) -> &'static str {
        match self.step {
            UnauthorizedRecoveryStep::Reload => "reload",
            UnauthorizedRecoveryStep::RefreshToken => "refresh_token",
            UnauthorizedRecoveryStep::ExternalRefresh => "external_refresh",
            UnauthorizedRecoveryStep::Done => "done",
        }
    }

    pub async fn next(&mut self) -> Result<UnauthorizedRecoveryStepResult, RefreshTokenError> {
        if !self.has_next() {
            return Err(RefreshTokenError::Permanent(RefreshTokenFailedError::new(
                RefreshTokenFailedReason::Other,
                "No more recovery steps available.",
            )));
        }

        match self.step {
            UnauthorizedRecoveryStep::Reload => {
                match self
                    .manager
                    .reload_if_account_id_matches(self.expected_account_id.as_deref())
                {
                    ReloadOutcome::ReloadedChanged => {
                        self.step = UnauthorizedRecoveryStep::RefreshToken;
                        return Ok(UnauthorizedRecoveryStepResult {
                            auth_state_changed: Some(true),
                        });
                    }
                    ReloadOutcome::ReloadedNoChange => {
                        self.step = UnauthorizedRecoveryStep::RefreshToken;
                        return Ok(UnauthorizedRecoveryStepResult {
                            auth_state_changed: Some(false),
                        });
                    }
                    ReloadOutcome::Skipped => {
                        self.step = UnauthorizedRecoveryStep::Done;
                        return Err(RefreshTokenError::Permanent(RefreshTokenFailedError::new(
                            RefreshTokenFailedReason::Other,
                            REFRESH_TOKEN_ACCOUNT_MISMATCH_MESSAGE.to_string(),
                        )));
                    }
                }
            }
            UnauthorizedRecoveryStep::RefreshToken => {
                self.manager.refresh_token_from_authority().await?;
                self.step = UnauthorizedRecoveryStep::Done;
                return Ok(UnauthorizedRecoveryStepResult {
                    auth_state_changed: Some(true),
                });
            }
            UnauthorizedRecoveryStep::ExternalRefresh => {
                self.manager
                    .refresh_external_auth(ExternalAuthRefreshReason::Unauthorized)
                    .await?;
                self.step = UnauthorizedRecoveryStep::Done;
                return Ok(UnauthorizedRecoveryStepResult {
                    auth_state_changed: Some(true),
                });
            }
            UnauthorizedRecoveryStep::Done => {}
        }
        Ok(UnauthorizedRecoveryStepResult {
            auth_state_changed: None,
        })
    }
}

/// Central manager providing a single source of truth for auth.json derived
/// authentication data. It loads once (or on preference change) and then
/// hands out cloned `CodexAuth` values so the rest of the program has a
/// consistent snapshot.
///
/// External modifications to `auth.json` will NOT be observed until
/// `reload()` is called explicitly. This matches the design goal of avoiding
/// different parts of the program seeing inconsistent auth data mid‑run.
#[derive(Debug)]
pub struct AuthManager {
    codex_home: PathBuf,
    inner: RwLock<CachedAuth>,
    enable_codex_api_key_env: bool,
    auth_credentials_store_mode: AuthCredentialsStoreMode,
    forced_chatgpt_workspace_id: RwLock<Option<String>>,
}

impl AuthManager {
    /// Create a new manager loading the initial auth using the provided
    /// preferred auth method. Errors loading auth are swallowed; `auth()` will
    /// simply return `None` in that case so callers can treat it as an
    /// unauthenticated state.
    pub fn new(
        codex_home: PathBuf,
        enable_codex_api_key_env: bool,
        auth_credentials_store_mode: AuthCredentialsStoreMode,
    ) -> Self {
        let managed_auth = load_auth(
            &codex_home,
            enable_codex_api_key_env,
            auth_credentials_store_mode,
        )
        .ok()
        .flatten();
        Self {
            codex_home,
            inner: RwLock::new(CachedAuth {
                auth: managed_auth,
                external_refresher: None,
            }),
            enable_codex_api_key_env,
            auth_credentials_store_mode,
            forced_chatgpt_workspace_id: RwLock::new(None),
        }
    }

    /// Create an AuthManager with a specific CodexAuth, for testing only.
    pub fn from_auth_for_testing(auth: CodexAuth) -> Arc<Self> {
        let cached = CachedAuth {
            auth: Some(auth),
            external_refresher: None,
        };

        Arc::new(Self {
            codex_home: PathBuf::from("non-existent"),
            inner: RwLock::new(cached),
            enable_codex_api_key_env: false,
            auth_credentials_store_mode: AuthCredentialsStoreMode::File,
            forced_chatgpt_workspace_id: RwLock::new(None),
        })
    }

    /// Create an AuthManager with a specific CodexAuth and codex home, for testing only.
    pub fn from_auth_for_testing_with_home(auth: CodexAuth, codex_home: PathBuf) -> Arc<Self> {
        let cached = CachedAuth {
            auth: Some(auth),
            external_refresher: None,
        };
        Arc::new(Self {
            codex_home,
            inner: RwLock::new(cached),
            enable_codex_api_key_env: false,
            auth_credentials_store_mode: AuthCredentialsStoreMode::File,
            forced_chatgpt_workspace_id: RwLock::new(None),
        })
    }

    /// Current cached auth (clone) without attempting a refresh.
    pub fn auth_cached(&self) -> Option<CodexAuth> {
        self.inner.read().ok().and_then(|c| c.auth.clone())
    }

    /// Current cached auth (clone). May be `None` if not logged in or load failed.
    /// Refreshes cached ChatGPT tokens if they are stale before returning.
    pub async fn auth(&self) -> Option<CodexAuth> {
        let auth = self.auth_cached()?;
        if let Err(err) = self.refresh_if_stale(&auth).await {
            tracing::error!("Failed to refresh token: {}", err);
            return Some(auth);
        }
        self.auth_cached()
    }

    fn auth_storage(&self) -> Arc<dyn AuthStorageBackend> {
        create_auth_storage(self.codex_home.clone(), self.auth_credentials_store_mode)
    }

    pub fn auth_for_record(&self, record_id: &str) -> Option<CodexAuth> {
        let storage = self.auth_storage();
        let store = storage.load().ok().flatten()?;
        let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
            Some(AuthProviderEntry::Oauth(provider)) => provider,
            _ => return None,
        };
        let record = find_record(provider, record_id)?;
        Some(chatgpt_auth_from_record(storage, record))
    }

    pub fn oauth_snapshot(&self, namespace: &str) -> std::io::Result<OAuthPoolSnapshot> {
        let storage = self.auth_storage();
        let store = storage.load()?.unwrap_or_default();
        let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
            Some(AuthProviderEntry::Oauth(provider)) => provider,
            _ => {
                return Ok(OAuthPoolSnapshot {
                    records: Vec::new(),
                    ordered_ids: Vec::new(),
                });
            }
        };
        let namespace = normalize_oauth_namespace(namespace);
        let ordered_ids = record_ids_for_namespace(provider, &namespace);
        let records = provider
            .records
            .iter()
            .filter(|record| record.namespace == namespace)
            .map(|record| OAuthPoolRecord {
                id: record.id.clone(),
            })
            .collect();
        Ok(OAuthPoolSnapshot {
            records,
            ordered_ids,
        })
    }

    pub fn oauth_rotation_summary(&self) -> std::io::Result<Option<OAuthRotationSummary>> {
        let storage = self.auth_storage();
        let store = storage.load()?.unwrap_or_default();
        let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
            Some(AuthProviderEntry::Oauth(provider)) => provider,
            _ => return Ok(None),
        };
        let namespace = normalize_oauth_namespace(DEFAULT_OAUTH_NAMESPACE);
        let records: Vec<_> = provider
            .records
            .iter()
            .filter(|record| record.namespace == namespace)
            .collect();
        if records.len() <= 1 {
            return Ok(None);
        }

        let now = Utc::now();
        let mut summary = OAuthRotationSummary {
            total: records.len(),
            ready: 0,
            cooldown: 0,
            exhausted: 0,
            requires_relogin: 0,
        };

        for record in records {
            let health = &record.health;
            if health.requires_relogin {
                summary.requires_relogin += 1;
            } else if health.exhausted_until.is_some_and(|until| until > now) {
                summary.exhausted += 1;
            } else if health.cooldown_until.is_some_and(|until| until > now) {
                summary.cooldown += 1;
            } else {
                summary.ready += 1;
            }
        }

        Ok(Some(summary))
    }

    pub fn oauth_move_to_back(&self, namespace: &str, record_id: &str) -> std::io::Result<()> {
        let storage = self.auth_storage();
        let namespace = normalize_oauth_namespace(namespace);
        update_auth_store_best_effort(&self.codex_home, &storage, |store| {
            let provider = match store.providers.get_mut(DEFAULT_OAUTH_PROVIDER_ID) {
                Some(AuthProviderEntry::Oauth(provider)) => provider,
                _ => return Ok(false),
            };
            let mut order = record_ids_for_namespace(provider, &namespace);
            if order.is_empty() {
                return Ok(false);
            }
            if let Some(pos) = order.iter().position(|id| id == record_id) {
                let id = order.remove(pos);
                order.push(id);
            } else {
                return Ok(false);
            }
            provider.order.insert(namespace.clone(), order.clone());
            if let Some(first) = order.first() {
                provider.active.insert(namespace.clone(), first.clone());
            }
            Ok(true)
        })
    }

    /// Force a reload of the auth information from auth.json. Returns
    /// whether the auth value changed.
    pub fn reload(&self) -> bool {
        tracing::info!("Reloading auth");
        let new_auth = self.load_auth_from_storage();
        self.set_cached_auth(new_auth)
    }

    fn reload_if_account_id_matches(&self, expected_account_id: Option<&str>) -> ReloadOutcome {
        let expected_account_id = match expected_account_id {
            Some(account_id) => account_id,
            None => {
                tracing::info!("Skipping auth reload because no account id is available.");
                return ReloadOutcome::Skipped;
            }
        };

        let new_auth = self.load_auth_from_storage();
        let new_account_id = new_auth.as_ref().and_then(CodexAuth::get_account_id);

        if new_account_id.as_deref() != Some(expected_account_id) {
            let found_account_id = new_account_id.as_deref().unwrap_or("unknown");
            tracing::info!(
                "Skipping auth reload due to account id mismatch (expected: {expected_account_id}, found: {found_account_id})"
            );
            return ReloadOutcome::Skipped;
        }

        tracing::info!("Reloading auth for account {expected_account_id}");
        let cached_before_reload = self.auth_cached();
        let auth_changed =
            !Self::auths_equal_for_refresh(cached_before_reload.as_ref(), new_auth.as_ref());
        self.set_cached_auth(new_auth);
        if auth_changed {
            ReloadOutcome::ReloadedChanged
        } else {
            ReloadOutcome::ReloadedNoChange
        }
    }

    fn auths_equal_for_refresh(a: Option<&CodexAuth>, b: Option<&CodexAuth>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => match (a.api_auth_mode(), b.api_auth_mode()) {
                (ApiAuthMode::ApiKey, ApiAuthMode::ApiKey) => a.api_key() == b.api_key(),
                (ApiAuthMode::Chatgpt, ApiAuthMode::Chatgpt)
                | (ApiAuthMode::ChatgptAuthTokens, ApiAuthMode::ChatgptAuthTokens) => {
                    a.get_current_auth_json() == b.get_current_auth_json()
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn auths_equal(a: Option<&CodexAuth>, b: Option<&CodexAuth>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    }

    fn load_auth_from_storage(&self) -> Option<CodexAuth> {
        load_auth(
            &self.codex_home,
            self.enable_codex_api_key_env,
            self.auth_credentials_store_mode,
        )
        .ok()
        .flatten()
    }

    fn set_cached_auth(&self, new_auth: Option<CodexAuth>) -> bool {
        if let Ok(mut guard) = self.inner.write() {
            let previous = guard.auth.as_ref();
            let changed = !AuthManager::auths_equal(previous, new_auth.as_ref());
            tracing::info!("Reloaded auth, changed: {changed}");
            guard.auth = new_auth;
            changed
        } else {
            false
        }
    }

    pub fn set_external_auth_refresher(&self, refresher: Arc<dyn ExternalAuthRefresher>) {
        if let Ok(mut guard) = self.inner.write() {
            guard.external_refresher = Some(refresher);
        }
    }

    pub fn clear_external_auth_refresher(&self) {
        if let Ok(mut guard) = self.inner.write() {
            guard.external_refresher = None;
        }
    }

    pub fn set_forced_chatgpt_workspace_id(&self, workspace_id: Option<String>) {
        if let Ok(mut guard) = self.forced_chatgpt_workspace_id.write() {
            *guard = workspace_id;
        }
    }

    pub fn forced_chatgpt_workspace_id(&self) -> Option<String> {
        self.forced_chatgpt_workspace_id
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    pub fn has_external_auth_refresher(&self) -> bool {
        self.inner
            .read()
            .ok()
            .map(|guard| guard.external_refresher.is_some())
            .unwrap_or(false)
    }

    pub fn is_external_auth_active(&self) -> bool {
        self.auth_cached()
            .as_ref()
            .is_some_and(CodexAuth::is_external_chatgpt_tokens)
    }

    pub fn codex_api_key_env_enabled(&self) -> bool {
        self.enable_codex_api_key_env
    }

    /// Convenience constructor returning an `Arc` wrapper.
    pub fn shared(
        codex_home: PathBuf,
        enable_codex_api_key_env: bool,
        auth_credentials_store_mode: AuthCredentialsStoreMode,
    ) -> Arc<Self> {
        Arc::new(Self::new(
            codex_home,
            enable_codex_api_key_env,
            auth_credentials_store_mode,
        ))
    }

    pub fn unauthorized_recovery(self: &Arc<Self>) -> UnauthorizedRecovery {
        UnauthorizedRecovery::new(Arc::clone(self))
    }

    /// Attempt to refresh the token by first performing a guarded reload. Auth
    /// is reloaded from storage only when the account id matches the currently
    /// cached account id. If the persisted token differs from the cached token, we
    /// can assume that some other instance already refreshed it. If the persisted
    /// token is the same as the cached, then ask the token authority to refresh.
    pub async fn refresh_token(&self) -> Result<(), RefreshTokenError> {
        let auth_before_reload = self.auth_cached();
        let expected_account_id = auth_before_reload
            .as_ref()
            .and_then(CodexAuth::get_account_id);

        match self.reload_if_account_id_matches(expected_account_id.as_deref()) {
            ReloadOutcome::ReloadedChanged => {
                tracing::info!("Skipping token refresh because auth changed after guarded reload.");
                Ok(())
            }
            ReloadOutcome::ReloadedNoChange => self.refresh_token_from_authority().await,
            ReloadOutcome::Skipped => {
                Err(RefreshTokenError::Permanent(RefreshTokenFailedError::new(
                    RefreshTokenFailedReason::Other,
                    REFRESH_TOKEN_ACCOUNT_MISMATCH_MESSAGE.to_string(),
                )))
            }
        }
    }

    /// Attempt to refresh the current auth token from the authority that issued
    /// the token. On success, reloads the auth state from disk so other components
    /// observe refreshed token. If the token refresh fails, returns the error to
    /// the caller.
    pub async fn refresh_token_from_authority(&self) -> Result<(), RefreshTokenError> {
        tracing::info!("Refreshing token");

        let auth = match self.auth_cached() {
            Some(auth) => auth,
            None => return Ok(()),
        };
        match auth {
            CodexAuth::ChatgptAuthTokens(_) => {
                self.refresh_external_auth(ExternalAuthRefreshReason::Unauthorized)
                    .await
            }
            CodexAuth::Chatgpt(chatgpt_auth) => {
                let token_data = chatgpt_auth.current_token_data().ok_or_else(|| {
                    RefreshTokenError::Transient(std::io::Error::other(
                        "Token data is not available.",
                    ))
                })?;
                self.refresh_and_persist_chatgpt_token(&chatgpt_auth, token_data.refresh_token)
                    .await?;
                Ok(())
            }
            CodexAuth::ApiKey(_) => Ok(()),
        }
    }

    /// Log out by deleting the on‑disk auth.json (if present). Returns Ok(true)
    /// if a file was removed, Ok(false) if no auth file existed. On success,
    /// reloads the in‑memory auth cache so callers immediately observe the
    /// unauthenticated state.
    pub fn logout(&self) -> std::io::Result<bool> {
        let removed = logout_all_stores(&self.codex_home, self.auth_credentials_store_mode)?;
        // Always reload to clear any cached auth (even if file absent).
        self.reload();
        Ok(removed)
    }

    pub fn get_api_auth_mode(&self) -> Option<ApiAuthMode> {
        self.auth_cached().as_ref().map(CodexAuth::api_auth_mode)
    }

    pub fn auth_mode(&self) -> Option<crate::AuthMode> {
        self.auth_cached().as_ref().map(CodexAuth::auth_mode)
    }

    fn update_oauth_health_success(record: &mut OAuthRecord, status_code: u16) {
        let prev = record.health.clone();
        record.health = OAuthHealth {
            cooldown_until: None,
            exhausted_until: None,
            requires_relogin: false,
            last_status_code: Some(status_code),
            last_error_at: None,
            success_count: prev.success_count + 1,
            failure_count: prev.failure_count,
        };
    }

    fn update_oauth_health_failure(
        record: &mut OAuthRecord,
        status_code: u16,
        cooldown_until: Option<DateTime<Utc>>,
        exhausted_until: Option<DateTime<Utc>>,
        requires_relogin: Option<bool>,
        now: DateTime<Utc>,
    ) {
        let prev = record.health.clone();
        let prev_cooldown = prev.cooldown_until.filter(|until| *until > now);
        let prev_exhausted = prev.exhausted_until.filter(|until| *until > now);
        record.health = OAuthHealth {
            cooldown_until: cooldown_until.or(prev_cooldown),
            exhausted_until: exhausted_until.or(prev_exhausted),
            requires_relogin: requires_relogin.unwrap_or(prev.requires_relogin),
            last_status_code: Some(status_code),
            last_error_at: Some(now),
            success_count: prev.success_count,
            failure_count: prev.failure_count + 1,
        };
    }

    pub fn oauth_record_outcome(
        &self,
        record_id: &str,
        status_code: u16,
        ok: bool,
        cooldown_until: Option<DateTime<Utc>>,
    ) -> std::io::Result<()> {
        let storage = self.auth_storage();
        update_auth_store_best_effort(&self.codex_home, &storage, |store| {
            let provider = match store.providers.get_mut(DEFAULT_OAUTH_PROVIDER_ID) {
                Some(AuthProviderEntry::Oauth(provider)) => provider,
                _ => return Ok(false),
            };
            let record = match find_record_mut(provider, record_id) {
                Some(record) => record,
                None => return Ok(false),
            };
            let now = Utc::now();
            if ok {
                Self::update_oauth_health_success(record, status_code);
            } else {
                Self::update_oauth_health_failure(
                    record,
                    status_code,
                    cooldown_until,
                    /*exhausted_until*/ None,
                    /*requires_relogin*/ None,
                    now,
                );
            }
            record.updated_at = now;
            Ok(true)
        })
    }

    pub fn oauth_record_requires_relogin(
        &self,
        record_id: &str,
        status_code: u16,
    ) -> std::io::Result<()> {
        let storage = self.auth_storage();
        update_auth_store_best_effort(&self.codex_home, &storage, |store| {
            let provider = match store.providers.get_mut(DEFAULT_OAUTH_PROVIDER_ID) {
                Some(AuthProviderEntry::Oauth(provider)) => provider,
                _ => return Ok(false),
            };
            let record = match find_record_mut(provider, record_id) {
                Some(record) => record,
                None => return Ok(false),
            };
            let now = Utc::now();
            Self::update_oauth_health_failure(
                record,
                status_code,
                /*cooldown_until*/ None,
                /*exhausted_until*/ None,
                Some(true),
                now,
            );
            record.updated_at = now;
            Ok(true)
        })
    }

    pub fn oauth_record_exhausted(
        &self,
        record_id: &str,
        status_code: u16,
        exhausted_until: Option<DateTime<Utc>>,
    ) -> std::io::Result<()> {
        let storage = self.auth_storage();
        update_auth_store_best_effort(&self.codex_home, &storage, |store| {
            let provider = match store.providers.get_mut(DEFAULT_OAUTH_PROVIDER_ID) {
                Some(AuthProviderEntry::Oauth(provider)) => provider,
                _ => return Ok(false),
            };
            let record = match find_record_mut(provider, record_id) {
                Some(record) => record,
                None => return Ok(false),
            };
            let now = Utc::now();
            Self::update_oauth_health_failure(
                record,
                status_code,
                /*cooldown_until*/ None,
                exhausted_until,
                /*requires_relogin*/ None,
                now,
            );
            record.updated_at = now;
            Ok(true)
        })
    }

    pub async fn refresh_record(&self, record_id: &str) -> Result<(), RefreshTokenError> {
        let storage = self.auth_storage();
        let store = storage
            .load()
            .map_err(RefreshTokenError::Transient)?
            .ok_or_else(|| {
                RefreshTokenError::Transient(std::io::Error::other("Token data is not available."))
            })?;
        let provider = match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
            Some(AuthProviderEntry::Oauth(provider)) => provider,
            _ => {
                return Err(RefreshTokenError::Transient(std::io::Error::other(
                    "Token data is not available.",
                )));
            }
        };
        let record = find_record(provider, record_id).ok_or_else(|| {
            RefreshTokenError::Transient(std::io::Error::other("Token data is not available."))
        })?;
        let refresh_token = record.tokens.refresh_token.clone();
        let access_token = record.tokens.access_token.clone();
        let client = create_client();
        let refresh_response =
            match request_chatgpt_token_refresh(refresh_token.clone(), &client).await {
                Ok(response) => response,
                Err(err) => {
                    let refreshed_elsewhere = match storage.load().ok().flatten() {
                        Some(store) => match store.providers.get(DEFAULT_OAUTH_PROVIDER_ID) {
                            Some(AuthProviderEntry::Oauth(provider)) => {
                                find_record(provider, record_id).is_some_and(|latest| {
                                    latest.tokens.refresh_token != refresh_token
                                        || latest.tokens.access_token != access_token
                                })
                            }
                            _ => false,
                        },
                        None => false,
                    };

                    if refreshed_elsewhere {
                        if matches!(
                            self.auth_cached().as_ref(),
                            Some(CodexAuth::Chatgpt(auth)) if auth.record_id() == Some(record_id)
                        ) {
                            self.reload();
                        }
                        return Ok(());
                    }

                    return Err(err);
                }
            };
        persist_tokens(
            &self.codex_home,
            &storage,
            Some(record_id),
            refresh_response.id_token,
            refresh_response.access_token,
            refresh_response.refresh_token,
        )
        .map_err(RefreshTokenError::from)?;

        if matches!(
            self.auth_cached().as_ref(),
            Some(CodexAuth::Chatgpt(auth)) if auth.record_id() == Some(record_id)
        ) {
            self.reload();
        }
        Ok(())
    }

    async fn refresh_if_stale(&self, auth: &CodexAuth) -> Result<bool, RefreshTokenError> {
        let chatgpt_auth = match auth {
            CodexAuth::Chatgpt(chatgpt_auth) => chatgpt_auth,
            _ => return Ok(false),
        };

        let auth_dot_json = match chatgpt_auth.current_auth_json() {
            Some(auth_dot_json) => auth_dot_json,
            None => return Ok(false),
        };
        let tokens = match auth_dot_json.tokens {
            Some(tokens) => tokens,
            None => return Ok(false),
        };
        let last_refresh = match auth_dot_json.last_refresh {
            Some(last_refresh) => last_refresh,
            None => return Ok(false),
        };
        if last_refresh >= Utc::now() - chrono::Duration::days(TOKEN_REFRESH_INTERVAL) {
            return Ok(false);
        }
        self.refresh_and_persist_chatgpt_token(chatgpt_auth, tokens.refresh_token)
            .await?;
        Ok(true)
    }

    async fn refresh_external_auth(
        &self,
        reason: ExternalAuthRefreshReason,
    ) -> Result<(), RefreshTokenError> {
        let forced_chatgpt_workspace_id = self.forced_chatgpt_workspace_id();
        let refresher = match self.inner.read() {
            Ok(guard) => guard.external_refresher.clone(),
            Err(_) => {
                return Err(RefreshTokenError::Transient(std::io::Error::other(
                    "failed to read external auth state",
                )));
            }
        };

        let Some(refresher) = refresher else {
            return Err(RefreshTokenError::Transient(std::io::Error::other(
                "external auth refresher is not configured",
            )));
        };

        let previous_account_id = self
            .auth_cached()
            .as_ref()
            .and_then(CodexAuth::get_account_id);
        let context = ExternalAuthRefreshContext {
            reason,
            previous_account_id,
        };

        let refreshed = refresher.refresh(context).await?;
        if let Some(expected_workspace_id) = forced_chatgpt_workspace_id.as_deref()
            && refreshed.chatgpt_account_id != expected_workspace_id
        {
            return Err(RefreshTokenError::Transient(std::io::Error::other(
                format!(
                    "external auth refresh returned workspace {:?}, expected {expected_workspace_id:?}",
                    refreshed.chatgpt_account_id,
                ),
            )));
        }
        let auth_dot_json =
            AuthDotJson::from_external_tokens(&refreshed).map_err(RefreshTokenError::Transient)?;
        save_auth(
            &self.codex_home,
            &auth_dot_json,
            AuthCredentialsStoreMode::Ephemeral,
        )
        .map_err(RefreshTokenError::Transient)?;
        self.reload();
        Ok(())
    }

    // Refreshes ChatGPT OAuth tokens, persists the updated auth state, and
    // reloads the in-memory cache so callers immediately observe new tokens.
    async fn refresh_and_persist_chatgpt_token(
        &self,
        auth: &ChatgptAuth,
        refresh_token: String,
    ) -> Result<(), RefreshTokenError> {
        let refresh_response = request_chatgpt_token_refresh(refresh_token, auth.client()).await?;

        persist_tokens(
            &self.codex_home,
            auth.storage(),
            auth.record_id(),
            refresh_response.id_token,
            refresh_response.access_token,
            refresh_response.refresh_token,
        )
        .map_err(RefreshTokenError::from)?;
        self.reload();

        Ok(())
    }
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
