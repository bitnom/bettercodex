use chrono::DateTime;
use chrono::Utc;
use serde::Deserialize;
use serde::Serialize;
use sha2::Digest;
use sha2::Sha256;
use std::collections::HashMap;
use std::fmt::Debug;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::Read;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use tracing::warn;
use uuid::Uuid;

use crate::token_data::TokenData;
use codex_app_server_protocol::AuthMode;
use codex_config::types::AuthCredentialsStoreMode;
use codex_keyring_store::DefaultKeyringStore;
use codex_keyring_store::KeyringStore;
use codex_protocol::account::PlanType as AccountPlanType;
use once_cell::sync::Lazy;

/// Expected structure for $CODEX_HOME/auth.json.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
pub struct AuthDotJson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_mode: Option<AuthMode>,

    #[serde(rename = "OPENAI_API_KEY")]
    pub openai_api_key: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenData>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_refresh: Option<DateTime<Utc>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_identity: Option<AgentIdentityAuthRecord>,
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
pub struct AgentIdentityAuthRecord {
    pub agent_runtime_id: String,
    pub agent_private_key: String,
    pub account_id: String,
    pub chatgpt_user_id: String,
    pub email: String,
    pub plan_type: AccountPlanType,
    pub chatgpt_account_is_fedramp: bool,
}

pub const AUTH_STORE_VERSION: u8 = 2;
pub const DEFAULT_OAUTH_PROVIDER_ID: &str = "openai";
pub const DEFAULT_OAUTH_NAMESPACE: &str = "default";

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
pub(crate) struct AuthStore {
    pub version: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_mode: Option<AuthMode>,
    #[serde(
        rename = "OPENAI_API_KEY",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub openai_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_identity: Option<AgentIdentityAuthRecord>,
    #[serde(default)]
    pub providers: HashMap<String, AuthProviderEntry>,
}

impl Default for AuthStore {
    fn default() -> Self {
        Self {
            version: AUTH_STORE_VERSION,
            auth_mode: None,
            openai_api_key: None,
            agent_identity: None,
            providers: HashMap::new(),
        }
    }
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum AuthProviderEntry {
    Oauth(OAuthProvider),
    Api { key: String },
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Default)]
pub(crate) struct OAuthProvider {
    #[serde(default)]
    pub active: HashMap<String, String>,
    #[serde(default)]
    pub order: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub records: Vec<OAuthRecord>,
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
pub(crate) struct OAuthRecord {
    pub id: String,
    #[serde(default = "default_oauth_namespace")]
    pub namespace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub tokens: TokenData,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_refresh: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub health: OAuthHealth,
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Default)]
pub(crate) struct OAuthHealth {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_until: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exhausted_until: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub requires_relogin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_status_code: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub success_count: u64,
    #[serde(default)]
    pub failure_count: u64,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(value: &bool) -> bool {
    !*value
}

fn default_oauth_namespace() -> String {
    DEFAULT_OAUTH_NAMESPACE.to_string()
}

pub(crate) fn normalize_oauth_namespace(namespace: &str) -> String {
    let trimmed = namespace.trim();
    if trimmed.is_empty() {
        DEFAULT_OAUTH_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

pub(crate) fn parse_auth_store(contents: &str) -> std::io::Result<AuthStore> {
    let value: serde_json::Value = serde_json::from_str(contents)?;
    let is_store = match value.get("version") {
        Some(version) => version.as_u64().is_some(),
        None => value.get("providers").is_some(),
    };

    if is_store {
        let store: AuthStore = serde_json::from_value(value)
            .map_err(|err| std::io::Error::other(format!("failed to parse auth store: {err}")))?;
        if store.version != AUTH_STORE_VERSION {
            return Err(std::io::Error::other(format!(
                "unsupported auth store version {}",
                store.version
            )));
        }
        return Ok(store);
    }

    let legacy: AuthDotJson = serde_json::from_value(value).map_err(std::io::Error::other)?;
    Ok(auth_store_from_legacy(legacy))
}

pub(crate) fn auth_store_from_legacy(auth: AuthDotJson) -> AuthStore {
    let mut store = AuthStore {
        auth_mode: auth.auth_mode,
        openai_api_key: auth.openai_api_key,
        agent_identity: auth.agent_identity,
        ..Default::default()
    };

    if let Some(tokens) = auth.tokens {
        let record_id = Uuid::new_v4().to_string();
        let now = auth.last_refresh.unwrap_or_else(Utc::now);
        let record = OAuthRecord {
            id: record_id.clone(),
            namespace: DEFAULT_OAUTH_NAMESPACE.to_string(),
            label: tokens.id_token.email.clone(),
            tokens,
            last_refresh: auth.last_refresh,
            created_at: now,
            updated_at: now,
            health: OAuthHealth::default(),
        };
        let mut provider = OAuthProvider {
            active: HashMap::new(),
            order: HashMap::new(),
            records: vec![record],
        };
        provider
            .active
            .insert(DEFAULT_OAUTH_NAMESPACE.to_string(), record_id.clone());
        provider
            .order
            .insert(DEFAULT_OAUTH_NAMESPACE.to_string(), vec![record_id]);
        store.providers.insert(
            DEFAULT_OAUTH_PROVIDER_ID.to_string(),
            AuthProviderEntry::Oauth(provider),
        );
    }

    store
}

pub(crate) fn auth_dot_json_from_store(
    store: &AuthStore,
    provider_id: &str,
    namespace: &str,
) -> Option<AuthDotJson> {
    let namespace = normalize_oauth_namespace(namespace);
    let provider = match store.providers.get(provider_id) {
        Some(AuthProviderEntry::Oauth(provider)) => Some(provider),
        _ => None,
    };
    let record = provider.and_then(|provider| {
        let record_id = provider.active.get(&namespace).cloned().or_else(|| {
            provider
                .order
                .get(&namespace)
                .and_then(|order| order.first().cloned())
        })?;
        provider
            .records
            .iter()
            .find(|record| record.id == record_id && record.namespace == namespace)
    });

    if store.openai_api_key.is_none()
        && record.is_none()
        && store.auth_mode.is_none()
        && store.agent_identity.is_none()
    {
        return None;
    }

    let auth_mode = store.auth_mode.or_else(|| {
        if store.openai_api_key.is_some() {
            Some(AuthMode::ApiKey)
        } else if store.agent_identity.is_some() {
            Some(AuthMode::AgentIdentity)
        } else if record.is_some() {
            Some(AuthMode::Chatgpt)
        } else {
            None
        }
    });

    Some(AuthDotJson {
        auth_mode,
        openai_api_key: store.openai_api_key.clone(),
        tokens: record.map(|record| record.tokens.clone()),
        last_refresh: record.and_then(|record| record.last_refresh),
        agent_identity: store.agent_identity.clone(),
    })
}

pub(super) fn get_auth_file(codex_home: &Path) -> PathBuf {
    codex_home.join("auth.json")
}

pub(super) fn delete_file_if_exists(codex_home: &Path) -> std::io::Result<bool> {
    let auth_file = get_auth_file(codex_home);
    match std::fs::remove_file(&auth_file) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

pub(super) trait AuthStorageBackend: Debug + Send + Sync {
    fn load(&self) -> std::io::Result<Option<AuthStore>>;
    fn save(&self, auth: &AuthStore) -> std::io::Result<()>;
    fn delete(&self) -> std::io::Result<bool>;
}

#[derive(Clone, Debug)]
pub(super) struct FileAuthStorage {
    codex_home: PathBuf,
}

impl FileAuthStorage {
    pub(super) fn new(codex_home: PathBuf) -> Self {
        Self { codex_home }
    }

    pub(super) fn try_read_auth_store(&self, auth_file: &Path) -> std::io::Result<AuthStore> {
        let mut file = File::open(auth_file)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        parse_auth_store(&contents)
    }
}

impl AuthStorageBackend for FileAuthStorage {
    fn load(&self) -> std::io::Result<Option<AuthStore>> {
        let auth_file = get_auth_file(&self.codex_home);
        let store = match self.try_read_auth_store(&auth_file) {
            Ok(store) => store,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        };
        Ok(Some(store))
    }

    fn save(&self, auth_store: &AuthStore) -> std::io::Result<()> {
        let auth_file = get_auth_file(&self.codex_home);

        if let Some(parent) = auth_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json_data = serde_json::to_string_pretty(auth_store)?;
        let mut options = OpenOptions::new();
        options.truncate(true).write(true).create(true);
        #[cfg(unix)]
        {
            options.mode(0o600);
        }
        let mut file = options.open(auth_file)?;
        file.write_all(json_data.as_bytes())?;
        file.flush()?;
        Ok(())
    }

    fn delete(&self) -> std::io::Result<bool> {
        delete_file_if_exists(&self.codex_home)
    }
}

const KEYRING_SERVICE: &str = "Codex Auth";

fn compute_store_key(codex_home: &Path) -> std::io::Result<String> {
    let canonical = codex_home
        .canonicalize()
        .unwrap_or_else(|_| codex_home.to_path_buf());
    let path_str = canonical.to_string_lossy();
    let mut hasher = Sha256::new();
    hasher.update(path_str.as_bytes());
    let digest = hasher.finalize();
    let hex = format!("{digest:x}");
    let truncated = hex.get(..16).unwrap_or(&hex);
    Ok(format!("cli|{truncated}"))
}

#[derive(Clone, Debug)]
struct KeyringAuthStorage {
    codex_home: PathBuf,
    keyring_store: Arc<dyn KeyringStore>,
}

impl KeyringAuthStorage {
    fn new(codex_home: PathBuf, keyring_store: Arc<dyn KeyringStore>) -> Self {
        Self {
            codex_home,
            keyring_store,
        }
    }

    fn load_from_keyring(&self, key: &str) -> std::io::Result<Option<AuthStore>> {
        match self.keyring_store.load(KEYRING_SERVICE, key) {
            Ok(Some(serialized)) => parse_auth_store(&serialized).map(Some),
            Ok(None) => Ok(None),
            Err(error) => Err(std::io::Error::other(format!(
                "failed to load CLI auth from keyring: {}",
                error.message()
            ))),
        }
    }

    fn save_to_keyring(&self, key: &str, value: &str) -> std::io::Result<()> {
        match self.keyring_store.save(KEYRING_SERVICE, key, value) {
            Ok(()) => Ok(()),
            Err(error) => {
                let message = format!(
                    "failed to write OAuth tokens to keyring: {}",
                    error.message()
                );
                warn!("{message}");
                Err(std::io::Error::other(message))
            }
        }
    }
}

impl AuthStorageBackend for KeyringAuthStorage {
    fn load(&self) -> std::io::Result<Option<AuthStore>> {
        let key = compute_store_key(&self.codex_home)?;
        self.load_from_keyring(&key)
    }

    fn save(&self, auth: &AuthStore) -> std::io::Result<()> {
        let key = compute_store_key(&self.codex_home)?;
        let serialized = serde_json::to_string(auth).map_err(std::io::Error::other)?;
        self.save_to_keyring(&key, &serialized)?;
        if let Err(err) = delete_file_if_exists(&self.codex_home) {
            warn!("failed to remove CLI auth fallback file: {err}");
        }
        Ok(())
    }

    fn delete(&self) -> std::io::Result<bool> {
        let key = compute_store_key(&self.codex_home)?;
        let keyring_removed = self
            .keyring_store
            .delete(KEYRING_SERVICE, &key)
            .map_err(|err| {
                std::io::Error::other(format!("failed to delete auth from keyring: {err}"))
            })?;
        let file_removed = delete_file_if_exists(&self.codex_home)?;
        Ok(keyring_removed || file_removed)
    }
}

#[derive(Clone, Debug)]
struct AutoAuthStorage {
    keyring_storage: Arc<KeyringAuthStorage>,
    file_storage: Arc<FileAuthStorage>,
}

impl AutoAuthStorage {
    fn new(codex_home: PathBuf, keyring_store: Arc<dyn KeyringStore>) -> Self {
        Self {
            keyring_storage: Arc::new(KeyringAuthStorage::new(codex_home.clone(), keyring_store)),
            file_storage: Arc::new(FileAuthStorage::new(codex_home)),
        }
    }
}

impl AuthStorageBackend for AutoAuthStorage {
    fn load(&self) -> std::io::Result<Option<AuthStore>> {
        match self.keyring_storage.load() {
            Ok(Some(auth)) => Ok(Some(auth)),
            Ok(None) => self.file_storage.load(),
            Err(err) => {
                warn!("failed to load CLI auth from keyring, falling back to file storage: {err}");
                self.file_storage.load()
            }
        }
    }

    fn save(&self, auth: &AuthStore) -> std::io::Result<()> {
        match self.keyring_storage.save(auth) {
            Ok(()) => Ok(()),
            Err(err) => {
                warn!("failed to save auth to keyring, falling back to file storage: {err}");
                self.file_storage.save(auth)
            }
        }
    }

    fn delete(&self) -> std::io::Result<bool> {
        self.keyring_storage.delete()
    }
}

static EPHEMERAL_AUTH_STORE: Lazy<Mutex<HashMap<String, AuthStore>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

#[derive(Clone, Debug)]
struct EphemeralAuthStorage {
    codex_home: PathBuf,
}

impl EphemeralAuthStorage {
    fn new(codex_home: PathBuf) -> Self {
        Self { codex_home }
    }

    fn with_store<F, T>(&self, action: F) -> std::io::Result<T>
    where
        F: FnOnce(&mut HashMap<String, AuthStore>, String) -> std::io::Result<T>,
    {
        let key = compute_store_key(&self.codex_home)?;
        let mut store = EPHEMERAL_AUTH_STORE
            .lock()
            .map_err(|_| std::io::Error::other("failed to lock ephemeral auth storage"))?;
        action(&mut store, key)
    }
}

impl AuthStorageBackend for EphemeralAuthStorage {
    fn load(&self) -> std::io::Result<Option<AuthStore>> {
        self.with_store(|store, key| Ok(store.get(&key).cloned()))
    }

    fn save(&self, auth: &AuthStore) -> std::io::Result<()> {
        self.with_store(|store, key| {
            store.insert(key, auth.clone());
            Ok(())
        })
    }

    fn delete(&self) -> std::io::Result<bool> {
        self.with_store(|store, key| Ok(store.remove(&key).is_some()))
    }
}

pub(super) fn create_auth_storage(
    codex_home: PathBuf,
    mode: AuthCredentialsStoreMode,
) -> Arc<dyn AuthStorageBackend> {
    let keyring_store: Arc<dyn KeyringStore> = Arc::new(DefaultKeyringStore);
    create_auth_storage_with_keyring_store(codex_home, mode, keyring_store)
}

fn create_auth_storage_with_keyring_store(
    codex_home: PathBuf,
    mode: AuthCredentialsStoreMode,
    keyring_store: Arc<dyn KeyringStore>,
) -> Arc<dyn AuthStorageBackend> {
    match mode {
        AuthCredentialsStoreMode::File => Arc::new(FileAuthStorage::new(codex_home)),
        AuthCredentialsStoreMode::Keyring => {
            Arc::new(KeyringAuthStorage::new(codex_home, keyring_store))
        }
        AuthCredentialsStoreMode::Auto => Arc::new(AutoAuthStorage::new(codex_home, keyring_store)),
        AuthCredentialsStoreMode::Ephemeral => Arc::new(EphemeralAuthStorage::new(codex_home)),
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
mod tests;
