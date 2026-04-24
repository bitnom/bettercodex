use crate::legacy_core::config::Config;
use codex_login::AuthManager;
use codex_login::DEFAULT_OAUTH_NAMESPACE;
use codex_login::auth::OAuthAccountSummary;
use codex_login::auth::list_oauth_accounts;

pub(crate) enum ManualRotateOutcome {
    Rotated {
        message: String,
    },
    Info {
        message: String,
        hint: Option<String>,
    },
    Error(String),
}

pub(crate) fn manual_rotate_oauth_account(config: &Config) -> ManualRotateOutcome {
    let auth_manager =
        AuthManager::shared_from_config(config, /*enable_codex_api_key_env*/ true);
    let _ = auth_manager.reload();

    let Some(auth) = auth_manager.auth_cached() else {
        return ManualRotateOutcome::Info {
            message: "No logged-in ChatGPT account to rotate.".to_string(),
            hint: Some("Log in with `codex login` first.".to_string()),
        };
    };

    if auth.is_api_key_auth() {
        return ManualRotateOutcome::Info {
            message: "`/rotate` is only available when using ChatGPT OAuth accounts.".to_string(),
            hint: None,
        };
    }

    if auth.is_external_chatgpt_tokens() {
        return ManualRotateOutcome::Info {
            message: "`/rotate` is unavailable for externally managed ChatGPT credentials."
                .to_string(),
            hint: Some("Use a Codex-managed ChatGPT login to rotate stored accounts.".to_string()),
        };
    }

    let Some(current_record_id) = auth.oauth_record_id().map(str::to_string) else {
        return ManualRotateOutcome::Error(
            "Failed to identify the current ChatGPT account.".to_string(),
        );
    };

    let accounts = match list_oauth_accounts(
        config.codex_home.as_path(),
        config.cli_auth_credentials_store_mode,
    ) {
        Ok(accounts) => accounts,
        Err(err) => {
            return ManualRotateOutcome::Error(format!("Failed to load ChatGPT accounts: {err}"));
        }
    };

    if accounts.len() < 2 {
        return ManualRotateOutcome::Info {
            message: "Add at least two stored ChatGPT accounts to use `/rotate`.".to_string(),
            hint: Some("Run `codex login` again with another ChatGPT account.".to_string()),
        };
    }

    let current_name = display_name(&accounts, &current_record_id);

    if let Err(err) = auth_manager.oauth_move_to_back(DEFAULT_OAUTH_NAMESPACE, &current_record_id) {
        return ManualRotateOutcome::Error(format!("Failed to rotate ChatGPT accounts: {err}"));
    }

    let _ = auth_manager.reload();
    let Some(next_record_id) = auth_manager
        .auth_cached()
        .and_then(|auth| auth.oauth_record_id().map(str::to_string))
    else {
        return ManualRotateOutcome::Error(
            "Rotated the account order, but failed to reload the next ChatGPT account.".to_string(),
        );
    };

    if next_record_id == current_record_id {
        return ManualRotateOutcome::Info {
            message: "No other stored ChatGPT account was available to rotate to.".to_string(),
            hint: Some(
                "Check `codex login accounts` for account health and cooldowns.".to_string(),
            ),
        };
    }

    let next_name = display_name(&accounts, &next_record_id);
    ManualRotateOutcome::Rotated {
        message: format!("Rotated ChatGPT account from {current_name} to {next_name}."),
    }
}

fn display_name(accounts: &[OAuthAccountSummary], record_id: &str) -> String {
    accounts
        .iter()
        .find(|account| account.record_id == record_id)
        .map(account_display_name)
        .unwrap_or_else(|| format!("id={record_id}"))
}

fn account_display_name(account: &OAuthAccountSummary) -> String {
    let candidates: [Option<&str>; 3] = [
        account.label.as_deref(),
        account.email.as_deref(),
        account.account_id.as_deref(),
    ];

    candidates
        .into_iter()
        .flatten()
        .find(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("id={}", account.record_id))
}
