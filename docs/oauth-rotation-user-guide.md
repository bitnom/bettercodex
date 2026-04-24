# OAuth Account Rotation Guide

This guide explains how to use Codex's new ChatGPT OAuth multi-account rotation support.

It is for day-to-day usage, not implementation details. For the design background, see `docs/oauth-rotation.md`.

## What This Feature Does

Codex can now store multiple ChatGPT OAuth accounts and automatically rotate between them for OpenAI requests.

Rotation is useful when:

- one account hits a rate limit
- one account needs to be refreshed
- one account temporarily fails and another can continue

This only applies to ChatGPT OAuth accounts. API key auth is still separate.

## What Rotation Does Not Do

- It does not rotate API keys.
- It does not rotate between different providers.
- It does not remove accounts automatically.
- It does not give you a manual "pick this account for the next request" CLI yet.

In the TUI, you can still force a manual advance to the next stored account with `/rotate`.

## How To Add Multiple Accounts

Log in more than once with different ChatGPT accounts.

Examples:

```bash
codex login
```

or, on a headless/remote machine:

```bash
codex login --device-auth
```

Repeat the login flow for each ChatGPT account you want available for rotation.

If you log in again with the same underlying ChatGPT account, Codex updates that stored account instead of creating a duplicate.

## How To See Stored Accounts

List stored ChatGPT OAuth accounts with:

```bash
codex login accounts
```

You can also use:

```bash
codex login list
```

The output includes:

- `*` for the active account
- the account label
- the internal record id
- email, if available
- ChatGPT account/workspace id, if available
- `last_refresh`
- `cooldown`

Example shape:

```text
ChatGPT accounts:
* alice@example.com  id=abc123  email=alice@example.com  account=acct_1  last_refresh=...  cooldown=none
  bob@example.com    id=def456  email=bob@example.com    account=acct_2  last_refresh=...  cooldown=2026-03-21T...
```

## How Automatic Rotation Works

When more than one OAuth account is stored, Codex keeps an ordered pool and uses the next healthy account when needed.

In practice:

- `429 Too Many Requests`: Codex cools that account down and tries another one.
- `401` or `403`: Codex tries one refresh for that account first. If refresh fails, it marks that account as needing re-login and rotates away.
- network-style failures: Codex retries the same account a limited number of times before moving on.
- successful requests clear cooldown state for that account.

Codex also tracks whether an account is:

- ready
- cooling down
- exhausted
- requiring re-login

## How To Rotate Manually In The TUI

When you are using the TUI and have at least two stored ChatGPT OAuth accounts, run:

```text
/rotate
```

This moves the current account to the back of the stored order and reloads the next available account.

Use this when you want to switch accounts immediately instead of waiting for an automatic rotation trigger.

## Rotation Configuration

You can tune rotation behavior in `config.toml` with the `oauth_rotation` section:

```toml
[oauth_rotation]
rate_limit_cooldown_ms = 30000
auth_failure_cooldown_ms = 300000
payment_required_cooldown_ms = 3600000
network_retry_attempts = 1
max_attempts = 3
```

Meaning:

- `rate_limit_cooldown_ms`: fallback cooldown after `429`
- `auth_failure_cooldown_ms`: cooldown after refresh/auth failure
- `payment_required_cooldown_ms`: cooldown when an account is effectively exhausted
- `network_retry_attempts`: retries on the same account before rotation
- `max_attempts`: max account attempts for a request before giving up

If you omit this section, Codex uses built-in defaults.

## How To Remove One Account

Remove a single ChatGPT account with:

```bash
codex logout --account <selector>
```

The selector can be:

- the record id
- the exact email
- the exact label

Examples:

```bash
codex logout --account abc123
codex logout --account alice@example.com
```

If more than one account matches the selector, Codex asks you to use the record id instead.

## How To Remove All OAuth Accounts

Remove all stored ChatGPT OAuth accounts with:

```bash
codex logout --all-accounts
```

This keeps your API key, if you have one configured.

This command asks for confirmation when run interactively.

## How Full Logout Differs

```bash
codex logout
```

without flags keeps the old full-logout behavior and removes all credentials, not just ChatGPT OAuth accounts.

Use:

- `codex logout --account ...` to remove one OAuth account
- `codex logout --all-accounts` to remove all OAuth accounts but keep the API key
- `codex logout` to wipe everything

## API Key Interaction

API key login remains independent from OAuth account storage.

That means:

- removing OAuth accounts does not remove your API key when you use `--all-accounts`
- OAuth rotation does not apply to API key auth

## Recommended Workflow

1. Log in with each ChatGPT account you want to rotate across.
2. Run `codex login accounts` and note the record ids.
3. Use Codex normally.
4. If you want to switch accounts immediately in the TUI, run `/rotate`.
5. If one account starts failing repeatedly, inspect the `cooldown` field with `codex login accounts`.
6. If an account is clearly bad or stale, remove it with `codex logout --account <id>`.

## Troubleshooting

### `No ChatGPT accounts stored.`

You have not logged in with ChatGPT OAuth yet, or all OAuth accounts were removed.

Run:

```bash
codex login
```

### `Multiple ChatGPT accounts match ...`

Your selector matched more than one account label/email.

Run:

```bash
codex login accounts
```

and use the exact `id=...` value with `codex logout --account <id>`.

### Rotation does not seem to happen

Possible reasons:

- you only have one stored OAuth account
- you are using API key auth instead of ChatGPT OAuth
- all accounts are in cooldown/exhausted state

### An account keeps failing

List accounts and inspect the cooldown field:

```bash
codex login accounts
```

If needed, remove the broken account and log in again.
