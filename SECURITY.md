# Security Policy

## Security Model

- **Private remote kernels:** Kaggle kernels are always pushed with `is_private: true`.
- **Per-session random Bearer tokens:** Remote Kaggle and Colab control proxies generate a fresh random API key on every launch (`sk-kr-...` / `sk-clb-...`) protecting both inference routes and `/__control/shutdown`.
- **No plaintext Colab OAuth files:** Multi-account Colab OAuth tokens are stored exclusively in the OS keyring (SecretService/KWallet on Linux, Keychain on macOS, Credential Locker on Windows).
- **Scoped dataset caches:** Private Kaggle Dataset cache entries are scoped per account (`<account>:<model_key>`) so private datasets are never attached across accounts.
- **Local proxy hardening:** Set `gpu-router config set require_proxy_auth true` to require Bearer auth (`proxy_api_key`) on both `/v1/*` and mutating `/__router/*` routes. Cross-origin browser requests to mutating `/__router/*` endpoints are rejected with `403`.
- **Log hygiene:** `--api-key` values and pre-signed GCS upload URLs are redacted from logs; pre-signed upload URLs are passed to `curl` via stdin (`-K -`) instead of argv.

## Reporting a Vulnerability

Please do **not** open a public issue with credentials, tokens, or exploit details. Open a private security advisory via GitHub's **Security → Report a vulnerability** tab on `roman10899/gpu-router`.
