# Changelog

All notable changes to `gpubindr` (formerly `gpu-router`) are documented in this file.

## [0.1.4] - 2026-12-26

### Changed
- Renamed package, CLI, and repository from `gpu-router` to `gpubindr`. Backwards compatibility is preserved for the `gpu-router` CLI alias, existing `gpu-router` config directories, `GPU_ROUTER_HOME`, OS keyring service (`gpu-router-colab`), and OpenCode provider ID (`gpu-router`).
- Modularized internals (`logging_utils.py`, `proxy_client.py`, `tui_screens.py`, `kaggle_cache.py`, `cli_admin.py`), added dead Colab session detection, `gpubindr setup` wizard, animated TUI demo (`assets/demo.gif`), and split pytest suite (29 tests).

### Fixed
- Prevented Colab tunnel health watcher from respawning `colab ssh --proxy-mode` (which auto-creates a stray CPU runtime) during `gpubindr down` by clearing matching `state.active` before stopping the tunnel and guarding `ensure_colab_tunnel_running()`.
- Verified live `deepseek-9b` (`deepseek-v4-pro-qwen3.5-9b-heretic`, `ctx=32768`) on Colab Free T4 via the local `gpubindr` proxy (`0.67s` TTFT, `29.42 tok/s` SSE decode, `3.56s` tool call) and clean teardown.

## [0.1.3] - 2026-12-26

### Added
- Persistent background startup in the local proxy (`POST /__router/start`, `POST /__router/cancel-start`, `PendingStart` in `state.json`) with automatic resume on proxy boot so closing the TUI never loses `QUEUED`/`RUNNING` state.
- One-click `InstallScreen` in TUI (home menu and `AccountsScreen`) plus interactive install prompt in `gpu-router account add` when `kaggle` or `google-colab-cli` is missing.
- `cancel_kaggle_pending_kernel()` (`kaggle kernels delete -y`, guarded by `managed_slug`) to abort `QUEUED` or pre-ready Kaggle runs without opening a browser.
- Live streaming SSH provisioning progress, `cancel_event`, 1-token CUDA warmup, `ensure_colab_tunnel_running()` auto-reconnect, and `Remote:` status telemetry for Colab.
- `.gitattributes` enforcing LF line endings for `*.sh` and `src/gpu_router/remote/*.py`, plus runtime CRLF→LF normalization in `colab_backend.py`.
- Fast Win32 `OpenProcess`/`GetExitCodeProcess` implementation for `is_pid_alive()` on Windows.
- `CHANGELOG.md`, `SECURITY.md`, GitHub Actions CI (`ubuntu`/`macos`/`windows` × Python `3.11–3.13`), release build workflow, and issue/PR templates.

### Fixed
- Windows `UnicodeEncodeError` on default non-UTF-8 consoles (`cp1251`/`cp866`) via `configure_stdio_utf8()`.
- Flashing console windows on Windows by switching detached daemons from `DETACHED_PROCESS` to `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` and passing `no_window_kwargs()` to background subprocess calls.
- `_kaggle_python()` locating isolated `uv tool` / `pipx` venv interpreters on Windows.
- `stop_proxy()` clearing stale `proxy_pid` in `state.json` after `taskkill /F`.
- `--cache-auto` event key mismatch for subdirectory GGUF paths (e.g. `swift-qwen4-35b-iq3`).
- Proxy query-string routing (`/health?...`, `/v1/models?...`), CORS preflight headers on `OPTIONS`, `400 JSON` on malformed `Content-Length`/chunked bodies, and forwarding extra headers (`Accept`, `Anthropic-Version`, `Anthropic-Beta`, `X-Request-Id`).
- `strip_jsonc()` corrupting `, ]` / `, }` inside string literals; added `file_lock` + PID-scoped temp files in `opencode.py`.
- `idle_remaining_s` reporting `0m 00s` when `idle_minutes=0` (now `disabled (manual)`).
- TUI config races (switched to atomic `update_config()`), pruning scoped dataset cache entries on account delete, and `cli.py` validation (`config set` strict bools, `cache link/prepare` error handling, `doctor` OAuth/keyring/uv/stale PID checks).
- Rich markup escaping (`[colab]` tags) in CLI provisioning output.

### Security
- Protected mutating `/__router/*` control routes with Bearer auth (when `require_proxy_auth=true`) and non-loopback `Origin` rejection.
- Matched `cancel_proxy_start_with_message()` timeout (`35s`) to `cancel_kaggle_pending_kernel()` (`30s`) to prevent duplicate teardown calls.

## [0.1.2] - 2026-12-26
- Added `trycloudflare.com` DNS-over-HTTPS fallback, `--api-key` log redaction, `smoke_tps` fixes, and 80-column quota table formatting.
- Separated `QUEUED`/`RUNNING` timers, added `verifying` cache linking state, `doctor`/`env` commands, and expanded Kaggle context limits (`64k–96k`).

## [0.1.1] - 2026-12-26
- Fixed OpenRouter `/api/v1` URL resolution, hardened Colab keyring slot isolation and JSONC parsing, added `config.lock`, and initial Windows UTF-8 fixes.

## [0.1.0] - 2026-12-25
- Initial public release of cross-platform `gpu-router`.
