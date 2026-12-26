"""Rich/Typer CLI for gpu-router: multi-account Kaggle 2xT4 + Colab Free + OpenRouter."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from gpu_router import __version__
from gpu_router.backends.colab_backend import (
    fetch_all_colab_quotas,
    get_colab_remote_status,
    login_colab_account,
    run_colab_tunnel_loop,
    select_best_colab_account,
    start_colab,
    stop_colab,
)
from gpu_router.backends.kaggle_backend import (
    fetch_account_quota,
    fetch_all_quotas,
    get_account_username,
    get_kaggle_remote_status,
    process_pending_cache_jobs,
    select_best_account,
    start_kaggle,
    stop_kaggle_remote,
)
from gpu_router.backends.openrouter_backend import build_openrouter_upstream
from gpu_router.catalog import MODELS, get_model
from gpu_router.config import (
    CONFIG_PATH,
    KAGGLE_ACCOUNTS_DIR,
    LOGS_DIR,
    KaggleAccount,
    RouterConfig,
    cache_key_for,
    find_colab_account,
    find_kaggle_account,
    load_config,
    load_state,
    parse_cache_key,
    resolve_openrouter_api_key,
    save_config,
    update_config,
    update_state,
    validate_account_name,
)
from gpu_router.opencode import register_opencode_provider, sync_opencode_context_if_registered
from gpu_router.platform_utils import (
    cli_available,
    configure_stdio_utf8,
    find_cli,
    install_provider_cli,
    provider_install_command,
    provider_install_hint,
    safe_chmod,
)
from gpu_router.proxy import (
    PROXY_LOG,
    cancel_proxy_start_with_message,
    cancel_rotation,
    ensure_proxy_running,
    is_proxy_running,
    reload_proxy_config,
    reset_rotation_cancel,
    run_proxy_forever,
    stop_proxy,
)

configure_stdio_utf8()

app = typer.Typer(
    name="gpu-router",
    help="Multi-account Kaggle 2xT4 + Colab Free T4 + OpenRouter router for OpenCode.",
    invoke_without_command=True,
)
account_app = typer.Typer(help="Manage pooled Kaggle and Colab accounts.")
opencode_app = typer.Typer(help="Configure and launch OpenCode with gpu-router.")
config_app = typer.Typer(help="Inspect and edit router configuration.")
cache_app = typer.Typer(help="Manage private Kaggle Dataset caches for instant cold starts.")
app.add_typer(account_app, name="account")
app.add_typer(opencode_app, name="opencode")
app.add_typer(config_app, name="config")
app.add_typer(cache_app, name="cache")

console = Console()


@app.callback()
def _default_entry(ctx: typer.Context) -> None:
    """Launch the interactive TUI dashboard when called without a subcommand."""
    if ctx.invoked_subcommand is None:
        from gpu_router.tui import run_tui
        run_tui()


@app.command("ui")
def ui_cmd() -> None:
    """Open the full-screen interactive TUI dashboard."""
    from gpu_router.tui import run_tui
    run_tui()


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {sec:02d}s"


def _stop_active_backend(cfg: RouterConfig, quiet: bool = False) -> None:
    was_rotating = cancel_rotation(cfg)
    was_starting, cancel_msg = cancel_proxy_start_with_message(cfg)
    if was_rotating and not quiet:
        console.print("[yellow]Cancelled in-progress quota auto-rotation.[/yellow]")
    if (was_starting or cancel_msg) and not quiet:
        console.print(f"[yellow]{cancel_msg or 'Cancelled in-progress background startup (waiting for Kaggle kernel cleanup)...'}[/yellow]")
    st = load_state()
    active = st.active
    if active is None:
        if not quiet and not was_rotating and not was_starting and not cancel_msg:
            console.print("[dim]No active remote GPU session.[/dim]")
        return
    if active.provider == "kaggle":
        if not quiet:
            console.print(f"[yellow]Sending remote shutdown to Kaggle ({active.account_name} / {active.kernel_id})...[/yellow]")
        ok = stop_kaggle_remote(active)
        if not quiet:
            if ok:
                console.print("[green]✓ Kaggle kernel acknowledged shutdown.[/green]")
            else:
                console.print(
                    f"[yellow]! Remote shutdown endpoint unreachable. If still running, stop at: "
                    f"https://www.kaggle.com/code/{active.kernel_id} → View versions → Cancel run[/yellow]"
                )
    elif active.provider == "colab":
        if not quiet:
            console.print(f"[yellow]Stopping Colab session '{cfg.colab_session_name}-{active.account_name}'...[/yellow]")
        stop_colab(cfg, active=active)
    update_state(lambda s: setattr(s, "active", None))


def _activate_upstream(upstream) -> None:
    def _apply(st):
        st.active = upstream
        st.pending = None
        st.history.append(
            {
                "ts": time.time(),
                "provider": upstream.provider,
                "account": upstream.account_name,
                "model": upstream.model_alias,
            }
        )
        st.history = st.history[-50:]

    update_state(_apply)
    cfg = load_config()
    reset_rotation_cancel(cfg)
    sync_opencode_context_if_registered(cfg, upstream.ctx)


def _print_ready(cfg: RouterConfig, upstream) -> None:
    base = f"http://{cfg.proxy_host}:{cfg.proxy_port}/v1"
    body = Text()
    body.append("Provider   : ", style="dim")
    body.append(f"{upstream.provider}", style="bold cyan")
    if upstream.account_name:
        body.append(f" (account: {upstream.account_name}")
        if upstream.username:
            body.append(f" / {upstream.username}")
        body.append(")")
    body.append("\nModel      : ", style="dim")
    body.append(f"{upstream.model_alias}", style="bold green")
    body.append(f"  [ctx={upstream.ctx}]\n", style="dim")
    body.append("Proxy URL  : ", style="dim")
    body.append(f"{base}\n", style="bold cyan")
    body.append("OpenCode   : ", style="dim")
    body.append(f"gpu-router/{cfg.virtual_model_name}\n", style="bold white")
    body.append("API Key    : ", style="dim")
    body.append(f"{cfg.proxy_api_key}\n", style="white")
    body.append("Idle Stop  : ", style="dim")
    idle_lbl = f"{cfg.idle_minutes} min auto-shutdown" if cfg.idle_minutes > 0 else "disabled (manual stop only)"
    body.append(idle_lbl, style="yellow")
    if upstream.kernel_id:
        body.append("\nKernel     : ", style="dim")
        body.append(f"https://www.kaggle.com/code/{upstream.kernel_id}")
    console.print(Panel(body, title="[bold green]● gpu-router READY[/bold green]", border_style="green"))


@app.command()
def version() -> None:
    """Show gpu-router version."""
    console.print(f"gpu-router {__version__}")


@app.command("help")
def help_cmd() -> None:
    """Show a quick command reference for gpu-router."""
    body = Text()
    body.append("Interface\n", style="bold #fab283")
    body.append("  gpu-router                              open TUI menu\n")
    body.append("  gpu-router ui                           same as above\n")
    body.append("  gpu-router setup                        guided first-run wizard\n")
    body.append("  gpu-router help                         this reference\n\n")

    body.append("GPU Control\n", style="bold #fab283")
    body.append("  gpu-router up [model] [--provider ...]  launch best available backend\n")
    body.append("  gpu-router down [--stop-proxy]          stop remote GPU immediately\n")
    body.append("  gpu-router switch <kaggle|colab|openrouter>\n")
    body.append("  gpu-router status                       live status, tok/s, idle timer\n")
    body.append("  gpu-router quota                        quotas across all accounts\n")
    body.append("  gpu-router doctor                       check CLIs, auth, DNS, OpenCode\n")
    body.append("  gpu-router env                          print OpenAI URL/key exports\n")
    body.append("  gpu-router models                       uncensored models catalog\n")
    body.append("  gpu-router logs [--proxy] [-n 80]       tail logs\n\n")

    body.append("Account Pools (Kaggle + Colab)\n", style="bold #fab283")
    body.append("  gpu-router account list\n")
    body.append("  gpu-router account add kaggle <name>    add Kaggle (isolated dir)\n")
    body.append("  gpu-router account add colab  <name>    add Colab (OS keyring slot)\n")
    body.append("  gpu-router account toggle <name> --on|--off\n")
    body.append("  gpu-router account remove <name> [-p kaggle|colab]\n")
    body.append("  gpu-router account strategy <most_remaining|soonest_refresh|priority>\n\n")

    body.append("Private Kaggle Dataset Cache (0s download)\n", style="bold #fab283")
    body.append("  gpu-router cache prepare <model> -o ./dir [--account <name>]\n")
    body.append("  gpu-router cache link <model> <owner/slug> [--account <name>]\n")
    body.append("  gpu-router cache list / remove <model> [--account <name>]\n\n")

    body.append("OpenCode & Config\n", style="bold #fab283")
    body.append("  gpu-router opencode init [--set-default]\n")
    body.append("  gpu-router config show\n")
    body.append("  gpu-router config set <key> <value>\n")
    body.append("    (idle_minutes, auto_rotate_quota, require_proxy_auth, default_*_model)\n")
    console.print(Panel(body, title=f"[bold #fab283]gpu-router v{__version__} — help[/bold #fab283]", border_style="#fab283"))


@app.command()
def setup() -> None:
    """Guided first-run wizard: install CLIs, connect an account, link OpenCode."""
    import sys

    console.print(Panel(
        "[bold #fab283]gpu-router setup[/bold #fab283]\n"
        "[dim]Checks CLIs, installs missing providers, links your first account & OpenCode.[/dim]",
        border_style="#fab283",
    ))

    k_ok, _ = cli_available("kaggle")
    c_ok, _ = cli_available("colab")
    if not k_ok:
        hint = provider_install_hint("kaggle")
        console.print(f"[yellow]• Kaggle CLI is missing[/yellow] ({hint})")
        if sys.stdin.isatty() and provider_install_command("kaggle") and typer.confirm("  Install Kaggle CLI now?", default=True):
            with console.status(f"[cyan]Running {hint}...[/cyan]"):
                ok, msg = install_provider_cli("kaggle")
            console.print(f"  {'[green]✓[/green]' if ok else '[red]✗[/red]'} {msg}")
            k_ok = ok
    else:
        console.print("[green]✓ Kaggle CLI installed[/green]")

    if not c_ok:
        hint = provider_install_hint("colab")
        console.print(f"[dim]• Google Colab CLI (optional) is not installed ({hint})[/dim]")
        if sys.stdin.isatty() and provider_install_command("colab") and typer.confirm("  Install Google Colab CLI now?", default=False):
            with console.status(f"[cyan]Running {hint}...[/cyan]"):
                ok, msg = install_provider_cli("colab")
            console.print(f"  {'[green]✓[/green]' if ok else '[red]✗[/red]'} {msg}")
            c_ok = ok
    else:
        console.print("[green]✓ Google Colab CLI installed[/green]")

    cfg = load_config()
    if k_ok and not cfg.kaggle_accounts and sys.stdin.isatty():
        if typer.confirm("• Add your first Kaggle account ('default') now?", default=True):
            try:
                account_add(provider="kaggle", name="default", priority=10)
            except typer.Exit:
                pass
    elif c_ok and not cfg.colab_accounts and sys.stdin.isatty():
        if typer.confirm("• Add your first Colab account ('default') now?", default=True):
            try:
                account_add(provider="colab", name="default", priority=10)
            except typer.Exit:
                pass

    cfg = load_config()
    if sys.stdin.isatty() and typer.confirm("• Register gpu-router in OpenCode and set as default?", default=True):
        ensure_proxy_running(cfg)
        p = register_opencode_provider(cfg, set_default=True)
        console.print(f"[green]✓ OpenCode updated:[/green] {p}")

    console.print("")
    doctor()
    console.print("\n[bold green]Next:[/bold green] run [cyan]gpu-router[/cyan] (TUI) or [cyan]gpu-router up[/cyan].")


@app.command()
def env() -> None:
    """Print OpenAI-compatible base URL, model, and API key exports for any client."""
    cfg = load_config()
    base = f"http://{cfg.proxy_host}:{cfg.proxy_port}/v1"
    key = cfg.proxy_api_key if cfg.require_proxy_auth else "sk-local"
    from gpu_router.platform_utils import IS_WINDOWS

    if IS_WINDOWS:
        console.print(f"$env:OPENAI_BASE_URL = \"{base}\"")
        console.print(f"$env:OPENAI_API_KEY = \"{key}\"")
        console.print(f"$env:OPENAI_MODEL = \"{cfg.virtual_model_name}\"")
    else:
        console.print(f"export OPENAI_BASE_URL={base}")
        console.print(f"export OPENAI_API_KEY={key}")
        console.print(f"export OPENAI_MODEL={cfg.virtual_model_name}")
    console.print(f"[dim]# OpenAI client base_url={base} model={cfg.virtual_model_name}[/dim]")


@app.command()
def doctor() -> None:
    """Diagnose local CLIs, auth tokens, DNS/DoH, proxy health, and OpenCode config."""
    import shutil
    from datetime import datetime, timezone

    import httpx

    from gpu_router.backends.kaggle_backend import ensure_fresh_kaggle_token
    from gpu_router.opencode import get_opencode_status
    from gpu_router.platform_utils import keyring_get

    cfg = load_config()
    rows: list[tuple[str, str, str]] = []

    # 1. Proxy + stale PID / pending kernel
    p_ok = is_proxy_running(cfg)
    st_cur = load_state()
    if p_ok:
        rows.append(("Local proxy", "[green]OK[/green]", f"http://{cfg.proxy_host}:{cfg.proxy_port}/v1"))
    elif st_cur.proxy_pid:
        rows.append(("Local proxy", "[yellow]OFFLINE[/yellow]", f"stale proxy_pid={st_cur.proxy_pid} in state.json"))
    else:
        rows.append(("Local proxy", "[yellow]OFFLINE[/yellow]", f"http://{cfg.proxy_host}:{cfg.proxy_port}/v1"))
    if st_cur.pending is not None:
        p = st_cur.pending
        rows.append(("Pending start", "[yellow]ACTIVE[/yellow]", f"{p.provider}/{p.account_name} [{p.phase}] {p.kernel_id}"))

    # 1b. Installer tools (uv / pipx)
    uv_ok, uv_bin = cli_available("uv")
    pipx_ok, pipx_bin = cli_available("pipx")
    if uv_ok:
        rows.append(("Package mgr", "[green]OK[/green]", f"uv ({uv_bin})"))
    elif pipx_ok:
        rows.append(("Package mgr", "[green]OK[/green]", f"pipx ({pipx_bin})"))
    else:
        rows.append(("Package mgr", "[yellow]MISSING[/yellow]", "install uv or pipx for 1-click CLI setup"))

    # 2. Kaggle CLI + accounts
    kbin = find_cli("kaggle")
    k_exists = shutil.which(kbin) is not None or Path(kbin).exists()
    rows.append(("Kaggle CLI", "[green]OK[/green]" if k_exists else "[red]MISSING[/red]", kbin if k_exists else "uv tool install kaggle"))
    for acc in cfg.kaggle_accounts:
        if k_exists:
            ensure_fresh_kaggle_token(acc)
        creds = Path(acc.config_dir).expanduser() / "credentials.json"
        if creds.exists():
            import json as _json
            try:
                exp_s = _json.loads(creds.read_text(encoding="utf-8")).get("access_token_expiration", "")
                exp = datetime.fromisoformat(exp_s.replace("Z", "+00:00"))
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                mins = int((exp - datetime.now(timezone.utc)).total_seconds() // 60)
                st = "[green]OK[/green]" if mins > 0 else "[red]EXPIRED[/red]"
                rows.append((f"  kaggle/{acc.name}", st, f"{acc.username or '?'} · token {mins}m left"))
            except Exception as exc:
                rows.append((f"  kaggle/{acc.name}", "[red]ERR[/red]", str(exc)[:45]))
        elif (Path(acc.config_dir).expanduser() / "kaggle.json").exists():
            rows.append((f"  kaggle/{acc.name}", "[green]OK[/green]", f"{acc.username or '?'} · kaggle.json"))
        elif k_exists and acc.username:
            q_chk = fetch_account_quota(acc)
            if q_chk.ok:
                rows.append((f"  kaggle/{acc.name}", "[green]OK[/green]", f"{q_chk.username or acc.username} · OAuth (keyring/CLI)"))
            else:
                rows.append((f"  kaggle/{acc.name}", "[yellow]AUTH[/yellow]", (q_chk.error or "run: kaggle auth login")[:45]))
        else:
            rows.append((f"  kaggle/{acc.name}", "[yellow]AUTH[/yellow]", "run: kaggle auth login"))

    # 3. Colab CLI + ssh + keyring
    cbin = find_cli("colab")
    c_exists = shutil.which(cbin) is not None or Path(cbin).exists()
    rows.append(("Colab CLI", "[green]OK[/green]" if c_exists else "[dim]not installed[/dim]", cbin if c_exists else "optional: uv tool install google-colab-cli"))
    ssh_bin = find_cli("ssh")
    ssh_exists = shutil.which(ssh_bin) is not None or Path(ssh_bin).exists()
    rows.append(("OpenSSH", "[green]OK[/green]" if ssh_exists else "[yellow]MISSING[/yellow]", ssh_bin if ssh_exists else "needed only for Colab"))
    has_kr = bool(keyring_get("google-colab-cli", "oauth_token") or keyring_get("gpu-router-colab", "__active_account__"))
    rows.append((
        "Colab keyring",
        "[green]OK[/green]" if has_kr else "[dim]no token[/dim]",
        "stored in OS keyring" if has_kr else "run: gpu-router account add colab default",
    ))

    # 4. Cloudflare DoH fallback reachability
    try:
        r = httpx.get(
            "https://cloudflare-dns.com/dns-query",
            params={"name": "cloudflare.com", "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=4.0,
        )
        doh_ok = r.status_code == 200
    except Exception:
        doh_ok = False
    rows.append(("Cloudflare DoH", "[green]OK[/green]" if doh_ok else "[yellow]FAIL[/yellow]", "trycloudflare.com DNS bypass"))

    # 5. OpenRouter fallback key (live 401 check via /models or /auth/key)
    or_key = resolve_openrouter_api_key(cfg)
    if not or_key:
        rows.append(("OpenRouter key", "[dim]unset[/dim]", "optional :free fallback"))
    else:
        try:
            or_base = cfg.openrouter_base_url.rstrip("/")
            if not or_base.endswith("/v1"):
                or_base = f"{or_base}/v1"
            kr = httpx.get(
                f"{or_base}/auth/key",
                headers={"Authorization": f"Bearer {or_key}"},
                timeout=5.0,
            )
            if kr.status_code == 200:
                rows.append(("OpenRouter key", "[green]OK[/green]", cfg.openrouter_model))
            else:
                rows.append(("OpenRouter key", f"[red]HTTP {kr.status_code}[/red]", "expired/invalid key in OpenCode config"))
        except Exception as exc:
            rows.append(("OpenRouter key", "[yellow]ERR[/yellow]", str(exc)[:45]))

    # 6. OpenCode integration
    oc = get_opencode_status(cfg)
    oc_lbl = "[green]DEFAULT[/green]" if oc["is_default"] else ("[cyan]REGISTERED[/cyan]" if oc["registered"] else "[dim]not linked[/dim]")
    rows.append(("OpenCode", oc_lbl, str(oc["path"])))

    # 7. Dataset caches
    cache_cnt = len(cfg.kaggle_dataset_cache)
    rows.append(("Dataset cache", "[green]OK[/green]" if cache_cnt else "[dim]none[/dim]", f"{cache_cnt} linked"))

    tbl = Table(title=f"gpu-router v{__version__} doctor")
    tbl.add_column("Check", style="bold", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Details", overflow="fold")
    for name, status, detail in rows:
        tbl.add_row(name, status, detail)
    console.print(tbl)


@app.command()
def models() -> None:
    """List verified uncensored GGUF models for Kaggle 2xT4 and Colab Free 1xT4."""
    tbl = Table(title="Verified Uncensored Models", show_lines=False)
    tbl.add_column("Key", style="bold cyan", overflow="fold")
    tbl.add_column("Tier", style="magenta", no_wrap=True)
    tbl.add_column("Arch", overflow="fold")
    tbl.add_column("VRAM", justify="right", no_wrap=True)
    tbl.add_column("RAM", justify="right", no_wrap=True)
    tbl.add_column("Ctx", justify="right", no_wrap=True)
    tbl.add_column("tok/s", justify="right", no_wrap=True)
    for m in MODELS.values():
        key = f"{m.key} ★" if m.recommended else m.key
        ctx_lbl = f"{m.default_ctx // 1024}k" if m.default_ctx % 1024 == 0 else str(m.default_ctx)
        tbl.add_row(
            key,
            m.tier,
            m.arch,
            f"{m.vram_gb:.1f}G",
            f"{m.ram_table_gb:.1f}G" if m.ram_table_gb else "—",
            ctx_lbl,
            m.est_tps or "—",
        )
    console.print(tbl)


@app.command()
def quota() -> None:
    """Query weekly GPU quota across ALL connected Kaggle accounts + Colab + OpenRouter."""
    cfg = load_config()
    tbl = Table(title="Quota Pool & Backends", expand=False)
    tbl.add_column("Provider", style="cyan", no_wrap=True)
    tbl.add_column("Account", style="bold", no_wrap=True)
    tbl.add_column("User", overflow="fold")
    tbl.add_column("Used", justify="right", no_wrap=True)
    tbl.add_column("Rem.", justify="right", style="green", no_wrap=True)
    tbl.add_column("Total", justify="right", no_wrap=True)
    tbl.add_column("Info", overflow="fold")
    tbl.add_column("Status", no_wrap=True)

    total_rem = 0.0
    total_cap = 0.0
    with console.status("[cyan]Checking Kaggle quotas in parallel...[/cyan]"):
        k_quotas = fetch_all_quotas(cfg)
    for acc, q in zip(cfg.kaggle_accounts, k_quotas, strict=False):
        status = "[green]OK[/green]" if (q.ok and acc.enabled) else ("[dim]disabled[/dim]" if not acc.enabled else "[red]ERR[/red]")
        if q.ok and acc.enabled:
            total_rem += q.remaining_hours
            total_cap += q.total_hours
        refresh_short = q.refresh_at.split("T")[0] if (q.ok and q.refresh_at) else (q.error[:28] if not q.ok else "")
        tbl.add_row(
            "kaggle",
            acc.name,
            q.username or acc.username or "—",
            f"{q.used_hours:.1f}h" if q.ok else "—",
            f"{q.remaining_hours:.1f}h" if q.ok else "—",
            f"{q.total_hours:.0f}h" if q.ok else "—",
            refresh_short,
            status,
        )

    for cq in fetch_all_colab_quotas(cfg):
        tbl.add_row(
            "colab",
            cq.account,
            "—",
            "—",
            "free" if cq.ok else "—",
            "—",
            cq.refresh_at if cq.ok else cq.error[:28],
            "[green]OK[/green]" if cq.ok else "[yellow]auth[/yellow]",
        )

    or_key = resolve_openrouter_api_key(cfg)
    tbl.add_row(
        "openrouter",
        "fallback",
        "—",
        "—",
        ":free" if (cfg.openrouter_enabled and or_key) else "—",
        "—",
        cfg.openrouter_model,
        "[green]READY[/green]" if (cfg.openrouter_enabled and or_key) else "[dim]off[/dim]",
    )
    console.print(tbl)
    console.print(f"\n[bold]Total Kaggle GPU pool:[/bold] [green]{total_rem:.2f}h[/green] / {total_cap:.2f}h ({len(cfg.kaggle_accounts)} acct.)")


@app.command()
def up(
    model: Optional[str] = typer.Argument(None, help="Model key from `gpu-router models`."),
    provider: str = typer.Option("auto", "--provider", "-p", help="auto | kaggle | colab | openrouter"),
    account: Optional[str] = typer.Option(None, "--account", "-a", help="Specific Kaggle account name."),
    ctx: Optional[int] = typer.Option(None, "--ctx", "-c", help="Context length override."),
    set_opencode: bool = typer.Option(False, "--opencode", help="Register gpu-router in OpenCode and set default."),
    cache_auto: bool = typer.Option(False, "--cache-auto", help="Save downloaded weights to a private Kaggle Dataset in the background for 0s future downloads."),
) -> None:
    """Start the local proxy and launch the best available backend (auto-failover across Kaggle accounts)."""
    cfg = load_config()
    if model is not None:
        try:
            get_model(model)
        except KeyError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from None

    if not ensure_proxy_running(cfg):
        console.print(f"[red]Failed to start local proxy. Check {PROXY_LOG}[/red]")
        raise typer.Exit(1)

    # Abort any stale background quota rotation before manually launching a backend
    cancel_rotation(cfg)

    if set_opencode:
        p = register_opencode_provider(cfg, set_default=True)
        console.print(f"[green]✓ OpenCode updated:[/green] {p}")

    order = cfg.backend_order if provider == "auto" else [provider]
    last_err = ""

    for prov in order:
        if prov == "kaggle":
            tried: set[str] = set()
            while True:
                acc, q = select_best_account(cfg, preferred_name=account, exclude_names=tried)
                if acc is None:
                    if not tried:
                        console.print("[yellow]No Kaggle accounts available with enough quota.[/yellow]")
                    break
                tried.add(acc.name)
                m_key = model or cfg.default_kaggle_model
                m_prof = get_model(m_key)
                if m_prof.tier != "kaggle" and model is None:
                    m_prof = get_model(cfg.default_kaggle_model)
                console.print(
                    f"[cyan]▸ Selected Kaggle account [bold]{acc.name}[/bold] ({q.username or '?'}, "
                    f"[green]{q.remaining_hours:.2f}h[/green] left) · model [bold]{m_prof.key}[/bold][/cyan]"
                )
                eff_cache_auto = cache_auto or cfg.auto_cache_kaggle
                if not eff_cache_auto:
                    from gpu_router.config import get_cached_dataset
                    if not get_cached_dataset(cfg, acc.name, m_prof.key, username=q.username or acc.username):
                        console.print("  [dim]Tip: add --cache-auto (or config set auto_cache_kaggle true) to save weights to a private Kaggle Dataset.[/dim]")
                try:
                    def _prog(msg: str) -> None:
                        console.print(f"  [dim]{escape(msg)}[/dim]")

                    upstream = start_kaggle(cfg, acc, m_prof, ctx=ctx, on_progress=_prog, cache_auto=eff_cache_auto)
                    _activate_upstream(upstream)
                    _print_ready(cfg, upstream)
                    return
                except Exception as exc:
                    last_err = str(exc)
                    console.print(f"[red]✗ Kaggle '{acc.name}' failed: {exc}[/red]")
                    is_queue_or_cancel = "stayed in QUEUED" in last_err or "Cancelled" in last_err
                    if not is_queue_or_cancel:
                        err_s = last_err[:200]
                        cd_ts = time.time() + 300

                        def _mark_k_err(latest: RouterConfig, _name: str = acc.name, _err: str = err_s, _cd: float = cd_ts) -> None:
                            a = find_kaggle_account(latest, _name)
                            if a:
                                a.last_error = _err
                                a.cooldown_until = _cd

                        update_config(_mark_k_err)
                    if account or provider != "auto":
                        break
                    console.print("[yellow]↻ Failing over to next account / backend...[/yellow]")

        elif prov == "colab":
            m_key = model or cfg.default_colab_model
            m_prof = get_model(m_key)
            if m_prof.tier != "colab" and provider == "auto":
                m_prof = get_model(cfg.default_colab_model)
            tried_c: set[str] = set()
            while True:
                cacc = select_best_colab_account(cfg, preferred_name=account, exclude_names=tried_c)
                if cacc is None:
                    if not tried_c:
                        console.print("[yellow]No Colab accounts available.[/yellow]")
                    break
                tried_c.add(cacc.name)
                console.print(f"[cyan]▸ Trying Colab Free 1×T4 ([bold]{cacc.name}[/bold]) · model [bold]{m_prof.key}[/bold][/cyan]")
                try:
                    upstream = start_colab(
                        cfg,
                        m_prof,
                        ctx=ctx,
                        account=cacc,
                        on_progress=lambda msg: console.print(f"  [dim]{escape(msg)}[/dim]"),
                    )
                    _activate_upstream(upstream)
                    _print_ready(cfg, upstream)
                    return
                except Exception as exc:
                    last_err = str(exc)
                    err_s = str(exc)[:200]
                    cd_ts = time.time() + 300

                    def _mark_c_err(latest: RouterConfig, _name: str = cacc.name, _err: str = err_s, _cd: float = cd_ts) -> None:
                        a = find_colab_account(latest, _name)
                        if a:
                            a.last_error = _err
                            a.cooldown_until = _cd

                    update_config(_mark_c_err)
                    console.print(f"[red]✗ Colab ({cacc.name}) failed: {exc}[/red]")
                    if account:
                        break

        elif prov == "openrouter":
            upstream = build_openrouter_upstream(cfg)
            if upstream is not None:
                _activate_upstream(upstream)
                _print_ready(cfg, upstream)
                return
            console.print("[yellow]OpenRouter fallback is disabled or missing API key.[/yellow]")

    console.print(f"[red]Could not start any backend.[/red] {last_err}")
    if not cfg.kaggle_accounts and not cfg.colab_accounts:
        console.print(
            "[dim]Next steps:\n"
            "  1. uv tool install kaggle\n"
            "  2. gpu-router account add kaggle default\n"
            "  3. gpu-router doctor[/dim]"
        )
    raise typer.Exit(1)


@app.command()
def down(stop_local_proxy: bool = typer.Option(False, "--stop-proxy", help="Also stop the local proxy daemon.")) -> None:
    """Stop active remote GPU session immediately (frees quota)."""
    cfg = load_config()
    _stop_active_backend(cfg)
    if stop_local_proxy:
        if stop_proxy(cfg):
            console.print("[green]✓ Local proxy stopped.[/green]")
        else:
            console.print("[yellow]! Local proxy is still listening on port "
                          f"{cfg.proxy_port} (possibly started from a different GPU_ROUTER_HOME).[/yellow]")


@app.command()
def switch(
    provider: str = typer.Argument(..., help="kaggle | colab | openrouter"),
    model: Optional[str] = typer.Option(None, "--model", "-m"),
    account: Optional[str] = typer.Option(None, "--account", "-a"),
    ctx: Optional[int] = typer.Option(None, "--ctx", "-c"),
) -> None:
    """Gracefully stop current backend and hot-swap to another provider/account."""
    cfg = load_config()
    _stop_active_backend(cfg)
    up(model=model, provider=provider, account=account, ctx=ctx, set_opencode=False)


@app.command()
def status() -> None:
    """Show proxy state, active backend, live remote telemetry, and idle countdown."""
    cfg = load_config()
    st = load_state()
    proxy_ok = is_proxy_running(cfg)
    active = st.active

    txt = Text()
    txt.append("Proxy      : ", style="dim")
    txt.append("ONLINE" if proxy_ok else "OFFLINE", style="bold green" if proxy_ok else "bold red")
    txt.append(f"  http://{cfg.proxy_host}:{cfg.proxy_port}/v1\n", style="cyan")
    txt.append("Requests   : ", style="dim")
    txt.append(f"{st.total_requests}\n")

    if active is None:
        if st.pending is not None:
            p = st.pending
            txt.append("Starting   : ", style="dim")
            txt.append(f"{p.provider}/{p.account_name} [{p.phase.upper()}]", style="bold yellow")
            if p.started_at:
                txt.append(f"  elapsed {_fmt_duration(time.time() - p.started_at)}", style="dim")
            txt.append("\n")
            if p.kernel_id:
                txt.append("Kernel     : ", style="dim")
                txt.append(f"https://www.kaggle.com/code/{p.kernel_id}\n")
            if p.message:
                txt.append("Progress   : ", style="dim")
                txt.append(f"{p.message}\n", style="dim")
        else:
            txt.append("Active GPU : ", style="dim")
            fb = build_openrouter_upstream(cfg)
            if fb:
                txt.append(f"none (fallback: openrouter/{fb.model_alias})\n", style="yellow")
            else:
                txt.append("none (offline)\n", style="red")
    else:
        txt.append("Active     : ", style="dim")
        txt.append(f"{active.provider}", style="bold cyan")
        if active.account_name:
            txt.append(f" ({active.account_name} / {active.username or '?'})")
        txt.append("\nModel      : ", style="dim")
        txt.append(f"{active.model_alias} [ctx={active.ctx}]\n", style="bold green")
        txt.append("Uptime     : ", style="dim")
        txt.append(f"{_fmt_duration(time.time() - active.started_at)}\n")
        if active.provider == "kaggle":
            rstat = get_kaggle_remote_status(active)
            if rstat:
                idle_rem = rstat.get("idle_remaining_s")
                idle_str = "disabled (manual)" if (idle_rem is None or rstat.get("idle_disabled")) else _fmt_duration(idle_rem)
                txt.append("Remote     : ", style="dim")
                txt.append(
                    f"reqs={rstat.get('request_count')} | "
                    f"idle_left={idle_str} | "
                    f"smoke={rstat.get('smoke_tps')} tok/s | "
                    f"tools={'OK' if rstat.get('tool_call_ok') else 'WARN'}\n",
                    style="green",
                )
                for g in rstat.get("gpus", []):
                    txt.append(f"  GPU      : {g}\n", style="dim")
            else:
                txt.append("Remote     : unreachable\n", style="red")
        elif active.provider == "colab":
            rstat = get_colab_remote_status(active)
            if rstat:
                idle_rem = rstat.get("idle_remaining_s")
                idle_str = "disabled (manual)" if (idle_rem is None or rstat.get("idle_disabled")) else _fmt_duration(idle_rem)
                txt.append("Remote     : ", style="dim")
                txt.append(
                    f"reqs={rstat.get('request_count')} | "
                    f"active={rstat.get('active_requests')} | "
                    f"idle_left={idle_str}\n",
                    style="green",
                )
            else:
                txt.append("Remote     : tunnel unreachable (reconnecting...)\n", style="yellow")
    console.print(Panel(txt, title="[bold]gpu-router status[/bold]", border_style="cyan"))


@app.command()
def logs(
    lines: int = typer.Option(50, "--lines", "-n"),
    proxy: bool = typer.Option(False, "--proxy", help="Show local proxy log instead of backend log."),
) -> None:
    """Print tail of the latest backend or proxy log."""
    if proxy:
        p = PROXY_LOG
    else:
        st = load_state()
        if st.active and st.active.provider == "kaggle":
            p = LOGS_DIR / f"kaggle-{st.active.account_name}.log"
        elif st.active and st.active.provider == "colab":
            p = LOGS_DIR / f"colab-tunnel-{load_config().colab_session_name}-{st.active.account_name}.log"
        else:
            candidates = sorted(LOGS_DIR.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
            if not candidates:
                console.print("[yellow]No logs yet.[/yellow]")
                return
            p = candidates[0]
    if not p.exists():
        console.print(f"[yellow]File not found: {p}[/yellow]")
        return
    console.print(f"[dim]--- {p} ---[/dim]")
    console.print("\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]))


@app.command("proxy-serve", hidden=True)
def proxy_serve() -> None:
    run_proxy_forever()


@app.command("colab-tunnel-serve", hidden=True)
def colab_tunnel_serve(cfg_path: str, session: str, key_path: str) -> None:
    run_colab_tunnel_loop(cfg_path, session, key_path)


# --- Multi-account Kaggle pool commands ---
@account_app.command("list")
def account_list() -> None:
    """List configured Kaggle and Colab accounts in the pools."""
    cfg = load_config()
    tbl = Table(title=f"Account Pool (Kaggle strategy: {cfg.kaggle_selection_strategy})")
    tbl.add_column("Provider", style="magenta", no_wrap=True)
    tbl.add_column("Name", style="bold cyan", no_wrap=True)
    tbl.add_column("Identity", no_wrap=True)
    tbl.add_column("Enabled", no_wrap=True)
    tbl.add_column("Priority", justify="right", no_wrap=True)
    tbl.add_column("Last Remaining", justify="right", no_wrap=True)
    for acc in cfg.kaggle_accounts:
        rem = f"{acc.last_remaining_hours:.2f}h" if acc.last_remaining_hours is not None else "—"
        tbl.add_row(
            "kaggle",
            acc.name,
            acc.username or "—",
            "[green]yes[/green]" if acc.enabled else "[red]no[/red]",
            str(acc.priority),
            rem,
        )
    for acc in cfg.colab_accounts:
        tbl.add_row(
            "colab",
            acc.name,
            acc.email or "—",
            "[green]yes[/green]" if acc.enabled else "[red]no[/red]",
            str(acc.priority),
            "free T4",
        )
    console.print(tbl)


@account_app.command("add")
def account_add(
    provider: str = typer.Argument(..., help="kaggle | colab"),
    name: str = typer.Argument(..., help="Short label for this account (e.g. work, alt2)."),
    priority: int = typer.Option(100, "--priority", help="Tie-break priority (lower = first)."),
) -> None:
    """Authenticate and add a new Kaggle or Google Colab account to the pool."""
    import sys

    try:
        name = validate_account_name(name)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from None
    cfg = load_config()
    if provider == "colab":
        if find_colab_account(cfg, name):
            console.print(f"[red]Colab account '{name}' already exists.[/red]")
            raise typer.Exit(1)
        c_ok, _ = cli_available("colab")
        if not c_ok:
            hint = provider_install_hint("colab")
            console.print("[yellow]Google Colab CLI ('colab') is not installed.[/yellow]")
            if sys.stdin.isatty() and provider_install_command("colab") and typer.confirm(f"Install now using '{hint}'?", default=True):
                with console.status(f"[cyan]Running {hint}...[/cyan]"):
                    ok, msg = install_provider_cli("colab")
                if not ok:
                    console.print(f"[red]✗ {msg}[/red]")
                    console.print(f"[dim]Manual install: {hint}[/dim]")
                    raise typer.Exit(1)
                console.print(f"[green]✓ {msg}[/green]")
            else:
                console.print(f"[cyan]Install it with:[/cyan] {hint}")
                console.print("[dim]Or run `gpu-router` TUI to install it with one click.[/dim]")
                raise typer.Exit(1)
        console.print(f"[cyan]Starting Colab login for [bold]{name}[/bold] (stored in OS keyring)...[/cyan]")
        try:
            acc, q = login_colab_account(name, priority=priority)
        except Exception as exc:
            console.print(f"[red]✗ {exc}[/red]")
            raise typer.Exit(1) from None
        cfg.colab_accounts.append(acc)
        save_config(cfg)
        console.print(f"[green]✓ Added colab/{name}[/green] ({'ready' if q.ok else q.error})")
        return

    if provider != "kaggle":
        console.print("[red]Valid providers: kaggle | colab[/red]")
        raise typer.Exit(1)
    if find_kaggle_account(cfg, name):
        console.print(f"[red]Account '{name}' already exists.[/red]")
        raise typer.Exit(1)

    k_ok, kaggle_bin = cli_available("kaggle")
    if not k_ok:
        hint = provider_install_hint("kaggle")
        console.print("[yellow]Kaggle CLI ('kaggle') is not installed.[/yellow]")
        if sys.stdin.isatty() and provider_install_command("kaggle") and typer.confirm(f"Install now using '{hint}'?", default=True):
            with console.status(f"[cyan]Running {hint}...[/cyan]"):
                ok, msg = install_provider_cli("kaggle")
            if not ok:
                console.print(f"[red]✗ {msg}[/red]")
                console.print(f"[dim]Manual install: {hint}[/dim]")
                raise typer.Exit(1)
            console.print(f"[green]✓ {msg}[/green]")
            k_ok, kaggle_bin = cli_available("kaggle")
        else:
            console.print(f"[cyan]Install it with:[/cyan] {hint}")
            console.print("[dim]Or run `gpu-router` TUI to install it with one click.[/dim]")
            raise typer.Exit(1)
        if not k_ok:
            console.print("[red]Kaggle CLI still not found after install; restart your terminal and try again.[/red]")
            raise typer.Exit(1)

    kdir = KAGGLE_ACCOUNTS_DIR / name
    existed = kdir.exists()
    kdir.mkdir(parents=True, exist_ok=True)
    safe_chmod(kdir, 0o700)

    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = str(kdir)

    console.print(f"[cyan]Starting Kaggle login for [bold]{name}[/bold] (in {kdir})...[/cyan]")
    try:
        res = subprocess.run([kaggle_bin, "auth", "login"], env=env)
    except OSError as exc:
        if not existed and kdir.exists() and not any(kdir.iterdir()):
            kdir.rmdir()
        console.print(f"[red]✗ Could not launch Kaggle CLI ({kaggle_bin}): {exc}[/red]")
        raise typer.Exit(1) from None
    if res.returncode != 0:
        if not existed and kdir.exists() and not any(kdir.iterdir()):
            kdir.rmdir()
        console.print("[red]Authorization aborted.[/red]")
        raise typer.Exit(1)

    acc = KaggleAccount(name=name, config_dir=str(kdir), priority=priority)
    acc.username = get_account_username(acc)
    q = fetch_account_quota(acc)
    if q.ok:
        acc.last_remaining_hours = q.remaining_hours
        acc.last_total_hours = q.total_hours
        acc.last_refresh_at = q.refresh_at
    cfg.kaggle_accounts.append(acc)
    save_config(cfg)
    console.print(
        f"[green]✓ Added kaggle/{name} ({acc.username or '?'}) — "
        f"{q.remaining_hours:.2f}h / {q.total_hours:.2f}h GPU available[/green]"
    )


@account_app.command("remove")
def account_remove(
    name: str = typer.Argument(...),
    provider: str = typer.Option("auto", "--provider", "-p", help="auto | kaggle | colab"),
) -> None:
    """Remove a Kaggle or Colab account from the pool config."""
    cfg = load_config()
    removed = False
    removed_cache_keys: list[str] = []
    if provider in ("auto", "kaggle"):
        before = len(cfg.kaggle_accounts)
        cfg.kaggle_accounts = [a for a in cfg.kaggle_accounts if a.name != name]
        if len(cfg.kaggle_accounts) < before:
            removed = True
            for ck in [k for k in cfg.kaggle_dataset_cache if parse_cache_key(k)[0] == name]:
                del cfg.kaggle_dataset_cache[ck]
                removed_cache_keys.append(ck)
    if provider in ("auto", "colab"):
        before = len(cfg.colab_accounts)
        cfg.colab_accounts = [a for a in cfg.colab_accounts if a.name != name]
        removed = removed or len(cfg.colab_accounts) < before
    if not removed:
        console.print(f"[red]Account '{name}' not found.[/red]")
        raise typer.Exit(1)
    save_config(cfg)
    console.print(f"[green]✓ Account '{name}' removed from pool.[/green]")
    if removed_cache_keys:
        console.print(f"[dim]  Also removed scoped cache links: {', '.join(removed_cache_keys)}[/dim]")


@account_app.command("toggle")
def account_toggle(
    name: str = typer.Argument(...),
    enabled: bool = typer.Option(..., "--on/--off"),
    provider: str = typer.Option("auto", "--provider", "-p", help="auto | kaggle | colab"),
) -> None:
    """Enable or disable a Kaggle or Colab account in the pool."""
    cfg = load_config()
    acc = None
    label = ""
    if provider in ("auto", "kaggle"):
        acc = find_kaggle_account(cfg, name)
        if acc:
            label = "kaggle"
    if acc is None and provider in ("auto", "colab"):
        acc = find_colab_account(cfg, name)
        if acc:
            label = "colab"
    if not acc:
        console.print(f"[red]Account '{name}' not found.[/red]")
        raise typer.Exit(1)
    acc.enabled = enabled
    acc.cooldown_until = 0.0
    save_config(cfg)
    console.print(f"[green]✓ {label}/{name} → {'enabled' if enabled else 'disabled'}.[/green]")


@account_app.command("strategy")
def account_strategy(strategy: str = typer.Argument(..., help="most_remaining | soonest_refresh | priority")) -> None:
    """Set Kaggle multi-account selection strategy."""
    if strategy not in ("most_remaining", "soonest_refresh", "priority"):
        console.print("[red]Valid strategies: most_remaining | soonest_refresh | priority[/red]")
        raise typer.Exit(1)
    cfg = load_config()
    cfg.kaggle_selection_strategy = strategy  # type: ignore[assignment]
    save_config(cfg)
    console.print(f"[green]✓ Kaggle selection strategy: {strategy}[/green]")


# --- OpenCode integration ---
@opencode_app.command("init")
def opencode_init(set_default: bool = typer.Option(False, "--set-default", help="Set gpu-router as default OpenCode model.")) -> None:
    """Register gpu-router as a custom OpenAI-compatible provider in OpenCode."""
    cfg = load_config()
    ensure_proxy_running(cfg)
    path = register_opencode_provider(cfg, set_default=set_default)
    console.print(f"[green]✓ Registered 'gpu-router' provider in {path}[/green]")
    console.print(f"  Model: [bold]gpu-router/{cfg.virtual_model_name}[/bold]")
    console.print(f"  Base URL: [cyan]http://{cfg.proxy_host}:{cfg.proxy_port}/v1[/cyan]")


# --- Config commands ---
@config_app.command("show")
def config_show() -> None:
    """Display current router configuration."""
    cfg = load_config()
    console.print(f"[dim]{CONFIG_PATH}[/dim]")
    safe = cfg.model_dump()
    safe["proxy_api_key"] = safe["proxy_api_key"][:14] + "..."
    console.print_json(data=safe)


@config_app.command("set")
def config_set(key: str = typer.Argument(...), value: str = typer.Argument(...)) -> None:
    """Update a scalar setting in config.json and reload the live proxy."""
    protected = {"kaggle_accounts", "colab_accounts", "kaggle_dataset_cache"}
    if key in protected:
        console.print(f"[red]Use dedicated `account` / `cache` commands to edit '{key}'.[/red]")
        raise typer.Exit(1)
    cfg = load_config()
    data = cfg.model_dump()
    if key not in data:
        console.print(f"[red]Unknown key '{key}'.[/red]")
        raise typer.Exit(1)
    cur = data[key]
    try:
        if isinstance(cur, bool):
            norm = value.strip().lower()
            if norm in ("1", "true", "yes", "on"):
                parsed = True
            elif norm in ("0", "false", "no", "off"):
                parsed = False
            else:
                raise ValueError("expected boolean: true/false, yes/no, on/off, or 1/0")
        elif isinstance(cur, int):
            parsed = int(value)
        elif isinstance(cur, float):
            parsed = float(value)
        elif isinstance(cur, list):
            parsed = [x.strip() for x in value.split(",") if x.strip()]
        else:
            parsed = value

        if key in ("default_kaggle_model", "default_colab_model"):
            get_model(str(parsed))
        if key == "proxy_port" and not (1 <= int(parsed) <= 65535):
            raise ValueError("proxy_port must be between 1 and 65535")
        if key == "idle_minutes" and int(parsed) < 0:
            raise ValueError("idle_minutes must be >= 0 (0 disables auto-shutdown)")

        data[key] = parsed
        new_cfg = RouterConfig.model_validate(data)
    except Exception as exc:
        console.print(f"[red]Invalid value for '{key}': {exc}[/red]")
        raise typer.Exit(1) from None

    save_config(new_cfg)
    reloaded = reload_proxy_config(new_cfg)
    note = " (proxy reloaded)" if reloaded else ""
    console.print(f"[green]✓ {key} = {parsed!r}{note}[/green]")


# --- Private Kaggle Dataset cache commands ---
@cache_app.command("list")
def cache_list() -> None:
    """List linked private Kaggle Datasets used for zero-download model starts."""
    cfg = load_config()
    if not cfg.kaggle_dataset_cache:
        console.print("[dim]No dataset caches linked. Example: gpu-router cache link qwen3-coder-30b user/gguf-qwen3-coder-30b --account default[/dim]")
        return
    tbl = Table(title="Linked Kaggle Dataset Caches")
    tbl.add_column("Account", style="magenta", no_wrap=True)
    tbl.add_column("Model Key", style="bold cyan", no_wrap=True)
    tbl.add_column("Dataset (owner/slug)", style="green")
    for k, v in sorted(cfg.kaggle_dataset_cache.items()):
        acc_name, model_key = parse_cache_key(k)
        tbl.add_row(acc_name or "owner-match", model_key, v)
    console.print(tbl)


@cache_app.command("link")
def cache_link(
    model_key: str = typer.Argument(..., help="Model key from `gpu-router models`."),
    dataset_ref: str = typer.Argument(..., help="Private Kaggle Dataset slug: owner/dataset-slug"),
    account: Optional[str] = typer.Option(None, "--account", "-a", help="Kaggle account name to scope this cache to."),
) -> None:
    """Link a private Kaggle Dataset so `server.py` mounts weights from /kaggle/input/ (0s download)."""
    try:
        get_model(model_key)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from None
    if "/" not in dataset_ref:
        console.print("[red]Expected format: owner/dataset-slug[/red]")
        raise typer.Exit(1)
    cfg = load_config()
    scoped_account = account
    if scoped_account:
        if not find_kaggle_account(cfg, scoped_account):
            console.print(f"[red]Kaggle account '{scoped_account}' not found.[/red]")
            raise typer.Exit(1)
    else:
        owner = dataset_ref.split("/", 1)[0].strip().lower()
        matched = next((a for a in cfg.kaggle_accounts if a.username and a.username.strip().lower() == owner), None)
        if matched:
            scoped_account = matched.name

    store_key = cache_key_for(scoped_account, model_key) if scoped_account else model_key
    cfg.kaggle_dataset_cache[store_key] = dataset_ref
    save_config(cfg)
    if scoped_account:
        console.print(f"[green]✓ \\[{scoped_account}] {model_key} → {dataset_ref} (scoped to account '{scoped_account}')[/green]")
    else:
        console.print(
            f"[green]✓ {model_key} → {dataset_ref}[/green] "
            "[dim](owner-matched only; pass --account <name> to scope explicitly)[/dim]"
        )


@cache_app.command("remove")
def cache_remove(
    model_key: str = typer.Argument(...),
    account: Optional[str] = typer.Option(None, "--account", "-a", help="Kaggle account name for a scoped cache entry."),
) -> None:
    """Unlink a cached Kaggle Dataset for a model (optionally scoped to an account)."""
    cfg = load_config()
    if account:
        store_key = cache_key_for(account, model_key)
        if store_key not in cfg.kaggle_dataset_cache:
            console.print(f"[yellow]No cache linked for '{model_key}' on account '{account}'.[/yellow]")
            return
        del cfg.kaggle_dataset_cache[store_key]
        save_config(cfg)
        console.print(f"[green]✓ Cache unlinked for \\[{account}] '{model_key}'.[/green]")
        return

    if model_key in cfg.kaggle_dataset_cache:
        del cfg.kaggle_dataset_cache[model_key]
        save_config(cfg)
        console.print(f"[green]✓ Cache unlinked for '{model_key}'.[/green]")
        return

    matches = [k for k in cfg.kaggle_dataset_cache if parse_cache_key(k)[1] == model_key]
    if len(matches) == 1:
        del cfg.kaggle_dataset_cache[matches[0]]
        save_config(cfg)
        acc_name, _ = parse_cache_key(matches[0])
        console.print(f"[green]✓ Cache unlinked for \\[{acc_name}] '{model_key}'.[/green]")
        return
    if len(matches) > 1:
        accs = ", ".join(parse_cache_key(k)[0] or "?" for k in matches)
        console.print(f"[yellow]Multiple accounts have a cache for '{model_key}' ({accs}). Specify --account <name>.[/yellow]")
        raise typer.Exit(1)
    console.print(f"[yellow]No cache linked for '{model_key}'.[/yellow]")


@cache_app.command("sync")
def cache_sync() -> None:
    """Finalize any completed background auto-cache Kaggle Dataset uploads."""
    cfg = load_config()
    refs = process_pending_cache_jobs(cfg)
    if refs:
        for ref in refs:
            console.print(f"[green]✓ Finalized & linked private dataset: {ref}[/green]")
    else:
        console.print("[dim]No completed pending auto-cache jobs ready to finalize.[/dim]")


@cache_app.command("prepare")
def cache_prepare(
    model_key: str = typer.Argument(..., help="Model key to generate dataset-metadata.json for."),
    out_dir: str = typer.Option("./kaggle-cache", "--out", "-o", help="Directory to write dataset-metadata.json."),
    account: Optional[str] = typer.Option(None, "--account", "-a"),
) -> None:
    """Generate a private dataset-metadata.json and exact upload instructions."""
    import json
    try:
        m = get_model(model_key)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from None
    cfg = load_config()
    acc = find_kaggle_account(cfg, account) if account else (cfg.kaggle_accounts[0] if cfg.kaggle_accounts else None)
    user = (acc.username if acc and acc.username else "YOUR_USERNAME")
    acc_flag = f" --account {acc.name}" if acc else ""
    slug = f"gguf-{model_key}"
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    meta = {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}
    (p / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    console.print(f"[green]✓ Created {p / 'dataset-metadata.json'}[/green]")
    console.print(f"  1. Place files in [bold]{p}[/bold]: {', '.join([m.filename, *m.extra_files])}")
    console.print(f"  2. Upload (private): [cyan]kaggle datasets create -p {p}[/cyan]")
    console.print(f"  3. Link it: [cyan]gpu-router cache link {model_key} {user}/{slug}{acc_flag}[/cyan]")
