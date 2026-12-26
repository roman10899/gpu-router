"""Admin CLI sub-commands for gpu-router: account pools, opencode, config, and dataset cache."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from gpu_router.backends.colab_backend import login_colab_account
from gpu_router.backends.kaggle_backend import (
    fetch_account_quota,
    get_account_username,
    process_pending_cache_jobs,
)
from gpu_router.catalog import get_model
from gpu_router.config import (
    CONFIG_PATH,
    KAGGLE_ACCOUNTS_DIR,
    KaggleAccount,
    RouterConfig,
    cache_key_for,
    find_colab_account,
    find_kaggle_account,
    load_config,
    parse_cache_key,
    save_config,
    validate_account_name,
)
from gpu_router.opencode import register_opencode_provider
from gpu_router.platform_utils import (
    cli_available,
    install_provider_cli,
    provider_install_command,
    provider_install_hint,
    safe_chmod,
)
from gpu_router.proxy_client import ensure_proxy_running, reload_proxy_config

console = Console()
account_app = typer.Typer(help="Manage pooled Kaggle and Colab accounts.")
opencode_app = typer.Typer(help="Configure and launch OpenCode with gpu-router.")
config_app = typer.Typer(help="Inspect and edit router configuration.")
cache_app = typer.Typer(help="Manage private Kaggle Dataset caches for instant cold starts.")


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
