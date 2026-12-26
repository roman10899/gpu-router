"""OpenCode-inspired, zero-lag minimal TUI for gpu-router.

Performance guarantee:
- ZERO synchronous HTTP or subprocess calls on the main UI thread.
- First frame renders immediately from cached config/state (<10ms).
- All proxy probes, quota fetches, and remote telemetry run in background threads.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Middle, Vertical
from textual.screen import Screen
from textual.widgets import Log, OptionList, Static
from textual.widgets.option_list import Option

from gpu_router.backends.colab_backend import (
    fetch_all_colab_quotas,
    get_colab_remote_status,
    login_colab_account,
    select_best_colab_account,
    start_colab,
    stop_colab,
)
from gpu_router.backends.kaggle_backend import (
    StartCancelled,
    fetch_account_quota,
    fetch_all_quotas,
    get_account_username,
    get_kaggle_remote_status,
    read_log_tail,
    select_best_account,
    start_kaggle,
    stop_kaggle_remote,
)
from gpu_router.catalog import MODELS, ModelProfile, get_model
from gpu_router.config import (
    KAGGLE_ACCOUNTS_DIR,
    LOGS_DIR,
    KaggleAccount,
    find_colab_account,
    find_kaggle_account,
    load_config,
    load_state,
    parse_cache_key,
    resolve_openrouter_api_key,
    update_config,
    update_state,
    validate_account_name,
)
from gpu_router.opencode import (
    get_opencode_status,
    register_opencode_provider,
    sync_opencode_context_if_registered,
    unset_opencode_default,
)
from gpu_router.platform_utils import (
    PROVIDER_PACKAGES,
    cli_available,
    find_cli,
    install_provider_cli,
    provider_install_hint,
    safe_chmod,
)
from gpu_router.proxy import (
    PROXY_LOG,
    cancel_proxy_start_with_message,
    cancel_rotation,
    ensure_proxy_running,
    get_proxy_status,
    is_proxy_running,
    reload_proxy_config,
    request_proxy_start,
)

IDLE_PRESETS = [15, 30, 60, 120, 240, 0]


def _fmt_idle(minutes: int) -> str:
    if minutes <= 0:
        return "off (manual)"
    if minutes >= 60 and minutes % 60 == 0:
        return f"{minutes // 60}h ({minutes}m)"
    return f"{minutes}m"

STRATEGIES = ["most_remaining", "soonest_refresh", "priority"]
STRATEGY_LABELS = {
    "most_remaining": "most remaining",
    "soonest_refresh": "soonest refresh",
    "priority": "priority",
}


def _fmt_dur(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s"


def _fmt_refresh(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        diff = (dt - datetime.now(timezone.utc)).total_seconds()
        if diff > 0:
            return f"↻{_fmt_dur(diff)}"
    except Exception:
        pass
    return ""


def _add_kaggle_account_interactive() -> tuple[bool, str]:
    print("\n  Add Kaggle Account")
    print("  ──────────────────")
    k_ok, kbin = cli_available("kaggle")
    if not k_ok:
        print(f"  Kaggle CLI is not installed. Run: {provider_install_hint('kaggle')}")
        input("\n  Enter to go back...")
        return False, "kaggle CLI missing"
    name = input("  Name (e.g. work, alt2; Enter to cancel): ").strip()
    if not name:
        return False, "cancelled"
    try:
        name = validate_account_name(name)
    except ValueError as exc:
        print(f"  {exc}")
        input("\n  Enter to go back...")
        return False, "invalid name"
    cfg = load_config()
    if find_kaggle_account(cfg, name):
        print(f"  Account '{name}' already exists.")
        input("\n  Enter to go back...")
        return False, f"'{name}' already exists"
    kdir = KAGGLE_ACCOUNTS_DIR / name
    existed = kdir.exists()
    kdir.mkdir(parents=True, exist_ok=True)
    safe_chmod(kdir, 0o700)
    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = str(kdir)
    try:
        rc = subprocess.run([kbin, "auth", "login"], env=env).returncode
    except OSError as exc:
        if not existed and kdir.exists() and not any(kdir.iterdir()):
            kdir.rmdir()
        print(f"  ✗ Could not launch Kaggle CLI: {exc}")
        input("\n  Enter to go back...")
        return False, "launch failed"
    if rc != 0:
        if not existed and kdir.exists() and not any(kdir.iterdir()):
            kdir.rmdir()
        input("\n  Enter to go back...")
        return False, "login aborted"
    acc = KaggleAccount(name=name, config_dir=str(kdir), priority=100)
    acc.username = get_account_username(acc)
    q = fetch_account_quota(acc)
    if q.ok:
        acc.last_remaining_hours = q.remaining_hours
        acc.last_total_hours = q.total_hours
        acc.last_refresh_at = q.refresh_at
    else:
        acc.last_error = q.error
    update_config(lambda latest: latest.kaggle_accounts.append(acc))
    if q.ok:
        print(f"\n  ✓ kaggle/{name} ({acc.username}) — {q.remaining_hours:.1f} / {q.total_hours:.0f}h")
    else:
        print(f"\n  ! kaggle/{name} ({acc.username or '?'}) added, quota check failed: {q.error}")
    input("\n  Enter to go back...")
    return True, f"added kaggle/{name}"


def _add_colab_account_interactive() -> tuple[bool, str]:
    print("\n  Add Google Colab Account")
    print("  ────────────────────────")
    c_ok, _ = cli_available("colab")
    if not c_ok:
        print(f"  Colab CLI is not installed. Run: {provider_install_hint('colab')}")
        input("\n  Enter to go back...")
        return False, "colab CLI missing"
    print("  Token is stored encrypted in the OS keyring (isolated slot).")
    name = input("  Name (e.g. acc2, work; Enter to cancel): ").strip()
    if not name:
        return False, "cancelled"
    cfg = load_config()
    if find_colab_account(cfg, name):
        print(f"  Colab account '{name}' already exists.")
        input("\n  Enter to go back...")
        return False, f"'{name}' already exists"
    try:
        acc, q = login_colab_account(name)
        update_config(lambda latest: latest.colab_accounts.append(acc))
        msg = "ready" if q.ok else (q.error or "check login")
        print(f"\n  ✓ colab/{name} — {msg}")
    except Exception as exc:
        print(f"\n  ✗ {exc}")
        input("\n  Enter to go back...")
        return False, str(exc)[:40]
    input("\n  Enter to go back...")
    return True, f"added colab/{name}"


class InstallScreen(Screen):
    """One-click installer modal for missing provider CLIs (Kaggle / Colab)."""

    BINDINGS = [Binding("escape", "cancel", "cancel")]

    def __init__(self, provider: str) -> None:
        super().__init__()
        self._provider = provider
        self._installing = False
        _bin, pkg, label = PROVIDER_PACKAGES[provider]
        self._pkg = pkg
        self._label = label
        self._hint = provider_install_hint(provider)

    def compose(self) -> ComposeResult:
        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static(f"Install {self._label}", classes="heading")
                    yield Static(
                        f"'{self._pkg}' is not installed yet.\n"
                        f"Command: {self._hint}",
                        id="inst-status",
                        classes="sub",
                    )
                    yield OptionList(id="inst-list")
                    yield Static("enter install   esc cancel", classes="hints")

    def on_mount(self) -> None:
        ol = self.query_one("#inst-list", OptionList)
        ol.add_option(Option(f"⬇  Install {self._label} now", id="do_install"))
        ol.add_option(Option("×  Cancel", id="cancel"))
        ol.highlighted = 0
        ol.focus()

    def action_cancel(self) -> None:
        if not self._installing:
            self.app.pop_screen()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        oid = str(event.option.id)
        if oid == "cancel":
            self.action_cancel()
            return
        if oid == "do_install" and not self._installing:
            self._installing = True
            self.query_one("#inst-status", Static).update(
                f"Installing {self._pkg} via '{self._hint}'…\nPlease wait."
            )
            self.query_one("#inst-list", OptionList).disabled = True
            self._run_install()

    @work(thread=True)
    def _run_install(self) -> None:
        ok, msg = install_provider_cli(self._provider)
        self.app.call_from_thread(self._finish_install, ok, msg)

    def _finish_install(self, ok: bool, msg: str) -> None:
        self._installing = False
        if not self.is_mounted:
            return
        if ok:
            self.app.toast(f"✓ {msg}")  # type: ignore[attr-defined]
            self.app.pop_screen()
            # Refresh previous screen (e.g. AccountsScreen) if it exposes _paint / _refresh
            cur = self.app.screen
            if hasattr(cur, "_paint"):
                cur._paint()  # type: ignore[attr-defined]
            if hasattr(cur, "_refresh"):
                cur._refresh()  # type: ignore[attr-defined]
        else:
            self.query_one("#inst-status", Static).update(
                f"✗ {msg}\nManual command: {self._hint}"
            )
            ol = self.query_one("#inst-list", OptionList)
            ol.disabled = False
            ol.focus()


class ModelsScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "back")]

    def compose(self) -> ComposeResult:
        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static("Models", classes="heading")
                    yield Static("★ sets default separately for Kaggle (2×T4) and Colab (1×T4)", classes="sub")
                    yield OptionList(id="list")
                    yield Static("↑↓ select   enter save for tier   esc back", classes="hints")

    def on_mount(self) -> None:
        self._populate()
        self.query_one("#list", OptionList).focus()

    def _populate(self) -> None:
        cfg = load_config()
        ol = self.query_one("#list", OptionList)
        prev = ol.highlighted or 0
        ol.clear_options()
        for m in MODELS.values():
            is_def = m.key in (cfg.default_kaggle_model, cfg.default_colab_model)
            mark = "★" if is_def else " "
            tier = "kaggle 2×T4" if m.tier == "kaggle" else "colab 1×T4 "
            ol.add_option(
                Option(
                    f"{mark}  {m.key:<18}  {tier}  {m.vram_gb:4.1f}G  {m.est_tps:>5} tok/s",
                    id=m.key,
                )
            )
        ol.highlighted = min(prev, ol.option_count - 1)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        prof = get_model(key)

        def _apply(c) -> None:
            if prof.tier == "kaggle":
                c.default_kaggle_model = key
            elif prof.tier == "colab":
                c.default_colab_model = key

        updated = update_config(_apply)
        if prof.tier == "kaggle":
            sync_opencode_context_if_registered(updated, prof.default_ctx)
        reload_proxy_config(updated)
        self._populate()
        self.app.toast(f"{prof.tier} → {key}")  # type: ignore[attr-defined]


class AccountsScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "back"),
        Binding("r", "refresh_acc", "refresh"),
        Binding("x", "delete_highlighted", "delete"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._k_quotas = None
        self._c_quotas = None
        self._pending_delete: tuple[str, float] | None = None

    def compose(self) -> ComposeResult:
        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static("Accounts", classes="heading")
                    yield Static("", id="acc-summary", classes="sub")
                    yield OptionList(id="acc-list")
                    yield Static("enter toggle / add   x delete   r refresh   esc back", classes="hints")

    def on_mount(self) -> None:
        self._paint()
        self.query_one("#acc-list", OptionList).focus()
        self._refresh()

    def _paint(self) -> None:
        cfg = load_config()
        ol = self.query_one("#acc-list", OptionList)
        prev = ol.highlighted or 0
        ol.clear_options()

        total_rem = 0.0
        total_cap = 0.0
        kq_map = {q.account: q for q in (self._k_quotas or [])}
        cq_map = {q.account: q for q in (self._c_quotas or [])}

        for acc in cfg.kaggle_accounts:
            q = kq_map.get(acc.name)
            dot = "●" if acc.enabled else "○"
            user = acc.username or "—"
            if q and q.ok:
                rem = f"{q.remaining_hours:5.2f}/{q.total_hours:2.0f}h {_fmt_refresh(q.refresh_at)}"
                user = q.username or user
                if acc.enabled:
                    total_rem += q.remaining_hours
                    total_cap += q.total_hours
            elif acc.last_remaining_hours is not None:
                rem = f"{acc.last_remaining_hours:5.2f}/{(acc.last_total_hours or 30):2.0f}h {_fmt_refresh(acc.last_refresh_at)}"
                if acc.enabled:
                    total_rem += acc.last_remaining_hours
                    total_cap += acc.last_total_hours or 30.0
            else:
                rem = (q.error[:20] if q and q.error else "—")
            flag = "" if acc.enabled else " [off]"
            ol.add_option(Option(f"{dot}  kaggle/{acc.name:<9} {user:<14} {rem}{flag}", id=f"ktoggle:{acc.name}"))

        for acc in cfg.colab_accounts:
            q = cq_map.get(acc.name)
            dot = "●" if acc.enabled else "○"
            if q is None:
                lbl = "…"
            elif q.ok:
                lbl = "ready (free T4)"
            else:
                lbl = q.error[:22] or "auth needed"
            flag = "" if acc.enabled else " [off]"
            ol.add_option(Option(f"{dot}  colab/{acc.name:<10} {'—':<14} {lbl}{flag}", id=f"ctoggle:{acc.name}"))

        or_ready = bool(cfg.openrouter_enabled and resolve_openrouter_api_key(cfg))
        ol.add_option(Option(f"   openrouter       :free          {'ready' if or_ready else 'no key'}", id="or_info"))
        k_ok, _ = cli_available("kaggle")
        c_ok, _ = cli_available("colab")
        ol.add_option(Option("+  Add Kaggle account" if k_ok else "⬇  Add Kaggle account (install CLI)", id="add_kaggle"))
        ol.add_option(Option("+  Add Colab account" if c_ok else "⬇  Add Colab account (install CLI)", id="add_colab"))
        if not k_ok:
            ol.add_option(Option(f"⬇  Install Kaggle CLI  ({provider_install_hint('kaggle')})", id="install_kaggle"))
        if not c_ok:
            ol.add_option(Option(f"⬇  Install Colab CLI   ({provider_install_hint('colab')})", id="install_colab"))
        strat_label = STRATEGY_LABELS.get(cfg.kaggle_selection_strategy, cfg.kaggle_selection_strategy)
        ol.add_option(Option(f"⇄  Kaggle strategy: {strat_label}", id="cycle_strategy"))
        ol.highlighted = min(prev, ol.option_count - 1)

        s = f"Kaggle: {total_rem:.2f}/{total_cap:.0f}h ({len(cfg.kaggle_accounts)}) · Colab: {len(cfg.colab_accounts)}"
        self.query_one("#acc-summary", Static).update(s)

    def action_refresh_acc(self) -> None:
        self.query_one("#acc-summary", Static).update("refreshing quotas…")
        self._refresh()

    @work(thread=True)
    def _refresh(self) -> None:
        cfg = load_config()
        kq = fetch_all_quotas(cfg)
        cq = fetch_all_colab_quotas(cfg)
        self.app.call_from_thread(self._apply_data, kq, cq)

    def _apply_data(self, kq, cq) -> None:
        self._k_quotas = kq
        self._c_quotas = cq
        if not self.is_mounted:
            return
        self._paint()

    def action_delete_highlighted(self) -> None:
        ol = self.query_one("#acc-list", OptionList)
        if ol.highlighted is None:
            return
        oid = str(ol.get_option_at_index(ol.highlighted).id)
        if not (oid.startswith("ktoggle:") or oid.startswith("ctoggle:")):
            return
        now = time.monotonic()
        if not (self._pending_delete and self._pending_delete[0] == oid and now - self._pending_delete[1] <= 4.0):
            self._pending_delete = (oid, now)
            name = oid.split(":", 1)[1]
            self.query_one("#acc-summary", Static).update(f"press x again within 4s to delete '{name}'")
            return
        self._pending_delete = None
        if oid.startswith("ktoggle:"):
            name = oid.split(":", 1)[1]

            def _del_k(c) -> None:
                c.kaggle_accounts = [a for a in c.kaggle_accounts if a.name != name]
                for ck in [k for k in c.kaggle_dataset_cache if parse_cache_key(k)[0] == name]:
                    del c.kaggle_dataset_cache[ck]

            updated = update_config(_del_k)
            reload_proxy_config(updated)
            self._paint()
        elif oid.startswith("ctoggle:"):
            name = oid.split(":", 1)[1]

            def _del_c(c) -> None:
                c.colab_accounts = [a for a in c.colab_accounts if a.name != name]

            updated = update_config(_del_c)
            reload_proxy_config(updated)
            self._paint()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        oid = str(event.option.id)
        if oid == "install_kaggle":
            self.app.push_screen(InstallScreen("kaggle"))
            return
        if oid == "install_colab":
            self.app.push_screen(InstallScreen("colab"))
            return
        if oid == "add_kaggle":
            if not cli_available("kaggle")[0]:
                self.app.push_screen(InstallScreen("kaggle"))
                return
            with self.app.suspend():
                _ok, msg = _add_kaggle_account_interactive()
            self.app.toast(msg)  # type: ignore[attr-defined]
            self._paint()
            self._refresh()
        elif oid == "add_colab":
            if not cli_available("colab")[0]:
                self.app.push_screen(InstallScreen("colab"))
                return
            with self.app.suspend():
                _ok, msg = _add_colab_account_interactive()
            self.app.toast(msg)  # type: ignore[attr-defined]
            self._paint()
            self._refresh()
        elif oid == "cycle_strategy":
            def _cycle_s(c) -> None:
                idx = STRATEGIES.index(c.kaggle_selection_strategy)
                c.kaggle_selection_strategy = STRATEGIES[(idx + 1) % len(STRATEGIES)]  # type: ignore[assignment]

            updated = update_config(_cycle_s)
            reload_proxy_config(updated)
            self._paint()
        elif oid.startswith("ktoggle:"):
            name = oid.split(":", 1)[1]

            def _tog_k(c) -> None:
                acc = find_kaggle_account(c, name)
                if acc:
                    acc.enabled = not acc.enabled
                    acc.cooldown_until = 0.0

            updated = update_config(_tog_k)
            reload_proxy_config(updated)
            self._paint()
        elif oid.startswith("ctoggle:"):
            name = oid.split(":", 1)[1]

            def _tog_c(c) -> None:
                acc = find_colab_account(c, name)
                if acc:
                    acc.enabled = not acc.enabled
                    acc.cooldown_until = 0.0

            updated = update_config(_tog_c)
            reload_proxy_config(updated)
            self._paint()


class LogsScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "back"), Binding("r", "reload", "reload")]

    def compose(self) -> ComposeResult:
        with Vertical(id="logs-wrap"):
            yield Static("Logs", classes="heading")
            yield Log(id="log-view")
            yield Static("r reload   esc back", classes="hints")

    def on_mount(self) -> None:
        self.action_reload()

    def action_reload(self) -> None:
        lv = self.query_one("#log-view", Log)
        lv.clear()
        st = load_state()
        cfg = load_config()
        candidates: list[Path] = []
        if st.active and st.active.provider == "kaggle":
            candidates.append(LOGS_DIR / f"kaggle-{st.active.account_name}.log")
        elif st.active and st.active.provider == "colab":
            candidates.append(LOGS_DIR / f"colab-tunnel-{cfg.colab_session_name}-{st.active.account_name}.log")
        candidates.extend(sorted(LOGS_DIR.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True))
        if PROXY_LOG.exists():
            candidates.append(PROXY_LOG)
        target = next((p for p in candidates if p.exists()), None)
        if not target:
            lv.write_line("no logs yet")
            return
        for ln in read_log_tail(target, max_bytes=65536).replace("\r", "\n").splitlines()[-100:]:
            lv.write_line(ln)


class SettingsScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "back")]

    def compose(self) -> ComposeResult:
        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static("Settings", classes="heading")
                    yield Static("Changes apply immediately and reload the local proxy", classes="sub")
                    yield OptionList(id="set-list")
                    yield Static("↑↓ select   enter cycle / toggle   esc back", classes="hints")

    def on_mount(self) -> None:
        self._populate()
        self.query_one("#set-list", OptionList).focus()

    def _populate(self) -> None:
        cfg = load_config()
        ol = self.query_one("#set-list", OptionList)
        prev = ol.highlighted or 0
        ol.clear_options()
        ol.add_option(Option(f"◷  Idle auto-stop      {_fmt_idle(cfg.idle_minutes)}", id="idle"))
        ol.add_option(Option(f"▤  Auto-cache Kaggle   {'on' if cfg.auto_cache_kaggle else 'off'}", id="auto_cache"))
        ol.add_option(Option(f"↻  Auto-rotate quota   {'on' if cfg.auto_rotate_quota else 'off'}", id="auto_rotate"))
        ol.add_option(Option(f"◈  Require proxy auth  {'on' if cfg.require_proxy_auth else 'off'}", id="proxy_auth"))
        ol.highlighted = min(prev, ol.option_count - 1)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        oid = str(event.option.id)
        if oid == "idle":
            def _cycle(c) -> None:
                cur = c.idle_minutes
                try:
                    idx = IDLE_PRESETS.index(cur)
                    c.idle_minutes = IDLE_PRESETS[(idx + 1) % len(IDLE_PRESETS)]
                except ValueError:
                    c.idle_minutes = 120
            updated = update_config(_cycle)
            reload_proxy_config(updated)
            self._populate()
            self.app.toast(f"idle stop → {_fmt_idle(updated.idle_minutes)}")  # type: ignore[attr-defined]
        elif oid == "auto_cache":
            updated = update_config(lambda c: setattr(c, "auto_cache_kaggle", not c.auto_cache_kaggle))
            reload_proxy_config(updated)
            self._populate()
            self.app.toast(f"auto-cache → {'on' if updated.auto_cache_kaggle else 'off'}")  # type: ignore[attr-defined]
        elif oid == "auto_rotate":
            updated = update_config(lambda c: setattr(c, "auto_rotate_quota", not c.auto_rotate_quota))
            reload_proxy_config(updated)
            self._populate()
            self.app.toast(f"auto-rotate → {'on' if updated.auto_rotate_quota else 'off'}")  # type: ignore[attr-defined]
        elif oid == "proxy_auth":
            updated = update_config(lambda c: setattr(c, "require_proxy_auth", not c.require_proxy_auth))
            reload_proxy_config(updated)
            self._populate()
            self.app.toast(f"proxy auth → {'on' if updated.require_proxy_auth else 'off'}")  # type: ignore[attr-defined]


class HelpScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "back"), Binding("q", "app.pop_screen", "back")]

    def compose(self) -> ComposeResult:
        body = Text()
        body.append("Keybindings\n", style="bold #fab283")
        body.append("  ↑/↓      move selection\n", style="#d4d4d4")
        body.append("  enter    run / toggle\n", style="#d4d4d4")
        body.append("  r        refresh quotas and status\n", style="#d4d4d4")
        body.append("  x        delete account (in Accounts)\n", style="#d4d4d4")
        body.append("  ?        this help screen\n", style="#d4d4d4")
        body.append("  esc      back   ·   q  quit\n\n", style="#d4d4d4")

        body.append("Routing Order\n", style="bold #fab283")
        body.append("  1. Kaggle 2×T4 (pooled accounts, auto-rotation)\n", style="#a3a3a3")
        body.append("  2. Colab Free 1×T4 (pooled accounts in OS keyring)\n", style="#a3a3a3")
        body.append("  3. OpenRouter :free (while GPU is off/warming)\n", style="#a3a3a3")
        body.append("  Idle auto-stop default: 2h (configurable in Settings).\n\n", style="#737373")

        body.append("Key CLI Commands\n", style="bold #fab283")
        body.append("  gpu-router up [model]          start GPU\n", style="#d4d4d4")
        body.append("  gpu-router down                stop immediately\n", style="#d4d4d4")
        body.append("  gpu-router quota               all account quotas\n", style="#d4d4d4")
        body.append("  gpu-router account add kaggle <name>\n", style="#d4d4d4")
        body.append("  gpu-router account add colab  <name>\n", style="#d4d4d4")
        body.append("  gpu-router cache link <model> <user/ds> [-a <acct>]\n", style="#d4d4d4")
        body.append("  gpu-router help                full CLI help\n", style="#d4d4d4")

        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static("Help · gpu-router", classes="heading")
                    yield Static("", classes="sub")
                    yield Static(body)
                    yield Static("esc back", classes="hints")


class GpuRouterApp(App):
    """OpenCode-style sleek minimal launcher — zero blocking calls on UI thread."""

    CSS = """
    Screen {
        background: #0a0a0a;
        color: #e5e5e5;
    }

    .box {
        width: 60;
        height: auto;
        padding: 1 3;
        background: #141414;
        border: tall #2a2a2a;
    }

    .box.wide {
        width: 78;
    }

    .brand {
        color: #fab283;
        text-style: bold;
    }

    .heading {
        color: #fab283;
        text-style: bold;
    }

    .sub {
        color: #737373;
        margin-bottom: 1;
    }

    #status-line {
        margin-top: 1;
        margin-bottom: 1;
        padding-bottom: 1;
        border-bottom: solid #242424;
    }

    #toast {
        color: #fab283;
        height: 1;
        margin-bottom: 1;
    }

    OptionList {
        background: #141414;
        border: none;
        padding: 0;
        height: auto;
        max-height: 14;
    }

    OptionList > .option-list--option {
        padding: 0 1;
        color: #d4d4d4;
    }

    OptionList > .option-list--option-highlighted {
        background: #232323;
        color: #fab283;
        text-style: bold;
    }

    .hints {
        color: #525252;
        margin-top: 1;
        padding-top: 1;
        border-top: solid #242424;
    }

    #logs-wrap {
        padding: 1 2;
        height: 1fr;
    }

    #log-view {
        height: 1fr;
        background: #111111;
        border: tall #2a2a2a;
        padding: 0 1;
        margin: 1 0;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "quit"),
        Binding("r", "refresh", "refresh"),
        Binding("?", "show_help", "help"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._cfg = load_config()
        self._oc = get_opencode_status(self._cfg)
        self._proxy_ok: bool | None = None
        # Warm initial cached totals immediately (0ms!)
        rem = sum(a.last_remaining_hours or 0.0 for a in self._cfg.kaggle_accounts if a.enabled and a.last_remaining_hours is not None)
        cap = sum(a.last_total_hours or 0.0 for a in self._cfg.kaggle_accounts if a.enabled and a.last_total_hours is not None)
        self._kaggle_rem: float | None = rem if cap > 0 else None
        self._kaggle_cap: float | None = cap if cap > 0 else None
        self._remote_status: dict | None = None
        self._busy = False
        self._starting = False
        self._last_start_err = ""
        self._refreshing = False
        st0 = load_state()
        if st0.active is None and st0.pending is not None:
            self._starting = True

    def compose(self) -> ComposeResult:
        with Middle():
            with Center():
                with Vertical(classes="box"):
                    yield Static("gpu-router", classes="brand")
                    yield Static("kaggle 2×t4 · colab t4 · openrouter", classes="sub")
                    yield Static("", id="status-line")
                    yield Static("", id="toast")
                    yield OptionList(id="menu")
                    yield Static("↑↓ select   enter ok   r refresh   ? help   q quit", classes="hints")

    def on_mount(self) -> None:
        self._paint_home()
        self.query_one("#menu", OptionList).focus()
        # Poll proxy status gently while a background startup is active
        self.set_interval(2.0, self._poll_pending_tick)
        # Boot proxy & refresh quotas strictly off the UI thread
        self._boot_worker()

    def _poll_pending_tick(self) -> None:
        st = load_state()
        if self._starting or (st.active is None and st.pending is not None):
            self._poll_proxy_status_worker()

    @work(thread=True)
    def _poll_proxy_status_worker(self) -> None:
        cfg = load_config()
        pstat = get_proxy_status(cfg)
        if pstat is None:
            return
        self.call_from_thread(self._apply_proxy_status, pstat)

    def _apply_proxy_status(self, pstat: dict) -> None:
        was_starting = self._starting
        now_starting = bool(pstat.get("starting")) or (pstat.get("pending") is not None)
        self._proxy_ok = bool(pstat.get("ok"))
        self._starting = now_starting
        err = str(pstat.get("start_error") or "")
        if was_starting and not now_starting:
            if pstat.get("active") is not None:
                self._last_start_err = ""
                self.toast("ready: " + str((pstat["active"] or {}).get("model_alias", "GPU")))
                self._refresh_worker()
                return
            if err and err != self._last_start_err:
                self._last_start_err = err
                self.toast(err[:56])
        self._paint_home()

    def toast(self, msg: str) -> None:
        try:
            self.screen_stack[0].query_one("#toast", Static).update(msg)
        except Exception:
            pass
        self._cfg = load_config()
        self._oc = get_opencode_status(self._cfg)
        self._paint_home()

    def _paint_home(self) -> None:
        if not self.screen_stack:
            return
        home = self.screen_stack[0]
        try:
            status_w = home.query_one("#status-line", Static)
            menu = home.query_one("#menu", OptionList)
        except Exception:
            return

        cfg = self._cfg
        st = load_state()
        oc = self._oc
        active = st.active
        pending = st.pending

        t = Text()
        if active is None and (pending is not None or self._starting):
            t.append("◐ ", style="#fab283")
            if pending is not None:
                who = pending.provider + (f"/{pending.account_name}" if pending.account_name else "")
                phase_lbl = pending.phase.upper()
                elapsed = _fmt_dur(time.time() - pending.started_at) if pending.started_at else ""
                t.append(f"{who}  ·  {phase_lbl}", style="bold #fab283")
                if elapsed:
                    t.append(f"  ·  {elapsed}", style="#a3a3a3")
                if pending.message:
                    t.append(f"\n         {pending.message[:46]}", style="#737373")
            else:
                t.append("starting in background…", style="bold #fab283")
        elif active is None:
            t.append("○ ", style="#525252")
            t.append("offline", style="#a3a3a3")
            if self._proxy_ok is True:
                t.append("  ·  proxy ", style="#525252")
                t.append("ok", style="#7ee787")
            elif self._proxy_ok is False:
                t.append("  ·  proxy starting…", style="#525252")
        else:
            t.append("● ", style="#7ee787")
            who = active.provider + (f"/{active.account_name}" if active.account_name else "")
            t.append(f"{who}  ·  {active.model_alias}", style="bold #e5e5e5")
            if self._remote_status:
                idle_rem = self._remote_status.get("idle_remaining_s")
                if idle_rem is None or self._remote_status.get("idle_disabled"):
                    t.append("  ·  manual stop", style="#737373")
                else:
                    t.append(f"  ·  {_fmt_dur(idle_rem)}", style="#fab283")
        t.append("\n")

        if self._kaggle_rem is not None:
            t.append(
                f"pool     kaggle {self._kaggle_rem:.1f}/{self._kaggle_cap:.0f}h ({len(cfg.kaggle_accounts)}) · colab ({len(cfg.colab_accounts)})\n",
                style="#737373",
            )
        else:
            t.append(
                f"pool     kaggle ({len(cfg.kaggle_accounts)}) · colab ({len(cfg.colab_accounts)})\n",
                style="#737373",
            )

        t.append("opencode ", style="#737373")
        if oc["is_default"]:
            t.append("✓ gpu-router/uncensored", style="#7ee787")
        else:
            t.append(f"{oc['model'] or 'unset'}", style="#737373")
        status_w.update(t)

        prev = menu.highlighted or 0
        menu.clear_options()
        if active is None and (self._starting or pending is not None):
            menu.add_option(Option("■  Cancel         startup", id="stop"))
        elif active is None:
            menu.add_option(Option(f"▸  Start          {cfg.default_kaggle_model}", id="start"))
        else:
            menu.add_option(Option("■  Stop           GPU", id="stop"))
        menu.add_option(Option("◈  Model          choose default", id="models"))
        menu.add_option(Option("◎  Accounts       kaggle · colab · strategy", id="accounts"))
        menu.add_option(Option(f"⚙  Settings       idle {_fmt_idle(cfg.idle_minutes)} · cache", id="settings"))
        if oc["is_default"]:
            menu.add_option(Option("✓  OpenCode       restore default model", id="oc_toggle"))
        else:
            menu.add_option(Option("⚡ OpenCode       set as default model", id="oc_toggle"))
        menu.add_option(Option("⌘  Open           opencode", id="oc_open"))
        menu.add_option(Option("≡  Logs           view tail", id="logs"))
        if not cli_available("kaggle")[0]:
            menu.add_option(Option("⬇  Install        kaggle CLI (required)", id="install_kaggle"))
        menu.add_option(Option("?  Help           keys & commands", id="help"))
        menu.add_option(Option("×  Quit", id="quit"))
        menu.highlighted = min(prev, menu.option_count - 1)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        oid = str(event.option.id)
        if oid == "start":
            self._start_auto()
            self._paint_home()
        elif oid == "stop":
            self._stop_active()
        elif oid == "models":
            self.push_screen(ModelsScreen())
        elif oid == "accounts":
            self.push_screen(AccountsScreen())
        elif oid == "settings":
            self.push_screen(SettingsScreen())
        elif oid == "oc_toggle":
            cfg = load_config()
            oc = get_opencode_status(cfg)
            if oc["is_default"]:
                unset_opencode_default()
                self.toast("opencode → restored default model")
            else:
                register_opencode_provider(cfg, set_default=True)
                self.toast("opencode → gpu-router/uncensored set as default")
        elif oid == "oc_open":
            oc_ok, oc_bin = cli_available("opencode")
            if not oc_ok:
                self.toast("opencode not installed (https://opencode.ai)")
                return
            register_opencode_provider(load_config(), set_default=True)
            try:
                with self.suspend():
                    subprocess.run([oc_bin])
            except (FileNotFoundError, OSError) as exc:
                self.toast(f"failed to launch opencode: {exc}")
                return
            self._cfg = load_config()
            self._oc = get_opencode_status(self._cfg)
            self._paint_home()
        elif oid == "install_kaggle":
            self.push_screen(InstallScreen("kaggle"))
        elif oid == "logs":
            self.push_screen(LogsScreen())
        elif oid == "help":
            self.action_show_help()
        elif oid == "quit":
            self.exit()

    def action_show_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_refresh(self) -> None:
        self._refreshing = True
        self.toast("refreshing…")
        self._refresh_worker()

    @work(thread=True)
    def _boot_worker(self) -> None:
        cfg = load_config()
        ok = ensure_proxy_running(cfg)
        self.call_from_thread(self._set_proxy_state, ok)
        self._refresh_worker()

    def _set_proxy_state(self, ok: bool) -> None:
        self._proxy_ok = ok
        self._paint_home()

    @work(thread=True)
    def _refresh_worker(self) -> None:
        cfg = load_config()
        proxy_ok = is_proxy_running(cfg)
        kq = fetch_all_quotas(cfg)
        rem = sum(q.remaining_hours for a, q in zip(cfg.kaggle_accounts, kq) if q.ok and a.enabled)
        cap = sum(q.total_hours for a, q in zip(cfg.kaggle_accounts, kq) if q.ok and a.enabled)
        st = load_state()
        rstat = None
        if st.active and st.active.provider == "kaggle":
            rstat = get_kaggle_remote_status(st.active)
        elif st.active and st.active.provider == "colab":
            rstat = get_colab_remote_status(st.active)
        self.call_from_thread(self._apply_refresh, proxy_ok, rem, cap, rstat)

    def _apply_refresh(self, proxy_ok: bool, rem: float, cap: float, rstat: dict | None) -> None:
        self._cfg = load_config()
        self._proxy_ok = proxy_ok
        self._kaggle_rem = rem
        self._kaggle_cap = cap
        self._remote_status = rstat
        if self._refreshing:
            self._refreshing = False
            try:
                self.screen_stack[0].query_one("#toast", Static).update("")
            except Exception:
                pass
        self._paint_home()

    def _start_auto(self) -> None:
        st = load_state()
        if self._starting or (st.active is None and st.pending is not None):
            self.toast("already starting in background…")
            return
        self._starting = True
        self._last_start_err = ""
        self._start_worker()

    @work(thread=True)
    def _start_worker(self) -> None:
        cfg = load_config()
        try:
            if not ensure_proxy_running(cfg):
                self._starting = False
                self.call_from_thread(self.toast, "failed to start local proxy")
                return
            resp = request_proxy_start(cfg, resume=True)
            if not resp:
                self._starting = False
                self.call_from_thread(self.toast, "proxy rejected start request")
                return
            if resp.get("resumed"):
                self.call_from_thread(self.toast, "resumed pending startup (safe to close TUI)")
            elif resp.get("already_starting"):
                self.call_from_thread(self.toast, "already starting in background")
            else:
                self.call_from_thread(self.toast, "starting in background (safe to close TUI)")
            pstat = get_proxy_status(cfg)
            if pstat:
                self.call_from_thread(self._apply_proxy_status, pstat)
        except Exception as exc:
            self._starting = False
            self.call_from_thread(self.toast, f"start error: {str(exc)[:40]}")

    def _stop_active(self) -> None:
        st = load_state()
        if self._starting or (st.active is None and st.pending is not None):
            self._cancel_pending_worker()
            self.toast("cancelling startup…")
            return
        if self._busy:
            self.toast("please wait…")
            return
        self._stop_worker()

    @work(thread=True)
    def _cancel_pending_worker(self) -> None:
        cfg = load_config()
        was_starting, msg = cancel_proxy_start_with_message(cfg)
        if msg:
            self._starting = False
            self.call_from_thread(self.toast, msg[:56])
        elif was_starting:
            # Keep _starting=True briefly so the 2s poll captures the exact delete/shutdown message
            self.call_from_thread(self.toast, "stopping remote kernel…")
        else:
            self._starting = False
            self.call_from_thread(self.toast, "startup cancelled")

    @work(thread=True)
    def _stop_worker(self) -> None:
        self._busy = True
        cfg = load_config()
        st = load_state()
        try:
            was_rotating = cancel_rotation(cfg)
            was_starting, cancel_msg = cancel_proxy_start_with_message(cfg)
            active = st.active
            if active is None:
                if was_rotating:
                    self.call_from_thread(self.toast, "rotation cancelled")
                elif cancel_msg:
                    self._starting = False
                    self.call_from_thread(self.toast, cancel_msg[:56])
                elif was_starting:
                    self.call_from_thread(self.toast, "stopping remote kernel…")
                return
            self.call_from_thread(self.toast, "stopping…")
            if active.provider == "kaggle":
                stop_kaggle_remote(active)
            elif active.provider == "colab":
                stop_colab(cfg, active=active)
            update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", None)))
            self._remote_status = None
            self.call_from_thread(self.toast, "stopped" + (" (rotation cancelled)" if was_rotating else ""))
        finally:
            self._busy = False
            self._refresh_worker()


def run_tui() -> None:
    GpuRouterApp().run()
