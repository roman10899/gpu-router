"""Secondary screens and interactive account helpers for the gpu-router TUI."""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Center, Middle, Vertical
from textual.screen import Screen
from textual.widgets import Log, OptionList, Static
from textual.widgets.option_list import Option

from gpubindr.backends.colab_backend import fetch_all_colab_quotas, login_colab_account
from gpubindr.backends.kaggle_backend import (
    fetch_account_quota,
    fetch_all_quotas,
    get_account_username,
    read_log_tail,
)
from gpubindr.catalog import MODELS, get_model
from gpubindr.config import (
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
    validate_account_name,
)
from gpubindr.opencode import sync_opencode_context_if_registered
from gpubindr.platform_utils import (
    PROVIDER_PACKAGES,
    cli_available,
    install_provider_cli,
    provider_install_hint,
    safe_chmod,
)
from gpubindr.proxy_client import PROXY_LOG, reload_proxy_config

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
            candidates.append(LOGS_DIR / f"colab-provision-{st.active.account_name}.log")
            candidates.append(LOGS_DIR / f"colab-tunnel-{cfg.colab_session_name}-{st.active.account_name}.log")
        elif st.pending and st.pending.provider == "colab":
            candidates.append(LOGS_DIR / f"colab-provision-{st.pending.account_name}.log")
        elif st.pending and st.pending.provider == "kaggle":
            candidates.append(LOGS_DIR / f"kaggle-{st.pending.account_name}.log")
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
        ol.add_option(Option(f"⇄  Colab queue bridge  {'on' if cfg.bridge_colab_on_queue else 'off'} [exp]", id="bridge"))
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
        elif oid == "bridge":
            updated = update_config(lambda c: setattr(c, "bridge_colab_on_queue", not c.bridge_colab_on_queue))
            reload_proxy_config(updated)
            self._populate()
            self.app.toast(f"colab bridge → {'on' if updated.bridge_colab_on_queue else 'off'}")  # type: ignore[attr-defined]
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
        body.append("  gpubindr up [model]          start GPU\n", style="#d4d4d4")
        body.append("  gpubindr down                stop immediately\n", style="#d4d4d4")
        body.append("  gpubindr quota               all account quotas\n", style="#d4d4d4")
        body.append("  gpubindr account add kaggle <name>\n", style="#d4d4d4")
        body.append("  gpubindr account add colab  <name>\n", style="#d4d4d4")
        body.append("  gpubindr cache link <model> <user/ds> [-a <acct>]\n", style="#d4d4d4")
        body.append("  gpubindr help                full CLI help\n", style="#d4d4d4")

        with Middle():
            with Center():
                with Vertical(classes="box wide"):
                    yield Static("Help · gpubindr", classes="heading")
                    yield Static("", classes="sub")
                    yield Static(body)
                    yield Static("esc back", classes="hints")
