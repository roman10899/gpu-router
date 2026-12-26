"""OpenCode-inspired, zero-lag minimal TUI for gpu-router.

Performance guarantee:
- ZERO synchronous HTTP or subprocess calls on the main UI thread.
- First frame renders immediately from cached config/state (<10ms).
- All proxy probes, quota fetches, and remote telemetry run in background threads.
"""

from __future__ import annotations

import subprocess
import time

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Middle, Vertical
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from gpubindr.backends.colab_backend import get_colab_remote_status, stop_colab
from gpubindr.backends.kaggle_backend import (
    fetch_all_quotas,
    get_kaggle_remote_status,
    stop_kaggle_remote,
)
from gpubindr.config import load_config, load_pending_upgrade, load_state, update_state
from gpubindr.opencode import (
    get_opencode_status,
    register_opencode_provider,
    unset_opencode_default,
)
from gpubindr.platform_utils import cli_available
from gpubindr.proxy_client import (
    cancel_proxy_start_with_message,
    cancel_rotation,
    ensure_proxy_running,
    get_proxy_status,
    is_proxy_running,
    request_proxy_start,
)
from gpubindr.tui_screens import (  # noqa: F401
    AccountsScreen,
    HelpScreen,
    InstallScreen,
    LogsScreen,
    ModelsScreen,
    SettingsScreen,
    _fmt_dur,
    _fmt_idle,
)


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
                    yield Static("gpubindr", classes="brand")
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
        pending_up = load_pending_upgrade()
        if pending_up is not None:
            t.append(
                f"\nqueued   kaggle/{pending_up.account_name} · {pending_up.model_key} [{pending_up.phase.upper()}]",
                style="#fab283",
            )
        status_w.update(t)

        prev = menu.highlighted or 0
        menu.clear_options()
        if active is None and (self._starting or pending is not None):
            menu.add_option(Option("■  Cancel         startup", id="stop"))
        elif active is None:
            menu.add_option(Option(f"▸  Start          {cfg.default_kaggle_model}", id="start"))
            if cfg.colab_accounts and cli_available("colab")[0]:
                menu.add_option(Option(f"▸  Start Colab    {cfg.default_colab_model}", id="start_colab"))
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
        elif oid == "start_colab":
            self._start_colab_only()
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
        rem = sum(q.remaining_hours for a, q in zip(cfg.kaggle_accounts, kq, strict=False) if q.ok and a.enabled)
        cap = sum(q.total_hours for a, q in zip(cfg.kaggle_accounts, kq, strict=False) if q.ok and a.enabled)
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
        self._start_worker(provider="auto", resume=True)

    def _start_colab_only(self) -> None:
        st = load_state()
        if self._starting or (st.active is None and st.pending is not None):
            self.toast("already starting in background…")
            return
        self._starting = True
        self._last_start_err = ""
        self._start_worker(provider="colab", resume=False)

    @work(thread=True)
    def _start_worker(self, provider: str = "auto", resume: bool = True) -> None:
        cfg = load_config()
        try:
            if not ensure_proxy_running(cfg):
                self._starting = False
                self.call_from_thread(self.toast, "failed to start local proxy")
                return
            resp = request_proxy_start(cfg, provider=provider, resume=resume)
            if not resp:
                self._starting = False
                self.call_from_thread(self.toast, "proxy rejected start request")
                return
            if resp.get("resumed"):
                self.call_from_thread(self.toast, "resumed pending startup (safe to close TUI)")
            elif resp.get("already_starting"):
                self.call_from_thread(self.toast, "already starting in background")
            elif provider == "colab":
                self.call_from_thread(self.toast, "starting Colab only (no Kaggle queue)")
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
