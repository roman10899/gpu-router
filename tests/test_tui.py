"""TUI navigation, zero-lag rendering, InstallScreen, and pending startup display tests."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

from gpubindr.config import PendingStart, RouterConfig, load_state, save_state, update_state
from gpubindr.tui import (
    AccountsScreen,
    GpuRouterApp,
    InstallScreen,
    LogsScreen,
    ModelsScreen,
    SettingsScreen,
)


def _tui_mocks():
    return (
        patch("gpubindr.tui.ensure_proxy_running", return_value=True),
        patch("gpubindr.tui.is_proxy_running", return_value=True),
        patch("gpubindr.tui.fetch_all_quotas", return_value=[]),
        patch("gpubindr.tui.get_proxy_status", return_value={"ok": True, "starting": False, "pending": None}),
        patch("gpubindr.tui_screens.fetch_all_quotas", return_value=[]),
        patch("gpubindr.tui_screens.fetch_all_colab_quotas", return_value=[]),
    )


def test_tui_speed_and_screens() -> None:
    async def run() -> None:
        app = GpuRouterApp()
        t0 = time.perf_counter()
        m1, m2, m3, m4, m5, m6 = _tui_mocks()
        with m1, m2, m3, m4, m5, m6:
            async with app.run_test(size=(100, 30)) as pilot:
                first_frame_ms = (time.perf_counter() - t0) * 1000
                assert first_frame_ms < 2000
                menu = app.query_one("#menu")
                ids = [str(menu.get_option_at_index(i).id) for i in range(menu.option_count)]
                for oid, cls in [
                    ("models", ModelsScreen),
                    ("accounts", AccountsScreen),
                    ("settings", SettingsScreen),
                    ("logs", LogsScreen),
                ]:
                    menu.highlighted = ids.index(oid)
                    await pilot.press("enter")
                    await pilot.pause(0.05)
                    assert isinstance(app.screen, cls)
                    await pilot.press("escape")
                    await pilot.pause(0.05)
                await pilot.press("q")
                assert RouterConfig().idle_minutes == 120

    asyncio.run(run())


def test_tui_missing_cli_install_screen() -> None:
    async def run() -> None:
        app = GpuRouterApp()
        m1, m2, m3, m4, m5, m6 = _tui_mocks()
        with (
            m1, m2, m3, m4, m5, m6,
            patch("gpubindr.tui.cli_available", return_value=(False, "__nonexistent__")),
            patch("gpubindr.tui_screens.cli_available", return_value=(False, "__nonexistent__")),
            patch("gpubindr.tui.register_opencode_provider") as m_reg,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause(0.05)
                menu = app.query_one("#menu")
                ids = [str(menu.get_option_at_index(i).id) for i in range(menu.option_count)]
                assert "install_kaggle" in ids

                menu.highlighted = ids.index("oc_open")
                await pilot.press("enter")
                await pilot.pause(0.05)
                m_reg.assert_not_called()

                menu.highlighted = ids.index("install_kaggle")
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, InstallScreen)
                await pilot.press("escape")
                await pilot.pause(0.05)

                app.push_screen(AccountsScreen())
                await pilot.pause(0.05)
                acc_list = app.screen.query_one("#acc-list")
                acc_ids = [str(acc_list.get_option_at_index(i).id) for i in range(acc_list.option_count)]
                assert "install_kaggle" in acc_ids and "install_colab" in acc_ids
                acc_list.highlighted = acc_ids.index("add_kaggle")
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, InstallScreen)
                with patch("gpubindr.tui_screens.install_provider_cli", return_value=(True, "Installed Kaggle CLI")) as m_inst:
                    await pilot.press("enter")
                    await pilot.pause(0.1)
                    m_inst.assert_called_once_with("kaggle")
                    assert isinstance(app.screen, AccountsScreen)

    asyncio.run(run())


def test_tui_shows_pending_queued_state() -> None:
    from gpubindr.config import PendingKaggleUpgrade, clear_pending_upgrade, save_pending_upgrade

    orig = load_state()
    pending = PendingStart(
        provider="kaggle",
        account_name="k1",
        username="u1",
        kernel_id="u1/gpu-router-2t4",
        model_key="qwen3-coder-30b",
        ctx=98304,
        started_at=time.time() - 45,
        phase="queued",
        message="Waiting in Kaggle GPU queue (QUEUED)...",
    )
    update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", pending)))
    try:
        async def run() -> None:
            app = GpuRouterApp()
            m1, m2, m3, _m4, m5, m6 = _tui_mocks()
            with (
                m1, m2, m3, m5, m6,
                patch("gpubindr.tui.get_proxy_status", return_value={"ok": True, "starting": True, "pending": pending.model_dump()}),
            ):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.05)
                    status_txt = str(app.query_one("#status-line").render())
                    assert "QUEUED" in status_txt and "kaggle/k1" in status_txt
                    assert str(app.query_one("#menu").get_option_at_index(0).id) == "stop"

        asyncio.run(run())

        # Also verify pending_upgrade (Colab queue bridge) displays on home screen
        save_pending_upgrade(
            PendingKaggleUpgrade(
                account_name="k1",
                username="u1",
                kernel_id="u1/gpu-router-2t4",
                model_key="qwen4-35b",
                ctx=32768,
                queued_at=time.time() - 30,
                phase="running",
            )
        )
        update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", None)))

        async def run_bridge() -> None:
            app = GpuRouterApp()
            m1, m2, m3, m4, m5, m6 = _tui_mocks()
            with m1, m2, m3, m4, m5, m6:
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.05)
                    status_txt = str(app.query_one("#status-line").render())
                    assert "queued" in status_txt and "qwen4-35b" in status_txt and "RUNNING" in status_txt

        asyncio.run(run_bridge())
    finally:
        clear_pending_upgrade()
        save_state(orig)


def test_tui_start_colab_only_button() -> None:
    from gpubindr.config import ColabAccount, load_config, update_config

    orig_cfg = load_config()
    orig_state = load_state()
    acc = ColabAccount(name="gc1", session_config="/tmp/gc1.json", keyring_account="gc1")
    update_config(lambda c: setattr(c, "colab_accounts", [acc]))
    update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", None)))
    try:
        async def run() -> None:
            app = GpuRouterApp()
            m1, m2, m3, m4, m5, m6 = _tui_mocks()
            with (
                m1, m2, m3, m4, m5, m6,
                patch("gpubindr.tui.cli_available", return_value=(True, "colab")),
                patch("gpubindr.tui.request_proxy_start", return_value={"ok": True, "launched": True}) as m_req,
            ):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.05)
                    menu = app.query_one("#menu")
                    ids = [str(menu.get_option_at_index(i).id) for i in range(menu.option_count)]
                    assert "start_colab" in ids
                    menu.highlighted = ids.index("start_colab")
                    await pilot.press("enter")
                    await pilot.pause(0.15)
                    m_req.assert_called_once()
                    _, kw = m_req.call_args
                    assert kw.get("provider") == "colab" and kw.get("resume") is False

        asyncio.run(run())
    finally:
        save_state(orig_state)
        update_config(lambda c: setattr(c, "colab_accounts", orig_cfg.colab_accounts))
