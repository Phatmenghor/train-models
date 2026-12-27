from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6.QtMultimedia")

from desktop.app import MainWindow  # noqa: E402


@pytest.mark.parametrize("method", ["tick", "refresh_now"])
def test_an_open_window_refreshes_even_when_the_main_screen_queues_many_requests(method):
    api = SimpleNamespace(pending=0)
    refreshed = []
    dashboard = SimpleNamespace(is_refreshing=lambda: False, refresh=lambda: setattr(api, "pending", 8))
    page = SimpleNamespace(live=True, is_refreshing=lambda: False, refresh=lambda: refreshed.append(True))
    window = SimpleNamespace(api=api, dashboard=dashboard, _check_stale=lambda: None, _auto_refresh=True,
                             _refresh_ms=5000, _tool_dialogs={"x": SimpleNamespace(isVisible=lambda: True, page=page)})
    getattr(MainWindow, method)(window)
    assert refreshed == [True]
