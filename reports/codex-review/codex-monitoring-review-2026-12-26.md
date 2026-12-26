## Read-only review

**Found three high-priority functional bugs, two monitoring issues, and several smaller UI defects.** No files were modified. This was a static code review.

### 1. Windows console popups

**No confirmed remaining console popup vector** in the five reviewed files.

- `desktop/proc.py:15–29, 54–55, 81–82` — Correctly applies `CREATE_NO_WINDOW` and `SW_HIDE` on Windows.
- `desktop/docker_ctrl.py:108, 128, 494–497` — CLI commands use hidden helpers. Docker Desktop launches directly with `CREATE_NO_WINDOW`.
- `desktop/launcher.py:106–109` — Autostart uses `pythonw.exe` and `.pyw`.
- `desktop/pages.py:42–58` — Fallback subprocess implementation also suppresses Windows consoles.

No `QProcess`, `cmd.exe`, PowerShell invocation, or `shell=True` found.

### 2. Continuous monitoring

| Severity | Finding | Location |
|---|---|---|
| Medium | **Unbounded memory growth.** `_live_log_seen` retains every unique log line until manually cleared. | `desktop/pages.py:248, 893–904` |
| Medium | **Overlapping log requests.** `_logs_refreshing` resets independently of the asynchronous API requests, allowing another refresh before completion. | `desktop/pages.py:906–951` |
| Medium | Dashboard refreshes twice at startup. Construction activates Dashboard, then the launcher explicitly selects it again, potentially issuing ten initial requests. | `desktop/app.py:76, 248, 272` · `desktop/launcher.py:760–763` · `desktop/pages.py:105–109, 1012–1042, 2066` |
| Medium | Training monitor independently polls every two seconds without an in-flight guard. Selection changes can trigger additional requests. | `desktop/pages.py:1494–1496, 1524–1537, 1597–1601` |
| Low | Any successful API request updates the freshness indicator, potentially masking failed Dashboard telemetry. | `desktop/app.py:370–386` |

**Working correctly:** The main five-second timer is created once, Dashboard telemetry has a pending-request guard, Docker polling is throttled to 15 seconds, and completed background signal objects are released.

References: `desktop/app.py:71–78, 395–401, 469`; `desktop/pages.py:514–516, 534–535, 592–604`.

### 3. Concrete UI and functional bugs

| Severity | Bug | Location |
|---|---|---|
| **High** | Docker Start, Stop, Restart, CPU/GPU mode, Verify GPU and Open Desktop look up nonexistent controller functions. The controller exposes `compose_action()` and `start_docker_desktop()` instead. | `desktop/pages.py:375–381, 660–678` · `desktop/docker_ctrl.py:475, 562–607` |
| **High** | Test Runner looks for nonexistent `run_tests()`, then passes unsupported `text`, `encoding`, and `errors` arguments to `popen_hidden()`. Running tests raises `TypeError`. | `desktop/pages.py:817–837` · `desktop/proc.py:58–65` · `desktop/docker_ctrl.py:838–842` |
| **High** | Setup uses `progress_cb` while the controller expects `on_step`, losing live progress. Verify All falls back to placeholder checks. Retry Failed reruns the complete setup. | `desktop/pages.py:718–747` · `desktop/docker_ctrl.py:610–617, 817–820` |
| Medium | Docker container logs never load because the UI searches for missing log functions. The controller implements `compose_action("logs")`. | `desktop/pages.py:929–951` · `desktop/docker_ctrl.py:582–583` |
| Medium | Docker Service and Health columns remain blank because the parser discards those fields. | `desktop/pages.py:635–643` · `desktop/docker_ctrl.py:186–194` |
| Medium | Setup elapsed times remain blank (`elapsed` versus `elapsed_s`), and completion shows Done even when steps failed. | `desktop/pages.py:698–710, 765–774` · `desktop/docker_ctrl.py:638–644` |
| Low | Exiting F11 fullscreen loses the previous maximized state because it calls `showNormal()`. | `desktop/app.py:329–333` |
| Low | Sidebar visibility resets after language/settings changes because the entire sidebar is rebuilt. | `desktop/app.py:184–187, 325–327, 419–426` |

### Maximized Dashboard and sidebar

- **Maximized startup:** Correct through `desktop/launcher.py:768`. The alternate entry point at `desktop/app.py:487–490` can restore a normal-sized window.
- **Sidebar toggle:** Correct during ordinary visible-window operation at `desktop/app.py:325–327`.
- **Layout:** No definite maximized-layout defect established through static inspection. Visual clipping would require runtime verification.

**Recommended priority:** Fix the Docker controller integration, Test Runner argument mismatch, and Setup integration first. Then address unbounded log retention and overlapping refresh requests.