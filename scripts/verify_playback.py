"""Native playback check against a completed movie. Never writes corrections."""
import argparse
import json
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from desktop.app import MainWindow, configure
from desktop.client import Api
from desktop.docker_ctrl import configured_api_url, local_data_root, project_setting
from desktop.review import Review

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--job-id", help="Completed job to open. Defaults to the latest dashboard result.")
parser.add_argument("--out", type=Path, default=local_data_root() / "reports" / "desktop")
args = parser.parse_args()
os.environ["SHADOW_NO_CLOSE_PROMPT"] = "1"
app = QApplication([])
configure(app)
window = MainWindow(Api(configured_api_url(), project_setting("SHADOW_API_TOKEN")))
window.showMaximized()
window.set_refresh_interval(5000)
window.set_auto_refresh(True)
out = args.out
out.mkdir(parents=True, exist_ok=True)
QTest.qWait(4200)
if args.job_id:
    job = window.api.request("GET", f"/jobs/{args.job_id}")
    assert job["type"] == "movie" and job["status"] == "completed", job["status"]
    window.dashboard.open_result_review(job)
else:
    window.dashboard.btn_review_results.click()
QTest.qWait(1800)
dialog = window.findChild(Review)
for _ in range(100):
    if dialog and dialog.rows:
        break
    QTest.qWait(100)
assert dialog and dialog.isVisible() and dialog.rows, (dialog, dialog.note.text() if dialog else None)
dialog.audio.setMuted(True)
line = min(1, len(dialog.rows) - 1)
dialog.lines.setCurrentRow(line)
dialog.search.setText(dialog.rows[line]["zh"])
assert not dialog.lines.item(line).isHidden()
dialog.search.clear()
result = []
assert dialog.sources.count() > 0
for i in range(dialog.sources.count()):
    dialog.sources.setCurrentIndex(i)
    QTest.qWait(1200)
    dialog.seek_line(line)
    if dialog.player.duration() - dialog.player.position() < 1000:
        dialog.player.setPosition(0)
    QTest.qWait(600)
    start = dialog.player.position()
    QTest.mouseClick(dialog.play, Qt.LeftButton)
    QTest.qWait(2300)
    end = dialog.player.position()
    result.append({"track":dialog.sources.itemText(i), "start":start, "end":end,
                   "has_audio":dialog.player.hasAudio(), "has_video":dialog.player.hasVideo(),
                   "error":dialog.player.errorString()})
    if dialog.player.isPlaying():
        dialog.player.pause()
    if dialog.sources.currentData().suffix.lower() in {".mp4", ".mkv", ".mov", ".webm"}:
        assert dialog.player.hasVideo()
        assert dialog.video.pixmap() and not dialog.video.pixmap().isNull()
    if i == 0:
        dialog.grab().save(str(out / f"review-{dialog.job['id']}.png"))
(out / f"playback-{dialog.job['id']}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
dialog.close()
QTest.qWait(500)
window.close()
assert all(r["end"] > r["start"] and r["has_audio"] and not r["error"] for r in result)
