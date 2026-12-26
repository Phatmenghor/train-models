"""Native playback check against the latest finished movie. Never writes corrections."""
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from desktop.app import MainWindow, configure
from desktop.review import Review

app = QApplication([])
configure(app)
window = MainWindow()
window.showMaximized()
window.set_refresh_interval(5000)
window.set_auto_refresh(True)
out = Path("reports/recovery")
QTest.qWait(4200)
window.dashboard.btn_review_results.click()
QTest.qWait(1800)
dialog = window.findChild(Review)
for _ in range(100):
    if dialog and dialog.rows:
        break
    QTest.qWait(100)
assert dialog and dialog.isVisible() and dialog.rows, (dialog, dialog.note.text() if dialog else None)
dialog.audio.setMuted(True)
dialog.lines.setCurrentRow(1)
dialog.search.setText(dialog.rows[1]["zh"])
assert not dialog.lines.item(1).isHidden()
dialog.search.clear()
result = []
for i in range(dialog.sources.count()):
    dialog.sources.setCurrentIndex(i)
    QTest.qWait(1200)
    dialog.lines.setCurrentRow(2)
    dialog.lines.setCurrentRow(1)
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
    if i < 2:
        assert dialog.video.pixmap() and not dialog.video.pixmap().isNull()
    if i == 0:
        dialog.grab().save(str(out / f"review-{dialog.job['id']}.png"))
    (out / f"playback-{dialog.job['id']}.json").write_text(json.dumps(result, indent=2))
dialog.close()
QTest.qWait(500)
window.close()
assert all(r["end"] > r["start"] and r["has_audio"] and not r["error"] for r in result)
