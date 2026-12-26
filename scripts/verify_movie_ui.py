"""Exercise the real Windows Movie form for an explicit authorized local fixture."""
import json
import sys
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from desktop.app import configure, MainWindow

app = QApplication([])
configure(app)
window = MainWindow()
window.showMaximized()
window.set_refresh_interval(5000)
window.set_auto_refresh(True)
QTest.qWait(1700)
movie = window.open_tool("movie")
QTest.qWait(900)
form = movie.page.form
source = sys.argv[1]
assert Path("data", source).is_file()
prior = window.api.request("GET", "/jobs", query={"type":"movie"})
assert not any(j["params"].get("input")==source and j["params"].get("dual_voice") and j["status"] not in ("failed","cancelled") for j in prior)
form.inputs["input"].setText(source)
profile = form.inputs["profile"]
profile.setCurrentIndex(profile.findData("performance"))
form.inputs["dual_voice"].click()
assert form.values()["dual_voice"] and form.values()["profile"] == "performance"
out = Path("reports/recovery")
movie.grab().save(str(out / ("form-" + Path(source).stem + ".png")))
QTest.mouseClick(form.button, Qt.LeftButton)
QTest.qWait(2800)
latest = window.api.request("GET", "/jobs", query={"type":"movie"})[0]
print(latest["id"], latest["params"], flush=True)
assert latest["params"]["input"] == source and latest["params"]["dual_voice"]
movie.close()
QTest.qWait(5300)
window.grab().save(str(out / ("monitor-" + Path(source).stem + ".png")))
window.close()
