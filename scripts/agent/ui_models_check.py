import sys, json
from PySide6.QtCore import QSettings, QTimer, Qt, QEventLoop
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QTableWidget, QMessageBox, QDialog
from desktop.app import MainWindow, configure
from desktop.client import Api
from desktop.docker_ctrl import configured_api_url, project_setting
app = QApplication(sys.argv); configure(app)
def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(ms, loop.quit); loop.exec()
api = Api(configured_api_url(), project_setting("SHADOW_API_TOKEN"))
w = MainWindow(api=api, settings=QSettings(sys.argv[1] + "/s_en.ini", QSettings.Format.IniFormat), refresh_ms=3000)
w.show(); wait(2000)
d = w.open_tool("models"); d.resize(1200, 900); wait(4000)
table = max(d.findChildren(QTableWidget), key=lambda t: t.rowCount())
row = next(r for r in range(table.rowCount()) if any(table.item(r, c) and "tts-khm-female-vits" in table.item(r, c).text() for c in range(table.columnCount())))
item = next(table.item(row, c) for c in range(table.columnCount()) if table.item(row, c))
table.scrollToItem(item); wait(300)
before = [j["id"] for j in api.request("GET", "/jobs", {"limit": 5})]
for name in ("Verify", "Export"):
    QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(item).center()); wait(1500)
    found = [b for b in d.findChildren(QPushButton) if b.text().startswith(name) and b.isVisible() and b.isEnabled()]
    if not found:
        print(name, "button not available", [b.text() for b in d.findChildren(QPushButton) if b.isVisible() and b.isEnabled()]); continue
    QTest.mouseClick(found[0], Qt.LeftButton); wait(25000)
    new = [j for j in api.request("GET", "/jobs", {"limit": 5}) if j["id"] not in before]
    print(name, [(j["type"], j["status"], j["error"]) for j in new[:2]])
    before += [j["id"] for j in new]
d.grab().save(sys.argv[1] + "/models_after.png")
