import sys
from PySide6.QtCore import QSettings, QTimer, Qt, QEventLoop
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QTabWidget, QTableWidget, QDialog
from PySide6.QtGui import QDesktopServices
from desktop.app import MainWindow, configure
from desktop.client import Api
from desktop.docker_ctrl import configured_api_url, project_setting
opened = []
QDesktopServices.openUrl = staticmethod(lambda url: opened.append(url.toString()) or True)
app = QApplication(sys.argv); configure(app)
def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(ms, loop.quit); loop.exec()
w = MainWindow(api=Api(configured_api_url(), project_setting("SHADOW_API_TOKEN")),
               settings=QSettings(sys.argv[1] + "/s_en.ini", QSettings.Format.IniFormat), refresh_ms=2000)
w.resize(1440, 900); w.show(); wait(3000)
dlg = w.open_tool("movie"); dlg.resize(1100, 1500); wait(5000)
table = next(t for t in dlg.findChildren(QTableWidget) if t.rowCount() and t.item(0, 0) and len(t.item(0, 0).text()) == 12)
QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(table.item(0, 0)).center()); wait(5000)
print("row", table.item(0, 0).text())
buttons = {b.text(): b for b in dlg.findChildren(QPushButton) if b.isVisible()}
print("enabled", [t for t, b in buttons.items() if b.isEnabled()])
tabs = next(t for t in dlg.findChildren(QTabWidget) if t.count() == 3)
for i in range(3):
    tabs.setCurrentIndex(i); wait(1500)
    inner = [t for t in tabs.widget(i).findChildren(QTableWidget) if t.isVisible()]
    print(tabs.tabText(i), "rows", [t.rowCount() for t in inner])
    dlg.grab().save(f"{sys.argv[1]}/result_tab{i}.png")
for name in ("Open output", "Logs", "Result"):
    b = buttons.get(name)
    if not b or not b.isEnabled():
        print(name, "not available"); continue
    def close():
        for x in app.topLevelWidgets():
            if isinstance(x, QDialog) and x.isVisible() and x is not dlg:
                print(name, "dialog:", x.windowTitle()); x.grab().save(f"{sys.argv[1]}/result_{name}.png"); x.close()
    QTimer.singleShot(2500, close)
    QTest.mouseClick(b, Qt.LeftButton); wait(4000)
print("opened", [o[-90:] for o in opened])
