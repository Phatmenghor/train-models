"""Submit an authorized local fixture through the native Movie form."""
import argparse
import os
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from desktop.app import configure, MainWindow
from desktop.client import Api
from desktop.docker_ctrl import configured_api_url, local_data_root, project_setting

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", help="Path relative to the configured host data directory")
parser.add_argument("--profile", default="lite", choices=("lite", "performance"))
parser.add_argument("--mode", default="full", choices=("subtitle", "dub", "full"))
parser.add_argument("--subtitles", help="Path to optional subtitles relative to the host data directory")
parser.add_argument("--single-voice", action="store_true")
parser.add_argument("--out", type=Path, default=local_data_root() / "reports" / "desktop")
args = parser.parse_args()
os.environ["SHADOW_NO_CLOSE_PROMPT"] = "1"
app = QApplication([])
configure(app)
window = MainWindow(Api(configured_api_url(), project_setting("SHADOW_API_TOKEN")))
window.showMaximized()
window.set_refresh_interval(5000)
window.set_auto_refresh(True)
QTest.qWait(1700)
movie = window.open_tool("movie")
QTest.qWait(900)
form = movie.page.form
source = args.source
assert (local_data_root() / source).is_file()
prior = window.api.request("GET", "/jobs", query={"type":"movie"})
dual_voice = not args.single_voice
assert not any(j["params"].get("input") == source and bool(j["params"].get("dual_voice")) == dual_voice
               and j["status"] not in ("failed", "cancelled") for j in prior)
form.inputs["input"].setText(source)
mode = form.inputs["mode"]
mode.setCurrentIndex(mode.findData(args.mode))
if args.subtitles:
    assert (local_data_root() / args.subtitles).is_file()
    form.inputs["subtitles"].setText(args.subtitles)
profile = form.inputs["profile"]
profile.setCurrentIndex(profile.findData(args.profile))
form.inputs["dual_voice"].setChecked(dual_voice)
assert bool(form.values().get("dual_voice")) == dual_voice and form.values()["profile"] == args.profile
out = args.out
out.mkdir(parents=True, exist_ok=True)
movie.grab().save(str(out / ("form-" + Path(source).stem + ".png")))
QTest.mouseClick(form.button, Qt.LeftButton)
QTest.qWait(2800)
before = {job["id"] for job in prior}
submitted = [job for job in window.api.request("GET", "/jobs", query={"type": "movie"})
             if job["id"] not in before and job["params"].get("input") == source]
assert len(submitted) == 1, form.message.text()
latest = submitted[0]
print(latest["id"], latest["params"], flush=True)
assert latest["params"]["profile"] == args.profile and latest["params"]["mode"] == args.mode
assert bool(latest["params"].get("dual_voice")) == dual_voice
movie.close()
QTest.qWait(5300)
window.grab().save(str(out / ("monitor-" + Path(source).stem + ".png")))
window.close()
