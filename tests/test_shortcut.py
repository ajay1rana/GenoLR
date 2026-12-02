import os
import sys
from pathlib import Path

import pytest

from genolr import shortcut


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GENOLR_HOME", str(tmp_path / ".genolr"))


def test_assets_present():
    for f in ("genolr.ico", "genolr.png", "genolr_256.png", "genolr.icns"):
        assert (shortcut.ASSETS / f).stat().st_size > 1000


@pytest.mark.skipif(os.name == "nt" or sys.platform == "darwin", reason="Linux .desktop files")
def test_linux_desktop_and_menu(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setattr(shortcut, "desktop_dir", lambda: tmp_path / "Desktop")
    made = shortcut.create_shortcuts(python="/opt/my env/bin/python")
    assert [p.name for p in made] == ["GenoLR.desktop", "genolr.desktop"]
    txt = made[0].read_text()
    assert 'Exec="/opt/my env/bin/python" -m genolr.gui' in txt
    assert "Icon=" + str(shortcut.ASSETS / "genolr.png") in txt and "Terminal=false" in txt
    assert os.access(made[0], os.X_OK)
    assert len(shortcut.remove_shortcuts()) == 2 and not made[0].exists()


def test_mac_app_bundle(tmp_path):
    app = shortcut._make_app(tmp_path / "GenoLR.app", "/Users/x/GenoLR/.venv/bin/python")
    exe = app / "Contents/MacOS/GenoLR"
    assert os.access(exe, os.X_OK) and "-m genolr.gui" in exe.read_text()
    assert "<string>GenoLR</string>" in (app / "Contents/Info.plist").read_text()
    assert (app / "Contents/Resources/genolr.icns").exists()


def test_windows_script_quoting():
    ps = shortcut.windows_script(Path(r"C:\Users\O'Brien\Desktop\GenoLR.lnk"), r"C:\GenoLR\.venv\Scripts\pythonw.exe",
                                 "-m genolr.gui", r"C:\Users\O'Brien\Documents", r"C:\GenoLR\genolr\assets\genolr.ico")
    assert "O''Brien" in ps and "CreateShortcut(" in ps and "$s.Save()" in ps
    assert "'-m genolr.gui'" in ps and "genolr.ico,0'" in ps


def test_cli_subcommand(tmp_path, monkeypatch):
    from genolr import cli
    monkeypatch.setattr(shortcut, "desktop_dir", lambda: tmp_path / "Desktop")
    monkeypatch.setattr(shortcut, "menu_dir", lambda: tmp_path / "menu")
    monkeypatch.setattr(shortcut, "_make_lnk", lambda p, *a: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text("x"), p)[2])
    assert cli.main(["shortcut", "--no-menu"]) == 0
    assert len(list((tmp_path / "Desktop").iterdir())) == 1
    assert cli.main(["shortcut", "--remove"]) == 0
    assert not list((tmp_path / "Desktop").iterdir())


def test_windows_appid_script():
    ps = shortcut.windows_appid_script(Path(r"C:\Users\A\Desktop\GenoLR.lnk"))
    assert "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3" in ps and shortcut.APP_ID in ps
    assert ps.startswith("try {") and ps.rstrip().endswith("catch { }") and "@'\n" in ps and "\n'@" in ps
