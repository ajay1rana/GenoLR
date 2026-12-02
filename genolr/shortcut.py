"""Desktop and start-menu shortcuts for the GenoLR window.

Created automatically by the installers (install_and_run.bat / .sh), and on
demand with ``genolr shortcut`` or Help > Create desktop shortcut.

* Windows : GenoLR.lnk on the Desktop and in Start Menu > Programs
            (target pythonw.exe -m genolr.gui, so no console window opens)
* Linux   : GenoLR.desktop on the Desktop and in ~/.local/share/applications
* macOS   : GenoLR.app on the Desktop and in ~/Applications

The shortcut starts the same Python that runs this code, so a virtual
environment created by the installer keeps working from the shortcut.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

APP_NAME = "GenoLR"
COMMENT = "Probabilistic genotyping: forensic DNA mixture likelihood ratios"
ASSETS = Path(__file__).resolve().parent / "assets"


# ------------------------------------------------------------------ helpers
def _python(gui: bool = True, python: str | None = None) -> str:
    """Interpreter for the shortcut; pythonw.exe on Windows (no console)."""
    exe = Path(python or sys.executable)
    if os.name == "nt" and gui:
        w = exe.with_name("pythonw.exe")
        if w.exists():
            return str(w)
    return str(exe)


def _work_dir() -> str:
    home = Path.home()
    for d in (home / "Documents", home):
        if d.is_dir():
            return str(d)
    return str(home)


def _win_folder(csidl: int, fallback: Path) -> Path:
    """Real Desktop / Programs folder (follows OneDrive and folder redirection)."""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf) == 0 and buf.value:
            return Path(buf.value)
    except Exception:
        pass
    return fallback


def desktop_dir() -> Path:
    home = Path.home()
    if os.name == "nt":
        return _win_folder(0x10, home / "Desktop")           # CSIDL_DESKTOPDIRECTORY
    if sys.platform != "darwin":
        try:
            out = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True, timeout=5)
            p = out.stdout.strip()
            if out.returncode == 0 and p and Path(p) != home:
                return Path(p)
        except Exception:
            pass
    return home / "Desktop"


def menu_dir() -> Path:
    home = Path.home()
    if os.name == "nt":
        return _win_folder(0x02, home / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs")  # CSIDL_PROGRAMS
    if sys.platform == "darwin":
        return home / "Applications"
    base = os.environ.get("XDG_DATA_HOME") or str(home / ".local/share")
    return Path(base) / "applications"


# ------------------------------------------------------------------ Windows
def _ps_quote(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def windows_script(lnk: Path, target: str, args: str, workdir: str, icon: str) -> str:
    """PowerShell that writes a .lnk through the WScript.Shell COM object."""
    return ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut(%s); "
            "$s.TargetPath = %s; $s.Arguments = %s; $s.WorkingDirectory = %s; "
            "$s.IconLocation = %s; $s.Description = %s; $s.Save()"
            % (_ps_quote(lnk), _ps_quote(target), _ps_quote(args), _ps_quote(workdir),
               _ps_quote(icon + ",0"), _ps_quote(COMMENT)))


APP_ID = "GenoLR.ProbabilisticGenotyping.1"     # same ID as the window sets (gui.APP_ID)

_APPID_CS = r"""
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
public static class GenoLRLnk {
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")] class CShellLink {}
    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    interface IPropertyStore {
        void GetCount(out uint c); void GetAt(uint i, out PKEY k); void GetValue(ref PKEY k, out PV v);
        void SetValue(ref PKEY k, ref PV v); void Commit();
    }
    [StructLayout(LayoutKind.Sequential, Pack = 4)] public struct PKEY { public Guid fmtid; public uint pid; }
    [StructLayout(LayoutKind.Explicit)] public struct PV {
        [FieldOffset(0)] public ushort vt; [FieldOffset(8)] public IntPtr p; [FieldOffset(16)] public IntPtr pad;
    }
    public static void Set(string lnk, string id) {
        object o = new CShellLink();
        IPersistFile pf = (IPersistFile)o; pf.Load(lnk, 2);
        IPropertyStore ps = (IPropertyStore)o;
        PKEY k = new PKEY(); k.fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"); k.pid = 5;
        PV v = new PV(); v.vt = 31; v.p = Marshal.StringToCoTaskMemUni(id);
        try { ps.SetValue(ref k, ref v); ps.Commit(); pf.Save(lnk, true); }
        finally { Marshal.FreeCoTaskMem(v.p); }
    }
}
"""


def windows_appid_script(lnk: Path) -> str:
    """PowerShell that stores GenoLR's AppUserModelID in the shortcut, so that the running window and a
    pinned shortcut share one task-bar button with the GenoLR icon. Failure is ignored (icon still shown)."""
    return ("try { Add-Type -TypeDefinition @'\n" + _APPID_CS.strip() + "\n'@ -ErrorAction Stop; "
            "[GenoLRLnk]::Set(%s, %s) } catch { }" % (_ps_quote(lnk), _ps_quote(APP_ID)))


def _vbs_quote(s: str) -> str:
    return '"' + str(s).replace('"', '""') + '"'


def _make_lnk(lnk: Path, target: str, args: str, workdir: str, icon: str) -> Path:
    lnk.parent.mkdir(parents=True, exist_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        import tempfile
        ps1 = Path(tempfile.gettempdir()) / "genolr_shortcut.ps1"
        ps1.write_text(windows_script(lnk, target, args, workdir, icon) + "\r\n" + windows_appid_script(lnk) + "\r\n",
                       encoding="utf-8-sig")
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                           capture_output=True, text=True, timeout=120, creationflags=flags)
        ps1.unlink(missing_ok=True)
        if r.returncode == 0 and lnk.exists():
            return lnk
    except Exception:
        pass
    # fallback 1: VBScript through cscript (PowerShell blocked by policy)
    try:
        import tempfile
        vbs = Path(tempfile.gettempdir()) / "genolr_shortcut.vbs"
        vbs.write_text(
            'Set s = CreateObject("WScript.Shell").CreateShortcut(%s)\r\n'
            's.TargetPath = %s\r\ns.Arguments = %s\r\ns.WorkingDirectory = %s\r\n'
            's.IconLocation = %s\r\ns.Description = %s\r\ns.Save\r\n'
            % (_vbs_quote(lnk), _vbs_quote(target), _vbs_quote(args), _vbs_quote(workdir),
               _vbs_quote(icon + ",0"), _vbs_quote(COMMENT)), encoding="utf-16")
        r = subprocess.run(["cscript", "//nologo", str(vbs)], capture_output=True, timeout=60, creationflags=flags)
        vbs.unlink(missing_ok=True)
        if r.returncode == 0 and lnk.exists():
            return lnk
    except Exception:
        pass
    # fallback 2: a small batch file that starts the window
    bat = lnk.with_suffix(".bat")
    bat.write_text('@echo off\r\ncd /d "%s"\r\nstart "" "%s" %s\r\n' % (workdir, target, args), encoding="utf-8")
    return bat


# ------------------------------------------------------------------ Linux
def desktop_entry(python: str, icon: str) -> str:
    q = '"%s"' % python.replace('"', '\\"') if " " in python else python
    return ("[Desktop Entry]\nType=Application\nVersion=1.0\nName=%s\nGenericName=Probabilistic genotyping\n"
            "Comment=%s\nExec=%s -m genolr.gui\nIcon=%s\nTerminal=false\n"
            "Categories=Science;Biology;Education;\nKeywords=DNA;forensic;STR;mixture;likelihood ratio;\n"
            "StartupWMClass=GenoLR\n" % (APP_NAME, COMMENT, q, icon))


def _make_desktop_file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for cmd in (["gio", "set", str(path), "metadata::trusted", "true"],):      # GNOME: allow launching
        try:
            subprocess.run(cmd, capture_output=True, timeout=5)
        except Exception:
            pass
    return path


# ------------------------------------------------------------------ macOS
def _make_app(app: Path, python: str) -> Path:
    if app.exists():
        shutil.rmtree(app)
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Resources").mkdir(parents=True)
    exe = app / "Contents/MacOS" / APP_NAME
    exe.write_text('#!/bin/bash\ncd "$HOME"\nexec "%s" -m genolr.gui "$@"\n' % python.replace('"', '\\"'))
    exe.chmod(0o755)
    shutil.copy(ASSETS / "genolr.icns", app / "Contents/Resources/genolr.icns")
    from . import __version__
    (app / "Contents/Info.plist").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        f'<key>CFBundleName</key><string>{APP_NAME}</string>\n'
        f'<key>CFBundleDisplayName</key><string>{APP_NAME}</string>\n'
        '<key>CFBundleIdentifier</key><string>org.genolr.app</string>\n'
        f'<key>CFBundleVersion</key><string>{__version__}</string>\n'
        f'<key>CFBundleShortVersionString</key><string>{__version__}</string>\n'
        f'<key>CFBundleExecutable</key><string>{APP_NAME}</string>\n'
        '<key>CFBundleIconFile</key><string>genolr.icns</string>\n'
        '<key>CFBundlePackageType</key><string>APPL</string>\n'
        '<key>NSHighResolutionCapable</key><true/>\n'
        '</dict></plist>\n')
    return app


# ------------------------------------------------------------------ first-start offer
def _flag() -> Path:
    base = os.environ.get("GENOLR_HOME") or os.path.join(os.path.expanduser("~"), ".genolr")
    return Path(base) / "shortcut_offered"


def offered() -> bool:
    return _flag().exists()


def mark_offered() -> None:
    try:
        _flag().parent.mkdir(parents=True, exist_ok=True)
        _flag().write_text("1")
    except OSError:
        pass


# ------------------------------------------------------------------ public
def shortcut_paths(desktop: bool = True, menu: bool = True) -> list[Path]:
    out = []
    ext = ".lnk" if os.name == "nt" else (".app" if sys.platform == "darwin" else ".desktop")
    if desktop:
        out.append(desktop_dir() / (APP_NAME + ext))
    if menu:
        name = (APP_NAME + ext) if os.name == "nt" or sys.platform == "darwin" else "genolr.desktop"
        out.append(menu_dir() / name)
    return out


def create_shortcuts(desktop: bool = True, menu: bool = True, python: str | None = None) -> list[Path]:
    """Create the shortcuts; returns the files written. Never raises for one failed location."""
    made, errors = [], []
    py = _python(True, python)
    for path in shortcut_paths(desktop, menu):
        try:
            if os.name == "nt":
                made.append(_make_lnk(path, py, "-m genolr.gui", _work_dir(), str(ASSETS / "genolr.ico")))
            elif sys.platform == "darwin":
                made.append(_make_app(path, py))
            else:
                made.append(_make_desktop_file(path, desktop_entry(py, str(ASSETS / "genolr.png"))))
        except Exception as e:                                   # e.g. no Desktop folder, read-only
            errors.append(f"{path}: {e}")
    if errors and not made:
        raise OSError("could not create a shortcut:\n" + "\n".join(errors))
    mark_offered()                       # the window will not ask again
    return made


def remove_shortcuts() -> list[Path]:
    gone = []
    for p in shortcut_paths(True, True) + [p.with_suffix(".bat") for p in shortcut_paths(True, True)]:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True); gone.append(p)
        elif p.exists():
            p.unlink(); gone.append(p)
    return gone


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="genolr shortcut", description="create or remove the GenoLR desktop shortcut")
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--no-desktop", action="store_true")
    ap.add_argument("--no-menu", action="store_true")
    a = ap.parse_args(argv)
    return run(a)


def run(a) -> int:
    if a.remove:
        for p in remove_shortcuts():
            print("removed", p)
        return 0
    try:
        for p in create_shortcuts(not a.no_desktop, not a.no_menu):
            print("shortcut created:", p)
    except OSError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
