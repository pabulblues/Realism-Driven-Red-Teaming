"""Shim so the archived scripts keep working: loads the live scripts/_common.py, which puts the repo root on sys.path."""
import importlib.util
import os

_path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
                                      "scripts", "_common.py"))
_spec = importlib.util.spec_from_file_location("_common_live", _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
