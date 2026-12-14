"""Minimal reader for LIS 'label: value ...' configuration files."""
import os
import re


def resolve_config(path, case_dir=None):
    """The configuration file's path: as given, else inside the case directory (-C). Exits with a clear message if neither exists."""
    if os.path.isfile(path):
        return os.path.abspath(path)
    if case_dir and not os.path.isabs(path) and os.path.isfile(os.path.join(case_dir, path)):
        return os.path.abspath(os.path.join(case_dir, path))
    where = f" or in the case directory {os.path.abspath(case_dir)}" if case_dir else ""
    raise SystemExit(f"configuration file {path!r} not found (looked relative to {os.getcwd()}{where}); give its path")


class Config:
    def __init__(self, path):
        self.d = {}
        for ln in open(path):
            ln = ln.split("#", 1)[0].rstrip()
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            self.d[k.strip()] = v.strip()

    def s(self, key):
        return self.d[key].strip().strip('"')

    def p(self, key):
        """A file or directory value: LIS configurations quote paths with single or double quotes, or not at all."""
        return self.d[key].strip().strip("\"'")

    def f(self, key):
        return float(self.d[key].split()[0])

    def i(self, key):
        return int(float(self.d[key].split()[0]))

    def fl(self, key):
        return [float(x) for x in self.d[key].split()]
