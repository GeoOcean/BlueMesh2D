"""Dependency check + guided pip installation for the BlueMesh2D plugin.

This module must stay importable in *any* state of the environment: it only
imports the standard library and ``qgis.PyQt`` at module level (no numpy, no
shapely, no ``bluemesh2d``), so the plugin can always load far enough to
explain what is missing and offer to install it.

The plugin ships no copy of the library: it installs the published
``bluemesh2d`` distribution from PyPI, which pulls numpy, scipy, shapely,
rasterio, matplotlib, netCDF4, xarray and triangle in through its own
metadata. Developers working from a checkout can install that checkout
editable instead -- see :func:`source_checkout`.
"""

from __future__ import annotations

import contextlib
import io
import os
import platform
import re
import site
import subprocess  # nosec B404 -- fixed argv, shell=False; see _venv_has_pip
import sys
import sysconfig

# Oldest bluemesh2d release this plugin version works against.
# 0.1.7 added `clip_to_domain` / `MeshConfig.clip_hfun_to_domain`, which the
# stage-2 and all-in-one algorithms pass unconditionally: an older library
# raises TypeError on those keywords, so this floor is a hard requirement,
# not a preference.
MIN_VERSION = "0.2.7"

# Queried to tell the user whether their bluemesh2d is the latest release.
# Only ever contacted from the dependency dialog (never on plugin load), and
# every failure is swallowed: the check is informational, and QGIS must keep
# working offline, behind a proxy or when PyPI is down.
PYPI_JSON_URL = "https://pypi.org/pypi/{dist}/json"
PYPI_TIMEOUT = 3.0

# What pip installs. Everything the pipeline needs comes from bluemesh2d's own
# dependency metadata, EXCEPT pyproj: the library imports it but does not
# declare it, and nothing else in the tree pulls it in, so it stays explicit.
# Floors for the compiled/scientific packages the pipeline calls into. They
# are explicit because bluemesh2d declares most of them unpinned, so an old
# copy already in QGIS's Python satisfies it and then fails at run time:
#   shapely<2.0   -> "module 'shapely' has no attribute 'prepare'"
#                    (shapely.prepare / contains_xy are new in 2.0)
#   netCDF4<1.6.4 -> "module 'numpy' has no attribute 'bool'" when reading the
#                    mesh with NumPy >= 1.24 (older netCDF4 uses np.bool)
# xarray and scipy are floored for the same NumPy-1.24+ reason. numpy itself
# is deliberately left alone: QGIS ships it, see _numpy_constraint.
MIN_PACKAGES = {
    "shapely": "2.0",
    "netCDF4": "1.6.4",
    "xarray": "2023.1",
    "scipy": "1.10",
}
PIP_REQUIRED = (f"bluemesh2d>={MIN_VERSION}", "pyproj",
                *(f"{name}>={ver}" for name, ver in MIN_PACKAGES.items()))

# Conda-forge names of the dependency stack. Only used to spell out the
# manual command on conda-based QGIS installs (see manual_command): there is
# no conda package for bluemesh2d itself, and pip must not drag binary wheels
# into a conda environment.
CONDA_PACKAGES = ("numpy", "scipy", "shapely", "rasterio", "pyproj",
                  "matplotlib", "netcdf4", "xarray")

# What is checked for presence, as import names. `bluemesh2d` is a PEP 420
# namespace package, so a bare `bluemesh2d` lookup succeeds for any stray
# directory of that name on sys.path -- check a real submodule instead.
REQUIRED = ("bluemesh2d.pipeline", "pyproj")


def find_missing(names):
    """Return the sub-list of ``names`` that is not installed.

    Uses ``importlib.util.find_spec`` (module lookup WITHOUT executing the
    module): actually importing freshly installed binary wheels (rasterio,
    shapely, ...) into a running QGIS can hard-crash it, because the wheels
    bundle their own GDAL/GEOS that clash with the libraries QGIS already
    loaded. Presence is what we need here; the real imports happen on the
    next QGIS start.

    Dotted names work too: ``find_spec`` imports the *parent* package only
    (a namespace package, so no code runs) and then merely locates the
    submodule.
    """
    import importlib.util

    missing = []
    for name in names:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except Exception:
            missing.append(name)
    return missing


def _version_tuple(text):
    """Numeric release part of a version string, for ordering ('1.2.3rc1')."""
    parts = []
    for chunk in text.split(".")[:3]:
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def installed_version(dist="bluemesh2d"):
    """Version of an installed distribution, or None -- metadata only.

    Never imports the package: reading metadata is safe in a live QGIS,
    importing freshly installed binary wheels is not.
    """
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def outdated_packages():
    """``{name: installed_version}`` for packages below :data:`MIN_PACKAGES`.

    Metadata only, so safe in a live QGIS; a package that is not installed is
    not listed (pip pulls it in with bluemesh2d).
    """
    old = {}
    for name, floor in MIN_PACKAGES.items():
        found = installed_version(name) or installed_version(name.lower())
        if found is not None and _version_tuple(found) < _version_tuple(floor):
            old[name] = found
    return old


def needs_upgrade():
    """True when bluemesh2d is older than :data:`MIN_VERSION`, or any package
    is below its :data:`MIN_PACKAGES` floor.

    Such an install satisfies :func:`find_missing` yet is too old for this
    plugin, so the dialog must still offer to install.
    """
    if outdated_packages() or numpy_conflict():
        return True
    current = installed_version()
    if current is None:
        return False
    return _version_tuple(current) < _version_tuple(MIN_VERSION)


def pip_required(min_version=None):
    """The pip specs to install, floored at ``min_version`` (default
    :data:`MIN_VERSION`).

    Passing the newest PyPI release is how the dialog performs an *upgrade*:
    pip only touches an already-satisfied requirement when the spec demands a
    version it does not have, so raising the floor upgrades through every
    install route (venv, ``--user``, ``--break-system-packages``) without an
    extra ``--upgrade`` flag.
    """
    return (f"bluemesh2d>={min_version or MIN_VERSION}",) + PIP_REQUIRED[1:]


def latest_version(dist="bluemesh2d", timeout=PYPI_TIMEOUT, url=None):
    """Newest release of ``dist`` on PyPI, or None if it cannot be determined.

    Standard library only (this module must stay importable in a broken
    environment) and never raises: no network, a proxy, a timeout, an HTTP
    error or unexpected JSON all return None, which callers treat as "cannot
    tell" and skip the check.

    Only ``https`` is opened. ``url`` exists so a caller can point at a
    mirror, and an unrestricted urlopen would honour ``file://`` (reading a
    local file) or ``ftp://`` as readily as a URL -- so the scheme is checked
    rather than assumed, and anything else is refused like an unreachable
    index.
    """
    import json
    import urllib.parse
    import urllib.request

    target = (url or PYPI_JSON_URL).format(dist=dist)
    if urllib.parse.urlsplit(target).scheme != "https":
        return None

    try:
        request = urllib.request.Request(
            target, headers={"User-Agent": "BlueMesh2D-QGIS-plugin"})
        # the scheme is validated above, so urlopen cannot be steered at
        # file:// or ftp:// here
        with contextlib.closing(
                urllib.request.urlopen(request, timeout=timeout)  # nosec B310
        ) as response:
            version = json.load(response)["info"]["version"]
        return version.strip() or None
    except Exception:
        return None


def update_available(timeout=PYPI_TIMEOUT, url=None):
    """Newest PyPI version when it is newer than the installed one, else None.

    Returns None when bluemesh2d is absent (there is nothing to compare -- the
    install path already fetches the newest release) and when PyPI cannot be
    reached, so a failed query never looks like "you are up to date".
    """
    current = installed_version()
    if current is None:
        return None
    latest = latest_version(timeout=timeout, url=url)
    if latest is None:
        return None
    return latest if _version_tuple(current) < _version_tuple(latest) else None


def source_checkout():
    """Repo root when this plugin folder sits inside a bluemesh2d checkout.

    Undocumented developer hook: returns a path only for someone running the
    plugin straight from the repository (typically a symlink from the QGIS
    profile's ``plugins/`` into the checkout -- hence the ``realpath``), or
    when ``BLUEMESH2D_DEV_PATH`` points at a checkout. A plugin installed
    from a zip always gets ``None``, so the dialog's development section
    never shows up for end users.
    """
    env = os.environ.get("BLUEMESH2D_DEV_PATH")
    candidates = [env] if env else []
    candidates.append(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    for root in candidates:
        cfg = os.path.join(root, "pyproject.toml")
        try:
            with open(cfg, encoding="utf-8") as fh:
                if 'name = "bluemesh2d"' in fh.read():
                    return root
        except OSError:
            continue
    return None


def dev_install(path):
    """Install a source checkout editable (``pip install -e <path>``).

    Goes through :func:`run_pip`, so it lands in the same place as a normal
    install (plugin venv on PEP 668 systems, user site elsewhere) and picks
    up the same numpy pin. Dependencies resolve from the checkout's own
    pyproject.toml; pyproj is added for the same reason as in
    :data:`PIP_REQUIRED`.
    """
    return run_pip(["-e", path, "pyproj"])


def _venv_dir():
    """Plugin-managed venv location, in the profile's ``python`` dir.

    ``.../profiles/<profile>/python/bluemesh2d_deps`` -- deliberately OUTSIDE
    ``python/plugins/``: the QGIS Plugin Manager treats every folder in
    ``plugins/`` as a plugin and would list the venv as a broken (red) entry.
    Being outside the plugin folder also means it survives plugin upgrades.
    """
    plugins_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(os.path.dirname(plugins_dir), "bluemesh2d_deps")


def _migrate_old_venv():
    """Move a venv created by older plugin versions out of ``plugins/``."""
    import shutil

    plugins_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = os.path.join(plugins_dir, "bluemesh2d_deps")
    new = _venv_dir()
    if os.path.isdir(old) and not os.path.isdir(new):
        # on failure just fall through: a fresh venv is created at `new`
        with contextlib.suppress(Exception):
            shutil.move(old, new)


def _is_windows():
    return platform.system() == "Windows"


def _no_console():
    """``subprocess`` keywords that stop a console window flashing up.

    QGIS is a GUI process on Windows, so every child process would otherwise
    open (and immediately close) its own console window. Nothing to add on
    macOS / Linux.
    """
    if _is_windows():
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _venv_site_packages(venv=None):
    venv = venv or _venv_dir()
    if _is_windows():
        return os.path.join(venv, "Lib", "site-packages")
    v = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return os.path.join(venv, "lib", v, "site-packages")


def _same_path(a, b):
    return os.path.normcase(os.path.abspath(a or ".")) == \
        os.path.normcase(os.path.abspath(b or "."))


def _system_site_entry(paths):
    """First entry of ``paths`` that is a system site-packages dir, or None."""
    try:
        system = site.getsitepackages()
    except Exception:
        return None
    for entry in paths:
        if any(_same_path(entry, s) for s in system):
            return entry
    return None


def _add_site_first(path):
    """Add a site dir (and the ``.pth`` entries in it) ahead of the system's.

    ``site.addsitedir`` appends, so a copy of a package in the system
    site-packages still wins over the one pip just installed here: Ubuntu's
    ``python3-shapely`` 1.8, or the Shapely 1.x inside the macOS bundle,
    would shadow the Shapely 2 this plugin installs, and the "upgrade" would
    change nothing. Python orders its own sys.path at start-up as user site,
    then system site-packages; this does the same for a directory that only
    appeared after start-up. Without a system site-packages entry to anchor
    on, it falls back to appending.
    """
    before = list(sys.path)
    anchor = _system_site_entry(before)
    site.addsitedir(path)
    added = [p for p in sys.path if p not in before]
    if added and anchor is not None:
        rest = [p for p in sys.path if p not in added]
        at = rest.index(anchor)
        sys.path[:] = rest[:at] + added + rest[at:]
    return bool(added)


def _activate_user_site():
    """Add the pip ``--user`` site-packages to sys.path (no-op if absent).

    Python only auto-adds the user site at interpreter startup when the
    directory already exists; when pip just created it (first ``--user``
    install ever, common on Windows/OSGeo4W), the freshly installed packages
    are invisible until the next start unless the path is added by hand.
    """
    try:
        us = site.getusersitepackages()
    except Exception:
        return False
    if us and os.path.isdir(us) and us not in sys.path:
        _add_site_first(us)
        return True
    return False


def activate_venv():
    """Make plugin-installed packages importable (no-op when absent).

    Called at plugin load: adds the plugin venv's site-packages (PEP 668
    systems) and the pip ``--user`` site directory to sys.path.
    """
    _migrate_old_venv()
    _activate_user_site()
    sp = _venv_site_packages()
    if os.path.isdir(sp) and sp not in sys.path:
        _add_site_first(sp)
        return True
    return False


def _venv_python(venv):
    if _is_windows():
        return os.path.join(venv, "Scripts", "python.exe")
    return os.path.join(venv, "bin", "python")


_PYTHON_NAME = re.compile(r"^python(\d+(\.\d+)?)?w?(\.exe)?$", re.IGNORECASE)


def _reported_version(python):
    """``major.minor`` that the interpreter at ``python`` reports, or None.

    None means it could not be run or did not answer (a timeout, an exec
    error, a non-zero exit such as the macOS bundle's ``python3.x`` aborting
    with "No module named 'encodings'"): all of them mean "not usable", which
    is what the caller needs to know, so none is raised. The argv is fixed
    and ``python`` is a file the caller already matched against
    :data:`_PYTHON_NAME`.
    """
    try:
        out = subprocess.run(  # nosec B603 -- python-named, fixed argv
            [python, "-I", "-c",
             "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=30, **_no_console())
    except Exception:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _python_executable():
    """A standalone interpreter of the running Python's version, or None.

    ``sys.executable`` is only a Python when the interpreter runs on its own.
    Embedded in QGIS it is the host application: ``qgis-bin.exe`` on Windows,
    the QGIS binary inside ``QGIS.app`` on macOS (including Homebrew's
    build). Running that with ``-m venv`` or ``-m pip`` starts another QGIS
    instead of Python, so a candidate is only ever executed when its file name
    says Python, and then only after it has proved it can report the very
    same ``major.minor`` -- which also rejects the macOS bundle's own
    ``python3.x``, which aborts when run outside the app.
    """
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    names = (f"python{ver}", "python3", "python")
    if _is_windows():
        names = tuple(n + ".exe" for n in names)
    base = getattr(sys, "base_exec_prefix", sys.exec_prefix)
    dirs = [sysconfig.get_config_var("BINDIR"), os.path.join(base, "bin"),
            base, os.path.join(base, "Scripts")]
    candidates = [sys.executable, getattr(sys, "_base_executable", None)]
    candidates += [os.path.join(d, n) for d in dirs if d for n in names]

    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if not _PYTHON_NAME.match(os.path.basename(cand)) \
                or not os.path.isfile(cand):
            continue
        if _reported_version(cand) == ver:
            return cand
    return None


def _venv_has_pip(venv):
    """True when the plugin venv already has a working pip.

    Every ``subprocess.run`` in this module (here and below) runs a fixed
    argument list with ``shell=False``: the executable is the interpreter of
    the venv this plugin created itself and the arguments are literals or
    paths this module computed. No user-supplied string reaches the command
    line, hence the ``nosec`` markers.
    """
    py = _venv_python(venv)
    if not os.path.exists(py):
        return False
    try:
        return subprocess.run([py, "-m", "pip", "--version"],  # nosec B603
                              capture_output=True, timeout=120,
                              **_no_console()).returncode == 0
    except Exception:
        return False


def _bootstrap_pip(venv, log):
    """Install pip into the venv with the official get-pip.py bootstrap.

    Needed on Debian/Ubuntu when neither ``python3-pip`` nor ``python3-venv``
    (which provides ensurepip) is installed: the venv can still be created
    without pip, and get-pip.py adds pip to it -- no root, no apt.
    """
    import tempfile
    import urllib.request

    url = "https://bootstrap.pypa.io/get-pip.py"
    # constant, hard-coded https URL -- assert it anyway so no future edit can
    # turn this into a file:/ or custom-scheme fetch
    if not url.startswith("https://"):
        raise ValueError("get-pip.py must be fetched over https")
    log.append(f"pip is missing: bootstrapping it from {url} ...")
    path = None
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:  # nosec B310
            script = resp.read()
        with tempfile.NamedTemporaryFile("wb", suffix="_get-pip.py",
                                         delete=False) as f:
            f.write(script)
            path = f.name
        proc = subprocess.run([_venv_python(venv), path],  # nosec B603
                              capture_output=True, text=True, timeout=600,
                              **_no_console())
        log.append(proc.stdout[-2000:])
        if proc.returncode != 0:
            log.append(proc.stderr[-2000:])
            return False
        return True
    except Exception as exc:
        log.append(f"pip bootstrap failed: {exc}")
        return False
    finally:
        if path:
            with contextlib.suppress(OSError):
                os.unlink(path)


def _create_venv(log):
    """Create the plugin venv (with pip) seeing QGIS's system packages.

    Everything runs in a subprocess of a standalone interpreter (see
    :func:`_python_executable`), never in-process: ``sys.executable`` may be
    the QGIS binary, which an in-process ``venv.EnvBuilder`` would copy into
    the venv as its "python". The venv is ALWAYS created without pip first:
    Debian's patched ``venv`` module calls ``sys.exit(1)`` when ensurepip is
    unavailable, which would terminate QGIS itself if run in-process. pip is
    then added the same way: ``ensurepip`` when available, the official
    get-pip.py otherwise.

    Returns None when there is no standalone interpreter to build it with
    (e.g. a macOS QGIS.app): the caller then installs without a venv.
    """
    _migrate_old_venv()
    venv = _venv_dir()
    if _venv_has_pip(venv):
        return venv
    base_python = _python_executable()
    if base_python is None:
        log.append("No standalone Python interpreter was found next to this "
                   "QGIS; a virtual environment cannot be created.")
        return None
    log.append(f"Creating a dedicated environment: {venv}")
    try:
        proc = subprocess.run(  # nosec B603
            [base_python, "-m", "venv", "--system-site-packages",
             "--without-pip", venv],
            capture_output=True, text=True, timeout=600, **_no_console())
        if proc.returncode != 0:
            log.append(f"venv creation failed: {proc.stderr[-2000:]}")
            return None
    except Exception as exc:
        log.append(f"venv creation failed: {exc}")
        return None
    py = _venv_python(venv)
    try:
        proc = subprocess.run(  # nosec B603
            [py, "-Im", "ensurepip", "--upgrade", "--default-pip"],
            capture_output=True, text=True, timeout=600, **_no_console())
        if proc.returncode == 0 and _venv_has_pip(venv):
            return venv
        log.append("ensurepip unavailable; using get-pip.py instead ...")
    except Exception as exc:
        log.append(f"ensurepip failed ({exc}); using get-pip.py instead ...")
    if _bootstrap_pip(venv, log):
        return venv
    return None


def _venv_pip_install(packages, log):
    """Install into the plugin venv with its own interpreter (Linux path)."""
    venv = _create_venv(log)
    if venv is None:
        return False
    py = _venv_python(venv)
    try:
        proc = subprocess.run(  # nosec B603
            [py, "-m", "pip", "install", *packages],
            capture_output=True, text=True, timeout=1800, **_no_console())
        log.append(proc.stdout)
        if proc.stderr:
            log.append(proc.stderr)
        if proc.returncode != 0:
            return False
    except Exception as exc:
        log.append(f"venv pip failed: {exc}")
        return False
    activate_venv()
    return True


def _is_externally_managed():
    """True on PEP 668 interpreters (Debian/Ubuntu system Python)."""
    for key in ("stdlib", "platstdlib"):
        with contextlib.suppress(Exception):
            marker = os.path.join(sysconfig.get_path(key),
                                  "EXTERNALLY-MANAGED")
            if os.path.exists(marker):
                return True
    return False


def _is_conda():
    """True when QGIS's Python runs inside a real conda environment.

    Only ``conda-meta/`` inside ``sys.prefix`` counts: the official macOS
    QGIS bundles are *built from* conda-forge packages (``sys.version`` says
    "packaged by conda-forge") without being a managed conda environment --
    there pip is the right installer. ``CONDA_PREFIX`` alone is also not
    trusted: it leaks into QGIS when the app is launched from a shell that
    happens to have a conda env activated.
    """
    return os.path.isdir(os.path.join(sys.prefix, "conda-meta"))


def pip_args(packages, force_break=False):
    """Build the in-process ``pip.main`` argument list for this platform.

    Returns ``None`` for conda-based QGIS installs, where pip would fight the
    environment: :func:`manual_command` then shows the conda command instead.
    On PEP 668 systems the venv route (:func:`_venv_pip_install`) is tried
    first; ``force_break`` builds the last-resort ``--break-system-packages``
    variant used only when venv creation fails.
    """
    if _is_conda():
        return None
    args = ["install", "--user"]
    if force_break and _is_externally_managed():
        args.append("--break-system-packages")
    return args + list(packages)


_PLAIN_SPEC = re.compile(r"^[A-Za-z0-9_.+-]+$")


def _quote(text):
    """Quote ``text`` for a command line, only when it needs it.

    The specs carry ``>=`` / ``<``, which are redirections in cmd, PowerShell,
    bash and zsh alike: an unquoted ``bluemesh2d>=0.1.8`` silently installs
    the unpinned package and writes a file called ``=0.1.8``. Double quotes
    are the one form all four read literally (cmd ignores single quotes).
    """
    return text if _PLAIN_SPEC.match(text) else f'"{text}"'


def manual_command(packages=PIP_REQUIRED):
    """The per-OS command a user can run by hand if the dialog's pip fails.

    ``packages`` are pip requirement specs; conda gets the same specs, since
    bluemesh2d is on conda-forge only via pip anyway -- there is no apt/conda
    system package for it, which is why the old distro-package hint is gone.
    Every spec is quoted (see :func:`_quote`) so the command can be pasted
    into any shell as is; where it must be run is said on the line after it.
    """
    pkgs = " ".join(_quote(p) for p in packages)
    if _is_conda():
        # bluemesh2d has no conda package, but its dependencies do -- and
        # letting pip pull binary wheels into a conda env is what breaks it.
        # So: conda for the stack, pip --no-deps for the library itself.
        return (f"conda install -c conda-forge {' '.join(CONDA_PACKAGES)}\n"
                f"  python -m pip install --no-deps "
                f"{_quote(f'bluemesh2d>={MIN_VERSION}')}")
    system = platform.system()
    if system == "Windows":
        return (f"python -m pip install --user {pkgs}\n"
                "  (run it in the OSGeo4W Shell)")
    if system == "Darwin":
        arglist = ", ".join(f"'{p}'" for p in packages)
        return (f"import pip; pip.main(['install', '--user', {arglist}])\n"
                "  (run it in the QGIS Python console)")
    if _is_externally_managed():
        venv_python = _quote(_venv_python(_venv_dir()))
        return (f"{venv_python} -m pip install {pkgs}\n"
                "  or, if that environment does not exist yet:\n"
                f"  python3 -m pip install --user --break-system-packages "
                f"{pkgs}")
    return f"python3 -m pip install --user {pkgs}"


def _bundled_numpy_version():
    """Version of the numpy QGIS ships, or None -- metadata only.

    That is the first numpy distribution on sys.path outside the pip
    ``--user`` site and the plugin venv, where this plugin (or a manual pip)
    installs. Its own copy is the one QGIS's compiled modules were built
    against.
    """
    try:
        from importlib.metadata import distributions
        ours = [site.getusersitepackages(), _venv_site_packages()]
    except Exception:
        return None
    ours = [os.path.normcase(os.path.abspath(p)) for p in ours if p]
    for dist in distributions(name="numpy"):
        try:
            where = os.path.normcase(os.path.abspath(str(dist.locate_file(""))))
        except (OSError, TypeError, ValueError, NotImplementedError):
            continue
        if not any(where == p or where.startswith(p + os.sep) for p in ours):
            return dist.version
    return None


def numpy_conflict():
    """``(active, bundled)`` numpy versions when their major versions differ.

    A numpy 2 in the user site (pulled in by a manual ``pip install``)
    shadows QGIS's numpy 1 and breaks every module QGIS compiled against it
    ('_ARRAY_API not found'; in the QGIS GUI only "'NoneType' object has no
    attribute 'write'", since numpy reports it on a missing stderr). None
    when there is no such clash. Metadata only: importing numpy here would
    trigger the clash itself.
    """
    active = installed_version("numpy")
    bundled = _bundled_numpy_version()
    if not active or not bundled:
        return None
    if _version_tuple(active)[0] == _version_tuple(bundled)[0]:
        return None
    return active, bundled


def _numpy_constraint():
    """Pin numpy to the major version QGIS ships (else the active one).

    QGIS bundles C extensions (matplotlib, GDAL, ...) compiled against its
    own numpy; letting pip pull a numpy with a different MAJOR version into
    the user site shadows the bundled one and breaks every compiled module
    with '_ARRAY_API not found'. The bundled version comes first so that an
    already shadowed install is pinned back, not kept. Reads package metadata
    only -- importing numpy here could itself trigger the clash.
    """
    try:
        ref = _bundled_numpy_version() or installed_version("numpy")
        major = int(ref.split(".")[0])
        return f"numpy<{major + 1}"
    except Exception:
        return None


def _pip_missing_hint():
    """What to do when this Python has no pip (nothing to say on macOS)."""
    system = platform.system()
    if system == "Windows":
        return ("Re-run the OSGeo4W installer (Advanced Install) and add the "
                "python3-pip package, then click 'Install now' again.")
    if system == "Linux":
        return ("Install pip for this Python with your package manager, then "
                "click 'Install now' again:\n"
                "  Debian/Ubuntu: sudo apt install python3-pip python3-venv\n"
                "  Fedora:        sudo dnf install python3-pip\n"
                "  Arch:          sudo pacman -S python-pip")
    return ""


def run_pip(packages, log=None):
    """Install ``packages`` with the strategy fitting this platform.

    - conda QGIS: refuse and show the conda command.
    - PEP 668 (Debian/Ubuntu system Python, Homebrew Python): install into a
      plugin-managed venv created with ``--system-site-packages`` (no
      ``--break-system-packages`` needed); fall back to in-process pip with
      that flag if the venv cannot be created, which includes hosts that have
      no standalone interpreter to build it with (see
      :func:`_python_executable`).
    - everywhere else: in-process ``pip.main --user`` (the only invocation
      that works on every QGIS bundle -- macOS vcpkg builds ship a python
      executable that cannot run standalone).

    Every install carries a numpy major-version pin matching the packages
    QGIS already ships (see :func:`_numpy_constraint`).

    Returns ``(ok, output)``.
    """
    constraint = _numpy_constraint()
    if constraint:
        packages = list(packages) + [constraint]

    if _is_conda():
        return False, ("This QGIS runs on a conda Python; pip wheels would "
                       "fight the conda stack. Install by hand instead:\n  "
                       + manual_command(packages))

    if _is_externally_managed():
        lines = []
        if _venv_pip_install(packages, lines):
            lines.append("\nInstalled into the plugin environment "
                         f"({_venv_dir()}) -- the system Python was not "
                         "touched.")
            return True, "\n".join(lines)
        lines.append("\nFalling back to --break-system-packages ...")
        ok, out = _run_pip_inprocess(pip_args(packages, force_break=True))
        if not ok and _pip_missing_hint():
            out += "\n\nIf pip/venv are unavailable on this system: " \
                + _pip_missing_hint()
        return ok, "\n".join(lines) + "\n" + out

    ok, out = _run_pip_inprocess(pip_args(packages))
    if ok:
        # a first-ever --user install creates the user site dir mid-session;
        # put it on sys.path so the post-install check can see the packages
        _activate_user_site()
    elif "pip is not available" in out and _pip_missing_hint():
        out += "\n\n" + _pip_missing_hint()
    return ok, out


def _run_pip_inprocess(args):
    """Run pip in this interpreter, capturing its output."""
    buf = io.StringIO()
    try:
        import pip  # noqa: F401
        from pip._internal.cli.main import main as pip_main
    except Exception:
        try:
            from pip import main as pip_main  # very old pip
        except Exception as exc:
            return False, f"pip is not available in this QGIS Python: {exc}"
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = pip_main(args)
    except SystemExit as exc:  # some pip versions sys.exit()
        rc = int(exc.code or 0)
    except Exception as exc:
        return False, buf.getvalue() + f"\npip crashed: {exc}"
    return rc == 0, buf.getvalue()


class DepsDialog:
    """Qt dialog listing missing packages with an 'Install now' button.

    Wrapped in a plain class (not a QDialog subclass at module level) so this
    module can be imported and unit-tested without Qt.
    """

    @staticmethod
    def _outdated_text():
        lines = []
        old = outdated_packages()
        for name, ver in old.items():
            lines.append(f"{name} {ver} (needs {MIN_PACKAGES[name]} or newer)")
        current = installed_version()
        if current and _version_tuple(current) < _version_tuple(MIN_VERSION):
            lines.append(f"bluemesh2d {current} (needs {MIN_VERSION} or newer)")
        clash = numpy_conflict()
        if clash:
            lines.append(f"numpy {clash[0]} installed by pip hides the numpy "
                         f"{clash[1]} QGIS is built on (it will be replaced "
                         "by a compatible one)")
        return "<br>".join(lines)

    def __init__(self, parent=None):
        from qgis.PyQt.QtWidgets import (
            QCheckBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit,
            QPushButton, QVBoxLayout,
        )

        self._missing = find_missing(REQUIRED)
        self._outdated = needs_upgrade()
        self._checkout = source_checkout()
        # "is it the latest?" only matters for an install that already works;
        # when something is missing or too old, installing fetches the newest
        # release anyway, so the query is skipped and the dialog stays instant
        self._update = (None if (self._missing or self._outdated)
                        else update_available())

        self.dialog = QDialog(parent)
        self.dialog.setWindowTitle("BlueMesh2D — Python dependencies")
        self.dialog.setMinimumWidth(560)
        lay = QVBoxLayout(self.dialog)

        if self._missing:
            lay.addWidget(QLabel(
                "<b>BlueMesh2D is not installed in this QGIS.</b><br>"
                "Installing it also brings in numpy, scipy, shapely, "
                "rasterio, matplotlib, netCDF4, xarray and triangle."))
        elif self._outdated:
            lay.addWidget(QLabel(
                "<b>Some installed packages are too old for this "
                "plugin:</b><br>" + self._outdated_text()))
        elif self._update:
            lay.addWidget(QLabel(
                f"<b>BlueMesh2D {installed_version()} is installed; "
                f"{self._update} is available on PyPI.</b><br>"
                "The plugin works with the installed version; upgrading is "
                "optional."))
        else:
            lay.addWidget(QLabel(
                f"<b>BlueMesh2D {installed_version()} is installed.</b>"))

        self.dev_box = None
        if self._checkout is not None:
            # only ever visible when running from a source checkout
            self.dev_box = QCheckBox(
                "Development: install this source checkout editable\n"
                f"({self._checkout})")
            self.dev_box.setChecked(False)
            lay.addWidget(self.dev_box)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(270)  # fits the longest manual command
        self.log.setPlaceholderText(
            "pip output will appear here.\n\nManual fallback command:\n  "
            + manual_command())
        lay.addWidget(self.log)

        btns = QHBoxLayout()
        self.install_btn = QPushButton("Install now")
        self.close_btn = QPushButton("Close")
        btns.addStretch(1)
        btns.addWidget(self.install_btn)
        btns.addWidget(self.close_btn)
        lay.addLayout(btns)

        self.install_btn.clicked.connect(self._install)
        self.close_btn.clicked.connect(self.dialog.reject)
        # a developer may want to switch to an editable install at any time,
        # so the button stays live whenever the dev checkbox is available
        if (not self._missing and not self._outdated and not self._update
                and self.dev_box is None):
            self.install_btn.setEnabled(False)
        if self._update and not self._missing:
            self.install_btn.setText(f"Upgrade to {self._update}")

    def _dev_selected(self):
        return self.dev_box is not None and self.dev_box.isChecked()

    def _install(self):
        from qgis.PyQt.QtCore import Qt
        from qgis.PyQt.QtWidgets import QApplication

        dev = self._dev_selected()
        # raising the floor to the newest release is what makes pip upgrade
        packages = pip_required(self._update) if self._update else PIP_REQUIRED
        if dev:
            self.log.setPlainText(
                f"Installing editable: {self._checkout} ...\n")
        else:
            self.log.setPlainText(
                f"Installing: {', '.join(packages)} ...\n")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            ok, out = (dev_install(self._checkout) if dev
                       else run_pip(list(packages)))
        finally:
            QApplication.restoreOverrideCursor()
        self.log.appendPlainText(out)
        # the post-install check must see what pip just wrote: put the venv /
        # user site on sys.path and drop the finders' cached directory listings
        import importlib

        activate_venv()
        importlib.invalidate_caches()
        still = find_missing(REQUIRED)
        if ok and not still:
            self.log.appendPlainText(
                "\nDone. Please RESTART QGIS to activate BlueMesh2D.")
            self.install_btn.setEnabled(False)
        else:
            self.log.appendPlainText(
                "\nInstallation did not complete"
                + (f" (still missing: {', '.join(still)})." if still else ".")
                + "\nManual fallback:\n  " + manual_command())

    def exec(self):
        # QGIS shows an app-wide busy cursor while plugins load; without an
        # explicit arrow override the dialog inherits the spinning cursor
        # for its whole lifetime.
        from qgis.PyQt.QtCore import Qt
        from qgis.PyQt.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.ArrowCursor)
        try:
            return self.dialog.exec()
        finally:
            QApplication.restoreOverrideCursor()


def ensure_dependencies(parent=None):
    """Return True when bluemesh2d is present and recent; else show the dialog."""
    if not find_missing(REQUIRED) and not needs_upgrade():
        return True
    DepsDialog(parent).exec()
    return not find_missing(REQUIRED)
