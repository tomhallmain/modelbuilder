"""
Build Model Builder with Nuitka: ``python build_exe.py --with-headless``.

Nuitka compiles the code to C, then to a native executable that embeds the
Python runtime. Needs a C compiler: Xcode Command Line Tools on macOS; on
Windows, Visual Studio Build Tools, or Nuitka downloads MinGW itself. Nuitka
does not cross-compile, so run this on each target OS.

Builds inside a dedicated ``.venv-build`` at the repo root, populated from
requirements-build.txt, so packages from the active conda env or venv aren't
bundled. The venv is based on the interpreter running this script, and the
build embeds that interpreter's runtime, so run it with the Python named in
.python-version. PyPI's Windows torch wheels are CPU-only, so the PyTorch CUDA
index is added to every install (lock files included), and the build warns on
Windows when the installed torch is not a CUDA build anyway.
``--current-env`` builds with the running interpreter instead (it must already
have requirements-build.txt installed).

Builds a single-file executable in dist/ (``.exe`` on Windows), ModelBuilder
from app_gui.py. ``--with-headless`` also builds ModelBuilderHeadless from
app_cli.py, the ``mb`` CLI without Qt; it takes about as long again. At its
first start each unpacks its runtime to ``unpacked/<prefix>-<build id>`` in the
Model Builder app data directory; later starts of the same build reuse that
folder. Each is smoke-tested with ``--smoke-test``. Other args are forwarded to
Nuitka, e.g. ``--show-scons`` or ``--jobs=4``. tensorflow (Keras), diffusers
and peft (LoRA) are kept out of the build.

Before compressing the onefile payload, the last step of each compile, the
build waits for enough free memory (the memory-wait plugin, from app-release
when installed), since a failed allocation there loses the whole compile.
``--min-free-memory=<GiB>`` sets the amount instead of the estimate; 0 turns the
wait off. Each step is timed, and the log goes to
``build/logs/build_exe-<build id>.log`` as well (Nuitka's own output only to the
console).

``--with-oqs`` adds quantum-safe (OQS) key encapsulation: it installs
liboqs-python, finds the liboqs shared library the build interpreter loads, and
bundles it. liboqs-python builds liboqs on first import if none is installed,
which needs git, CMake and a C compiler; or point OQS_INSTALL_PATH at an
existing install.

The executables' version information comes from the VERSION file at the repo
root, which is also bundled, with the build id (build time) in its
description. Each build writes ``build/nuitka/build_info.json`` (version, build
id, whether it has OQS, Python and key package versions, and this checkout's
path, commit, the commit's tree and a fingerprint of its uncommitted changes),
bundled so the app can log it and compare itself with this checkout, and
``build/nuitka/build-requirements.lock.txt``, the build venv's ``pip freeze``.
``--lock=<file>`` installs the build venv from such a file instead of
requirements-build.txt, to repeat a known good build; packages already in the
venv but absent from the file stay installed, so delete .venv-build first for
an exact copy. app-release (https://github.com/tomhallmain/release-tools)
publishes the executables in dist/ as a GitHub release.

Messages here are English and not translated: the script runs before the build
venv exists and imports nothing from mb.
"""
import contextlib
import json
import logging
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import venv

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(REPO_ROOT, ".venv-build")
BUILD_DIR = os.path.join(REPO_ROOT, "build", "nuitka")
DIST_DIR = os.path.join(REPO_ROOT, "dist")
# mb.utils.logging_setup.get_app_data_dir() spelled for Nuitka, which has no
# variable for %APPDATA%.
APP_DATA_SPEC = "{HOME}/AppData/Roaming/ModelBuilder" if sys.platform == "win32" else "{HOME}/.local/share/ModelBuilder"
LOCK_PATH = os.path.join(BUILD_DIR, "build-requirements.lock.txt")
VERSION_FILE = "VERSION"
LICENSE_FILE = "LICENSE"
VERSION_MODULE = os.path.join("mb", "utils", "version.py")
SMOKE_TEST_MODULE = os.path.join("mb", "utils", "smoke_test.py")
BUILD_INFO_PATH = os.path.join(BUILD_DIR, "build_info.json")
LOG_DIR = os.path.join(REPO_ROOT, "build", "logs")
# Set by app-release, which ships the memory-wait plugin, when it runs this script.
MEMORY_WAIT_PLUGIN_ENV = "NUITKA_MEMORY_WAIT_PLUGIN"
# Read by the memory-wait plugin.
MIN_FREE_MEMORY_ENV = "BUILD_MIN_FREE_MEMORY_GB"
# Versions the build output and build_info.json record. app-release reads torch's
# to tell a CUDA build ("+cu") and suggest --variant cuda.
RECORDED_DISTRIBUTIONS = (
    "Nuitka", "PySide6", "numpy", "torch", "torchvision", "onnx", "onnxscript", "onnxruntime",
    "safetensors", "transformers", "scikit-learn", "liboqs-python",
)
# Additions to Nuitka's own configuration for packages this build follows; passed
# only when the file exists.
PACKAGE_CONFIG = os.path.join(REPO_ROOT, "nuitka-package.config.yml")
# Rendered to ICON_ICO for Windows when present; Nuitka's default icon otherwise.
ICON_PNG = os.path.join("assets", "icon.png")
ICON_ICO = os.path.join(BUILD_DIR, "modelbuilder_icon.ico")

# Shipped files, at the same relative paths mb.utils.app_paths.resource_path()
# resolves them from.
DATA_FILES = (
    VERSION_FILE,
    LICENSE_FILE,
    os.path.join("mb", "config", "default_pipeline.yaml"),
    os.path.join("mb", "config", "application.example.yaml"),
    os.path.join("mb", "config", "text_classification.example.yaml"),
    os.path.join("mb", "config", "image_classification_convnext.example.yaml"),
    os.path.join("mb", "config", "image_classification_efficientnet.example.yaml"),
    os.path.join("mb", "config", "image_classification_focalnet.example.yaml"),
    os.path.join("mb", "config", "image_classification_mobilenet.example.yaml"),
    os.path.join("mb", "config", "image_classification_resnet.example.yaml"),
    os.path.join("mb", "config", "image_classification_siglip2_base.example.yaml"),
    os.path.join("mb", "config", "image_classification_siglip2_so400m.example.yaml"),
    os.path.join("mb", "config", "image_classification_vit.example.yaml"),
)

# mb.models.text_backends loads these with importlib.import_module, which Nuitka
# can't follow.
TEXT_BACKEND_MODULES = (
    "mb.models.text_backends.char_ngram_linear",
    "mb.models.text_backends.embedding_probe",
    "mb.models.text_backends.encoder_finetune",
)
# Kept out even when the build environment has them (--current-env): tensorflow
# and the LoRA stack add gigabytes, and AutoGraph reads source a build does not
# ship. mb imports tensorflow behind an ImportError guard (the Keras trainer then
# reports itself unavailable) and the LoRA stack inside the functions using it.
EXCLUDED_PACKAGES = ("tensorflow", "keras", "tf_keras", "onnx_tf", "diffusers", "peft")
# Test and maintenance code, never imported by the app.
NOT_SHIPPED = ("pytest", "_pytest", "pytestqt", "pytest_timeout", "tests", "legacy", "scripts")

# transformers reads the installed version of these packages when it finds them
# importable (_is_package_available(..., return_version=True)); without their
# metadata it imports the whole package to look for __version__, and Nuitka's
# own transformers configuration ends the process when that fails. Those of its
# probed packages that are in requirements-build.txt.
TRANSFORMERS_PROBED_DISTRIBUTIONS = ("huggingface_hub", "numpy", "torch", "torchvision")
# The transformers release the list above was taken from.
TRANSFORMERS_PROBED_VERSION = "5.19"

# Added to every build venv install. pip prefers this index's "+cu130" builds over
# PyPI's same release (a higher local version), and a lock file names them
# without the index. For a release the index lacks, pip takes PyPI's (CPU on
# Windows), so requirements-build.txt pins torch to one it has. The CUDA version
# of the development environment; a CUDA 13 build needs an NVIDIA driver recent
# enough for CUDA 13 on the machine running it.
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu130"

# Same source as requirements-optional.txt; not on PyPI.
LIBOQS_PYTHON = "git+https://github.com/open-quantum-safe/liboqs-python.git"
# Prints the path of the liboqs shared library liboqs-python loaded.
_LIBOQS_PROBE = (
    "import oqs.oqs as m\n"
    "lib = m.native() if hasattr(m, 'native') else m._liboqs\n"
    "print(lib._name)\n"
)
# Prints {"python": ..., "packages": {name: version}} for the names in argv.
_VERSIONS_PROBE = (
    "import json, sys\n"
    "from importlib.metadata import PackageNotFoundError, version\n"
    "def get(name):\n"
    "    try:\n"
    "        return version(name)\n"
    "    except PackageNotFoundError:\n"
    "        return None\n"
    "print(json.dumps({'python': sys.version.split()[0],\n"
    "                  'packages': {n: get(n) for n in sys.argv[1:]}}))\n"
)

logger = logging.getLogger("build_exe")


class _LevelPrefix(logging.Filter):
    def filter(self, record):
        record.level_prefix = "" if record.levelno == logging.INFO else f"{record.levelname}: "
        return True


def _setup_logging(build_id: str) -> str:
    """Log to the console and to a file for this build; returns the file's path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"build_exe-{build_id}.log")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("[%(asctime)s] %(level_prefix)s%(message)s", "%H:%M:%S"))
    log_file = logging.FileHandler(path, encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    for handler in (console, log_file):
        handler.addFilter(_LevelPrefix())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return path


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


@contextlib.contextmanager
def _timed(step: str):
    """Log how long *step* took, or after how long it failed."""
    started = time.monotonic()
    logger.info(f"{step}...")
    try:
        yield
    except BaseException:
        logger.error(f"{step} failed after {_duration(time.monotonic() - started)}")
        raise
    logger.info(f"{step} done in {_duration(time.monotonic() - started)}")


def _exe_name(base_name: str) -> str:
    return f"{base_name}.exe" if sys.platform == "win32" else base_name


def _venv_python(venv_dir: str) -> str:
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def _ensure_build_venv(extra_packages=(), requirements=None) -> str:
    """The build venv's interpreter, after installing *requirements*
    (requirements-build.txt by default, or a lock file) and *extra_packages*."""
    python = _venv_python(VENV_DIR)
    if not os.path.exists(python):
        logger.info(f"Creating build venv at {VENV_DIR}")
        venv.create(VENV_DIR, with_pip=True)
    requirements = requirements or os.path.join(REPO_ROOT, "requirements-build.txt")
    subprocess.run(
        [python, "-m", "pip", "install", "-q", "--extra-index-url", TORCH_INDEX_URL,
         "-r", requirements, *extra_packages],
        check=True,
    )
    return python


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock_has(lock_path: str, distribution: str) -> bool:
    """Whether the lock file pins *distribution* (``name==...`` or ``name @ url``)."""
    with open(lock_path, "r", encoding="utf-8") as f:
        for line in f:
            name = re.split(r"[=@<>~!\s;\[]", line.strip(), maxsplit=1)[0]
            if name and _canonical_name(name) == _canonical_name(distribution):
                return True
    return False


def _write_lock_file(python: str) -> None:
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(LOCK_PATH, "w", encoding="utf-8") as f:
        f.write(freeze.stdout)
    logger.info(f"Build environment recorded in {LOCK_PATH}")


def _version_module() -> dict:
    """mb/utils/version.py's globals, loaded without importing mb."""
    return runpy.run_path(os.path.join(REPO_ROOT, VERSION_MODULE))


def _app_version() -> str:
    with open(os.path.join(REPO_ROOT, VERSION_FILE), "r", encoding="utf-8") as f:
        version = f.read().strip()
    if not re.fullmatch(r"\d+(\.\d+){0,3}", version):
        sys.exit(f"{VERSION_FILE} holds {version!r}; it must be up to four dot-separated numbers.")
    return version


def _environment_versions(python: str) -> dict:
    probe = subprocess.run(
        [python, "-c", _VERSIONS_PROBE, *RECORDED_DISTRIBUTIONS], capture_output=True, text=True, check=True,
    )
    return json.loads(probe.stdout.strip().splitlines()[-1])


def _check_transformers_version(packages: dict) -> None:
    installed = packages.get("transformers")
    if installed and installed.split(".")[:2] != TRANSFORMERS_PROBED_VERSION.split("."):
        logger.warning(
            f"transformers {installed} is installed, but TRANSFORMERS_PROBED_DISTRIBUTIONS "
            f"was taken from transformers {TRANSFORMERS_PROBED_VERSION}. If the app exits at a "
            "package metadata lookup, update the list from transformers' "
            "_is_package_available(..., return_version=True) calls."
        )


def _check_torch_build(packages: dict) -> None:
    """Stop before compiling when the build venv's torch is not from TORCH_INDEX_URL's
    CUDA version. On Windows a torch without ``+cu`` is PyPI's CPU build: pip takes it
    when the pinned release is missing from the index. A ``.venv-build`` made with
    another index keeps its torch while the pin is met. Linux's PyPI wheels are CUDA
    builds without a local version."""
    installed = packages.get("torch") or ""
    expected = "+" + TORCH_INDEX_URL.rstrip("/").rsplit("/", 1)[-1]
    if not installed:
        return
    if "+cu" not in installed:
        if sys.platform == "win32":
            sys.exit(
                f"torch {installed} is not a CUDA build; the executables would train on the CPU only. "
                f"Pin torch and torchvision in requirements-build.txt to a release that {TORCH_INDEX_URL} "
                "has for this Python, then delete .venv-build and build again."
            )
    elif expected not in installed:
        sys.exit(
            f"torch {installed} is not from {TORCH_INDEX_URL} ({expected}). A .venv-build made with "
            "another CUDA index keeps its torch; delete .venv-build and build again."
        )


def _write_build_info(version: str, build_id: str, environment: dict, with_oqs: bool) -> None:
    """build_info.json, bundled at the resource root (mb/utils/version.py reads it)."""
    info = {
        "version": version,
        "build_id": build_id,
        # app-release rebuilds with --with-oqs when this is true.
        "with_oqs": with_oqs,
        "python": environment["python"],
        "packages": {name: v for name, v in environment["packages"].items() if v},
        # Lets the build compare itself with this checkout at startup.
        "source": {"repo": REPO_ROOT, **_version_module()["source_state"](REPO_ROOT)},
    }
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(BUILD_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    logger.info("Building " + ", ".join(
        [f"Model Builder {version}", f"build {build_id}",
         f"from {info['source']['commit'][:10] or 'unknown commit'}"
         + (" with uncommitted changes" if info["source"]["changes"] else ""),
         f"Python {info['python']}"]
        + [f"{name} {v}" for name, v in sorted(info["packages"].items())]
    ))


def _has_icon() -> bool:
    return os.path.isfile(os.path.join(REPO_ROOT, ICON_PNG))


def _write_windows_icon(python: str) -> None:
    """Render the PNG app icon to the .ico Nuitka needs, with the build venv's Qt."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    script = (
        "import sys\n"
        "from PySide6.QtCore import Qt\n"
        "from PySide6.QtGui import QGuiApplication, QImage\n"
        "app = QGuiApplication(sys.argv[:1])\n"
        "image = QImage(sys.argv[1]).scaled(256, 256, Qt.KeepAspectRatio, Qt.SmoothTransformation)\n"
        "sys.exit(0 if not image.isNull() and image.save(sys.argv[2], 'ICO') else 1)\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    subprocess.run([python, "-c", script, os.path.join(REPO_ROOT, ICON_PNG), ICON_ICO], env=env, check=True)


def _locale_files() -> list:
    """The compiled catalogs; .po and .pot are translation sources."""
    files = []
    for root, _dirs, names in os.walk(os.path.join(REPO_ROOT, "locale")):
        files += [os.path.relpath(os.path.join(root, n), REPO_ROOT) for n in names if n.endswith(".mo")]
    return sorted(files)


def _data_files() -> list:
    return [*DATA_FILES, *([ICON_PNG] if _has_icon() else []), *_locale_files()]


def _check_data_files() -> None:
    """Stop before compiling when a file to bundle is missing."""
    missing = [f for f in _data_files() if not os.path.isfile(os.path.join(REPO_ROOT, f))]
    if not _locale_files():
        missing.append(os.path.join("locale", "<lang>", "LC_MESSAGES", "*.mo"))
    if missing:
        sys.exit("Files to bundle are missing: " + ", ".join(missing))


def _memory_wait_plugin():
    """The memory-wait plugin's path: from app-release's variable, else from an
    installed app-release, else None (the build does not wait)."""
    path = os.environ.get(MEMORY_WAIT_PLUGIN_ENV)
    tool = None if path else shutil.which("app-release")
    if tool:
        try:
            result = subprocess.run([tool, "--memory-wait-plugin"], capture_output=True, text=True,
                                    stdin=subprocess.DEVNULL, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"Cannot ask {tool} for the memory-wait plugin: {e}")
        else:
            if result.returncode == 0:
                path = result.stdout.strip()
    if path and os.path.isfile(path):
        logger.info(f"Memory-wait plugin: {path}")
        return path
    logger.warning("No memory-wait plugin: the onefile step will not wait for free memory. "
                   "Install app-release, or build through it.")
    return None


def _common_args(exe_name: str, unpack_prefix: str, version: str, build_id: str,
                 memory_wait_plugin=None) -> list:
    args = [
        "--onefile",
        # The exe unpacks its runtime to this folder. A fixed path (no
        # {PID}/{TIME}) makes Nuitka keep it between runs, so only the first
        # run pays the unpacking cost; the build id gives each build its own
        # folder, so a rebuilt exe never reuses a previous build's files.
        f"--onefile-tempdir-spec={APP_DATA_SPEC}/unpacked/{unpack_prefix}-{build_id}",
        f"--output-dir={BUILD_DIR}",
        f"--output-filename={exe_name}",
        # Lets Nuitka fetch build helpers (e.g. MinGW on Windows) without prompting.
        "--assume-yes-for-downloads",
        # Version information; Windows shows it in the executable's properties
        # and crash reports. The file version takes numbers only, so the build
        # id goes in the description.
        "--product-name=Model Builder",
        f"--product-version={version}",
        f"--file-version={version}",
        f"--file-description=Model Builder, build {build_id}",
        f"--include-data-files={BUILD_INFO_PATH}=build_info.json",
        # keyring finds its backends, including the OS one, through package
        # metadata entry points; without it encrypted saves cannot work.
        "--include-distribution-metadata=keyring",
        *[f"--include-distribution-metadata={p}" for p in TRANSFORMERS_PROBED_DISTRIBUTIONS],
        # TorchScript compiles Python functions from their source, which a build
        # does not ship. Whether the ONNX exporter in mb.conversion.converters
        # works with it is checked by the smoke test.
        "--module-parameter=torch-disable-jit=yes",
        *[f"--include-module={m}" for m in TEXT_BACKEND_MODULES],
        # The ffmpeg binary mb data convert runs for video frames ships as
        # imageio-ffmpeg package data.
        "--include-package-data=imageio_ffmpeg",
        # filelock's __init__ loads its submodules on attribute access
        # (importlib.import_module), which Nuitka can't follow: without them
        # importing transformers ends in "No module named 'filelock._soft'".
        "--include-package=filelock",
        *([f"--user-package-configuration-file={PACKAGE_CONFIG}"] if os.path.isfile(PACKAGE_CONFIG) else []),
        *([f"--user-plugin={memory_wait_plugin}"] if memory_wait_plugin else []),
        *[f"--nofollow-import-to={p}" for p in (*NOT_SHIPPED, *EXCLUDED_PACKAGES)],
    ]
    args += [f"--include-data-files={os.path.join(REPO_ROOT, f)}={f.replace(os.sep, '/')}" for f in _data_files()]
    if sys.platform == "win32" and _has_icon():
        args.append(f"--windows-icon-from-ico={ICON_ICO}")
    return args


def _gui_args() -> list:
    args = ["--enable-plugin=pyside6"]
    if sys.platform == "win32":
        # No console window when started from Explorer; when started from a
        # terminal, output goes to that terminal.
        args.append("--windows-console-mode=attach")
    return args


def _headless_args() -> list:
    # app_cli.py runs the mb CLI, which lives in mb/ apart from the Qt shell in
    # ui/; it keeps its console window.
    return ["--nofollow-import-to=PySide6"]


def _oqs_args(python: str, with_oqs: bool) -> list:
    if not with_oqs:
        # Keep liboqs-python out even if the build environment has it: without
        # its shared library it would try to build liboqs at the app's startup.
        return ["--nofollow-import-to=oqs"]
    probe = subprocess.run([python, "-c", _LIBOQS_PROBE], capture_output=True, text=True)
    library = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
    if probe.returncode != 0 or not os.path.isabs(library) or not os.path.isfile(library):
        sys.exit(
            "--with-oqs: could not locate the liboqs shared library through liboqs-python.\n"
            f"{probe.stdout}{probe.stderr}\n"
            "Install liboqs (or let liboqs-python build it: needs git, CMake and a C "
            "compiler) or set OQS_INSTALL_PATH to an existing install, then rebuild."
        )
    # The layout liboqs-python searches under OQS_INSTALL_PATH.
    lib_dir = "bin" if sys.platform == "win32" else "lib"
    logger.info(f"Bundling liboqs: {library}")
    return [
        "--include-package=oqs",
        "--include-distribution-metadata=liboqs-python",
        f"--include-data-files={library}=liboqs/{lib_dir}/{os.path.basename(library)}",
    ]


# Prints the directory of the package named in argv, without importing it.
_PACKAGE_DIR_PROBE = (
    "import importlib.util, sys\n"
    "print(importlib.util.find_spec(sys.argv[1]).submodule_search_locations[0])\n"
)


def _onnxscript_args(python: str) -> list:
    """onnxscript's @script decorator reads each function's source
    (inspect.getsource) when torch_lib's ops modules load, on the first ONNX export.
    Compiled code has none. As bytecode the functions keep their relative file
    names, which linecache looks up under sys.path, so the .py files go along."""
    probe = subprocess.run([python, "-c", _PACKAGE_DIR_PROBE, "onnxscript"],
                           capture_output=True, text=True, check=True)
    package_dir = probe.stdout.strip().splitlines()[-1]
    return [
        "--noinclude-custom-mode=onnxscript:bytecode",
        f"--include-data-files={package_dir}=onnxscript/=**/*.py",
    ]


def _nuitka_env(min_free_memory=None) -> dict:
    env = dict(os.environ)
    if min_free_memory is not None:
        env[MIN_FREE_MEMORY_ENV] = min_free_memory
    return env


def _min_free_memory(value):
    """``--min-free-memory``'s value, checked, or None when not given."""
    if value is None:
        return None
    try:
        if float(value) >= 0:
            return value
    except ValueError:
        pass
    sys.exit(f"--min-free-memory={value}: give a number of GiB, or 0 to not wait for memory.")


def _copy_to_dist(exe_name: str) -> str:
    exe_path = os.path.join(DIST_DIR, exe_name)
    if os.path.isdir(exe_path):
        # Left by a folder build; on macOS/Linux it has the executable's name.
        logger.info(f"Removing the folder build at {exe_path}")
        shutil.rmtree(exe_path)
    os.makedirs(DIST_DIR, exist_ok=True)
    shutil.copy2(os.path.join(BUILD_DIR, exe_name), exe_path)
    return exe_path


def _pop_option(args: list, name: str):
    """Remove ``name=value`` from *args* and return the value, or None."""
    for arg in list(args):
        if arg.startswith(name + "="):
            args.remove(arg)
            return arg.split("=", 1)[1]
    return None


def _smoke_test_env(scratch: str) -> dict:
    """The environment for a smoke test with all app data in *scratch*: the one the
    executable sets up for itself (mb/utils/smoke_test.py), also set here so the
    scratch directory is the one this script removes afterwards."""
    smoke_test = runpy.run_path(os.path.join(REPO_ROOT, SMOKE_TEST_MODULE))
    env = dict(os.environ)
    for name in smoke_test["_TEST_SUITE_VARIABLES"]:
        env.pop(name, None)
    env.update(smoke_test["smoke_test_environment"](scratch))
    return env


def _smoke_test(exe_path: str, with_oqs: bool, build_id: str) -> None:
    # Run from outside the repo so a passing test can't depend on the checkout. On
    # Windows Nuitka resolves {HOME} without the HOME set here, so the exe still
    # unpacks to the real unpacked/ folder, which a later start of this build reuses.
    # The output is captured: started without redirected handles, the GUI exe
    # (--windows-console-mode=attach) wrote to the console directly, past a redirect
    # of this script's output. stdin is given because redirecting only some handles
    # fails in an exe started without valid standard handles.
    command = [exe_path, "--smoke-test", *(["--expect-oqs"] if with_oqs else [])]
    with tempfile.TemporaryDirectory(prefix="modelbuilder-smoke-", ignore_cleanup_errors=True) as scratch:
        result = subprocess.run(
            command, cwd=os.path.expanduser("~"), env=_smoke_test_env(scratch),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        logger.info(f"Smoke test output:\n{(result.stdout + result.stderr).rstrip()}")
        if result.returncode != 0:
            kept = _keep_smoke_logs(scratch, os.path.splitext(os.path.basename(exe_path))[0], build_id)
            sys.exit(
                f"Smoke test failed: `{' '.join(command)}` exited {result.returncode} "
                f"({result.returncode & 0xFFFFFFFF:#010x}). Its log files are in {kept}."
            )


def _keep_smoke_logs(scratch: str, exe_base: str, build_id: str) -> str:
    """Copy the *.log files (app log, faults.log) of a failed smoke run out of its
    scratch directory, which is removed afterwards; returns the folder."""
    target = os.path.join(LOG_DIR, f"smoke-{exe_base}-{build_id}")
    for folder, _, files in os.walk(scratch):
        for name in files:
            if name.endswith(".log"):
                source = os.path.join(folder, name)
                destination = os.path.join(target, os.path.relpath(source, scratch))
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                shutil.copy2(source, destination)
    return target


# exe base name, entry script, unpack folder prefix, target-specific args
TARGETS = (
    ("ModelBuilder", "app_gui.py", "modelbuilder", _gui_args),
    ("ModelBuilderHeadless", "app_cli.py", "modelbuilder-headless", _headless_args),
)
HEADLESS_TARGET = "ModelBuilderHeadless"


def _targets(with_headless: bool) -> tuple:
    return tuple(t for t in TARGETS if with_headless or t[0] != HEADLESS_TARGET)


def main() -> None:
    args = sys.argv[1:]
    with_oqs = "--with-oqs" in args
    if with_oqs:
        args.remove("--with-oqs")
    with_headless = "--with-headless" in args
    if with_headless:
        args.remove("--with-headless")
    lock = _pop_option(args, "--lock")
    min_free_memory = _min_free_memory(_pop_option(args, "--min-free-memory"))
    version = _app_version()
    _check_data_files()
    build_id = time.strftime("%Y%m%d-%H%M%S")
    logger.info(f"Log: {_setup_logging(build_id)}")

    if "--current-env" in args:
        args.remove("--current-env")
        if lock:
            sys.exit("--lock installs into the build venv; it cannot be combined with --current-env.")
        python = sys.executable
    else:
        if lock:
            lock = os.path.abspath(lock)
            if not os.path.isfile(lock):
                sys.exit(f"--lock: {lock} not found.")
        # A lock file from an OQS build already pins liboqs-python.
        needs_liboqs = with_oqs and not (lock and _lock_has(lock, "liboqs-python"))
        with _timed("Installing the build venv"):
            python = _ensure_build_venv((LIBOQS_PYTHON,) if needs_liboqs else (), requirements=lock)

    _write_lock_file(python)
    environment = _environment_versions(python)
    _check_transformers_version(environment["packages"])
    _check_torch_build(environment["packages"])
    _write_build_info(version, build_id, environment, with_oqs)
    if sys.platform == "win32" and _has_icon():
        _write_windows_icon(python)
    oqs_args = _oqs_args(python, with_oqs)
    onnxscript_args = _onnxscript_args(python)
    memory_wait_plugin = _memory_wait_plugin()

    for base_name, entry, unpack_prefix, target_args in _targets(with_headless):
        exe_name = _exe_name(base_name)
        nuitka_args = [
            *_common_args(exe_name, unpack_prefix, version, build_id, memory_wait_plugin),
            *target_args(), *oqs_args, *onnxscript_args,
            *args, os.path.join(REPO_ROOT, entry),
        ]
        with _timed(f"Compiling {base_name} with Nuitka"):
            result = subprocess.run([python, "-m", "nuitka", *nuitka_args], cwd=REPO_ROOT,
                                    env=_nuitka_env(min_free_memory))
            if result.returncode != 0:
                sys.exit(f"Nuitka exited {result.returncode} compiling {base_name}; its output is above.")
        exe_path = _copy_to_dist(exe_name)
        with _timed(f"Smoke-testing {exe_name}"):
            _smoke_test(exe_path, with_oqs, build_id)
        logger.info(f"Built {exe_path}")


if __name__ == "__main__":
    started = time.monotonic()
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            if isinstance(e.code, str):
                logger.error(e.code)
            logger.error(f"Build failed after {_duration(time.monotonic() - started)}")
            sys.exit(1)
        raise
    except KeyboardInterrupt:
        logger.error(f"Build stopped after {_duration(time.monotonic() - started)}")
        sys.exit(1)
    except BaseException:
        logger.exception(f"Build failed after {_duration(time.monotonic() - started)}")
        sys.exit(1)
    logger.info(f"Build finished in {_duration(time.monotonic() - started)}")
