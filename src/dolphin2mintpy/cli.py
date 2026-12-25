"""
Command-line interface for dolphin2mintpy.

The input is always a Dolphin run. ``--source isce2`` or ``opera`` only says where the radar
geometry and orbit metadata come from, because Dolphin does not store them.

Subcommands:
  - (none)        : in a terminal, the full-screen interface; otherwise this help
  - tui           : full-screen terminal interface (works over SSH); ``wizard`` is the same
  - init          : write a commented run file (run.yaml), pre-filled from a Dolphin directory
  - load          : Dolphin work dir (+ ISCE2 or OPERA side data) -> MintPy ``inputs/`` + manifest;
                    takes options or a run file (options override the file)
  - validate      : compare the written stack with the Dolphin rasters and check the metadata;
                    ``--html`` writes a static report
  - mintpy-config : write a ``smallbaselineApp.cfg`` for pre-built inputs
  - info          : summarise a Dolphin work directory

Exit status: 0 success; 1 ``validate`` reported a FAIL; 2 user or input error (a message; with
``--debug`` also the traceback); 3 outputs exist and ``--overwrite`` is needed; 130 interrupted
(Ctrl-C; during ``load`` also SIGTERM and SIGHUP).
"""

import argparse
import contextlib
import logging
import math
import signal
import sys
import threading
import traceback
from pathlib import Path

from dolphin2mintpy import runconfig
from dolphin2mintpy.constants import OutputsExistError
from dolphin2mintpy.offsets import parse_offset
from dolphin2mintpy.protect import expand

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_VALIDATE_FAIL = 1
EXIT_USER_ERROR = 2
EXIT_EXISTS = 3
EXIT_INTERRUPTED = 130
GUIDED = ("tui", "wizard")
#: arguments that hold a path; ``~`` in them means the home directory
PATH_ARGS = (
    "runfile", "dolphin_dir", "mintpy_dir", "out", "report", "html", "isce_dir", "meta_file",
    "geom_dir", "baseline_dir", "cslc_dir", "static", "dem",
)  # fmt: skip

RASTERIO_MISSING = (
    "rasterio is required but not installed. Install it from conda-forge: "
    "mamba install -c conda-forge rasterio (or: pip install rasterio)."
)
MINTPY_MISSING = (
    "MintPy is required but not installed. Install it from conda-forge: "
    "mamba install -c conda-forge mintpy"
)
TEXTUAL_MISSING = (
    "The full-screen interface needs textual: "
    "mamba install -c conda-forge textual (or: pip install textual). "
    "The non-interactive commands (init, load, validate) do not need it."
)
TUI_CANNOT_START = (
    "the full-screen interface could not start ({reason}). Use 'dolphin2mintpy init "
    "--dolphin-dir DIR' and 'dolphin2mintpy load run.yaml' instead."
)


def _parse_offset(text):
    """argparse type for ``x0,y0`` (shared rule with the run file)."""
    try:
        return parse_offset(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_float(text):
    """argparse type for a float greater than zero."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from exc
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a finite number greater than 0, got {text!r}")
    return value


def _positive_int(text):
    """argparse type for an integer greater than zero."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer greater than 0, got {text!r}")
    return value


def _add_zeroed_options(parser):
    """``--prefer-zeroed`` / ``--ignore-zeroed``; ``zeroed`` stays None when neither is given."""
    g = parser.add_mutually_exclusive_group()
    g.add_argument(
        "--prefer-zeroed",
        dest="zeroed",
        action="store_const",
        const="prefer",
        help="Use the *.zeroed.tif set wherever unw and conncomp both exist zeroed.",
    )
    g.add_argument(
        "--ignore-zeroed",
        dest="zeroed",
        action="store_const",
        const="ignore",
        help="Ignore *.zeroed.tif files and use the plain products.",
    )
    parser.set_defaults(zeroed=None)


_DEBUG_HELP = "Debug logging; show the full traceback on errors."


def _common():
    """New parent parser with ``--debug`` for one subparser.

    ``--debug`` is also accepted after the subcommand. The default is suppressed so that a
    value given before the subcommand is not reset; each subparser needs its own parent
    because argparse shares action objects (and their defaults) between parsers.
    """
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help=_DEBUG_HELP)
    return parent


def build_parser():
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="dolphin2mintpy",
        description=(
            "Write MintPy input files (ifgramStack.h5 + geometry*.h5) directly from a Dolphin "
            "InSAR run and verify the result. The input is always a Dolphin run; --source "
            "isce2 or opera only says where the radar geometry and orbit metadata come from. "
            "Run without arguments in a terminal for the full-screen interface."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  dolphin2mintpy                                  full-screen interface (in a terminal)
  dolphin2mintpy init --dolphin-dir ./dolphin     write run.yaml, pre-filled; then edit it
  dolphin2mintpy load run.yaml                    run from the file
  dolphin2mintpy validate run.yaml --html report.html

  dolphin2mintpy load --dolphin-dir ./dolphin --source isce2 \\
      --isce-dir ./isce_stack --out ./mintpy

  dolphin2mintpy load --dolphin-dir ./dolphin --source opera \\
      --cslc-dir ./cslc --static ./static/static_layers.h5 --dem ./dem.tif \\
      --dem-datum ellipsoid --out ./mintpy

  dolphin2mintpy validate --dolphin-dir ./dolphin --mintpy-dir ./mintpy --report report.json
  dolphin2mintpy mintpy-config --mintpy-dir ./mintpy
  dolphin2mintpy info --dolphin-dir ./dolphin

exit status: 0 ok, 1 validate FAIL (or WARN with --strict), 2 input error, 3 outputs exist
""",
    )
    parser.add_argument("--debug", action="store_true", help=_DEBUG_HELP)
    parser.add_argument("--version", action="version", version=f"%(prog)s {_get_version()}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- tui (alias: wizard) ---
    subparsers.add_parser(
        "tui",
        aliases=["wizard"],
        parents=[_common()],
        help="Full-screen terminal interface (alias: wizard).",
        description=(
            "Browse for the Dolphin run, check the side data, choose the output directory and "
            "the options, then run load and validate or save a run file. Needs a terminal and "
            "no display, so it works over SSH; also started by running dolphin2mintpy without "
            "arguments."
        ),
    )

    # --- init ---
    p = subparsers.add_parser(
        "init",
        parents=[_common()],
        help="Write a run file pre-filled from a Dolphin directory.",
        description=(
            "Detect the input type and the side-data paths from dolphin_config.yaml and write "
            "a commented YAML run file. Edit it, then run: dolphin2mintpy load run.yaml"
        ),
    )
    p.add_argument("--dolphin-dir", required=True, help="Dolphin work directory.")
    p.add_argument("--out", default="run.yaml", help="Run file to write (default run.yaml).")
    p.add_argument(
        "--mintpy-dir",
        default=None,
        help="MintPy output directory to record (default: 'mintpy' next to the Dolphin directory).",
    )
    p.add_argument(
        "--source",
        choices=runconfig.SOURCES,
        default=None,
        help="Input type; by default it is detected from the Dolphin config.",
    )
    p.add_argument("--overwrite", action="store_true", help="Replace an existing run file.")

    # --- load ---
    p = subparsers.add_parser(
        "load",
        parents=[_common()],
        help="Build MintPy inputs from a Dolphin run.",
        description=(
            "Write <out>/inputs/ifgramStack.h5, <out>/inputs/geometry{Radar,Geo}.h5 and "
            "<out>/metadata_manifest.json. Input directories are never written; <out> may "
            "not lie inside an input or contain one. Options can come from a run file "
            "(dolphin2mintpy init); an option on the command line overrides the file."
        ),
    )
    p.add_argument("runfile", nargs="?", default=None, help="Run file (YAML) written by init.")
    p.add_argument("--dolphin-dir", default=None, help="Dolphin work directory.")
    p.add_argument(
        "--source",
        choices=runconfig.SOURCES,
        default=None,
        help="Where the radar geometry and orbit metadata come from.",
    )
    p.add_argument("--out", default=None, help="MintPy work directory (output).")
    p.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Replace existing outputs.",
    )
    p.add_argument(
        "--allow-untested",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load input outside the tested envelope (unrecognised polarisation, a platform "
        "that is not Sentinel-1, several reference subswath files); recorded in the output.",
    )
    p.add_argument(
        "--ncorrlooks",
        type=_positive_float,
        default=None,
        help="Override the derived NCORRLOOKS (recorded as a user value).",
    )
    _add_zeroed_options(p)
    g = p.add_argument_group("isce2 source")
    g.add_argument("--isce-dir", default=None, help="topsStack root directory.")
    g.add_argument("--meta-file", default=None, help="Reference XML (default reference/IW*.xml).")
    g.add_argument("--geom-dir", default=None, help="Default merged/geom_reference.")
    g.add_argument("--baseline-dir", default=None, help="Default merged/baselines or baselines.")
    g.add_argument(
        "--src-offset",
        type=_parse_offset,
        default=None,
        metavar="x0,y0",
        help="Crop offset of the Dolphin input in full-resolution pixels (default: auto).",
    )
    g = p.add_argument_group("opera source")
    g.add_argument("--cslc-dir", default=None, help="Directory with the OPERA CSLC-S1 .h5 files.")
    g.add_argument(
        "--static",
        default=None,
        help="OPERA CSLC-S1-STATIC .h5 file, or a directory with one per burst.",
    )
    g.add_argument("--dem", default=None, help="DEM raster (height layer).")
    g.add_argument(
        "--dem-datum",
        choices=("ellipsoid", "geoid", "unknown"),
        default=None,
        help="Vertical datum of the DEM, recorded in the manifest (default unknown).",
    )
    g.add_argument(
        "--allow-partial-dem",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Continue when the DEM leaves more than 5%% of the valid grid without height.",
    )
    g.add_argument(
        "--dem-georef-fix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Correct the half-pixel shift of an ISCE2 .vrt DEM when its .xml/.hdr sidecar "
            "shows it (default on; --no-dem-georef-fix keeps the georeference GDAL reads)."
        ),
    )

    # --- validate ---
    p = subparsers.add_parser(
        "validate",
        parents=[_common()],
        help="Check written MintPy inputs against the Dolphin rasters.",
        description=(
            "Exit status is 1 if any check fails (with --strict, also if one warns). "
            "Directories can come from a run file "
            "(dolphin_dir and out); an option on the command line overrides the file."
        ),
    )
    p.add_argument("runfile", nargs="?", default=None, help="Run file (YAML) written by init.")
    p.add_argument("--dolphin-dir", default=None, help="Dolphin work directory.")
    p.add_argument("--mintpy-dir", default=None, help="MintPy work directory with inputs/.")
    p.add_argument("--report", default=None, help="Write the JSON report here.")
    p.add_argument(
        "--html",
        default=None,
        metavar="REPORT.html",
        help="Write a self-contained static HTML report (summary, checks, metadata manifest).",
    )
    p.add_argument(
        "--sample-pairs",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Run the pixel checks on N evenly spaced pairs only.",
    )
    p.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exit with status 1 also when a check is WARN (default off).",
    )
    _add_zeroed_options(p)  # without a flag, the mode recorded by the loader is reused

    # --- mintpy-config ---
    p = subparsers.add_parser(
        "mintpy-config",
        parents=[_common()],
        help="Write smallbaselineApp.cfg for pre-built inputs.",
        description="mintpy.load.* stay 'auto'; tropospheric delay is off by default.",
    )
    p.add_argument("--mintpy-dir", required=True, help="MintPy work directory.")
    p.add_argument(
        "--out", default=None, help="Output file (default <mintpy-dir>/smallbaselineApp.cfg)."
    )
    p.add_argument("--overwrite", action="store_true", help="Replace an existing file.")

    # --- info ---
    p = subparsers.add_parser(
        "info",
        parents=[_common()],
        help="Summarise a Dolphin work directory.",
        description="Show pairs, dates, grid and Dolphin settings of a work directory.",
    )
    p.add_argument("--dolphin-dir", required=True, help="Dolphin work directory.")
    _add_zeroed_options(p)
    return parser


def _interactive() -> bool:
    """True when both standard input and output are terminals."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def main(args=None):
    """Main CLI entry point."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    for name in PATH_ARGS:
        if getattr(parsed, name, None) is not None:
            setattr(parsed, name, expand(getattr(parsed, name)))

    guided = parsed.command in GUIDED or (parsed.command is None and _interactive())
    if not guided:  # the full-screen interface shows progress itself and owns the screen
        logging.basicConfig(
            level=logging.DEBUG if parsed.debug else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )

    commands = {
        "tui": _cmd_tui,
        "wizard": _cmd_tui,
        "init": _cmd_init,
        "load": _cmd_load,
        "validate": _cmd_validate,
        "mintpy-config": _cmd_mintpy_config,
        "info": _cmd_info,
    }
    if parsed.command is None:
        if _interactive():
            parsed.command = "tui"
            _run(_cmd_tui, parsed)
            return
        parser.print_help()
        sys.exit(EXIT_OK)
    _run(commands[parsed.command], parsed)


@contextlib.contextmanager
def _signals_as_interrupt():
    """Treat SIGTERM and SIGHUP like Ctrl-C inside the block, so that the clean-up runs.

    Handlers can only be set in the main thread. SIGHUP does not exist on Windows, and an
    ignored SIGHUP (``nohup``) stays ignored. The previous handlers are restored.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    signums = [signal.SIGTERM]
    hup = getattr(signal, "SIGHUP", None)
    if hup is not None and signal.getsignal(hup) != signal.SIG_IGN:
        signums.append(hup)

    def interrupt(signum, frame):
        for s in signums:  # a second signal must not stop the clean-up
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt

    previous = {s: signal.signal(s, interrupt) for s in signums}
    try:
        yield
    finally:
        for s, handler in previous.items():  # None: a handler that was not set from Python
            signal.signal(s, signal.SIG_DFL if handler is None else handler)


def _fail(message, code=EXIT_USER_ERROR):
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(code)


def _import_message(exc):
    """Readable text for an ``ImportError`` raised by an optional heavy dependency."""
    top = (getattr(exc, "name", None) or "").split(".")[0]
    if top == "rasterio":
        return RASTERIO_MISSING
    if top == "mintpy":
        return MINTPY_MISSING
    if top in ("textual", "rich"):
        return TEXTUAL_MISSING
    if top == "yaml":
        return "PyYAML is required: mamba install -c conda-forge pyyaml"
    return f"Missing dependency: {exc}"


def exception_message(exc) -> str:
    """One-line text for an exception raised by a command (no traceback)."""
    if isinstance(exc, ImportError):
        return _import_message(exc)
    if isinstance(exc, (ValueError, OSError, RuntimeError)):
        return str(exc)
    return f"unexpected {type(exc).__name__}: {exc} (re-run with --debug for the traceback)"


def _run(func, args):
    """Run a command; map exceptions to a one-line message and an exit status.

    With ``--debug`` the traceback is printed first; the status is still 2.
    """
    try:
        func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(EXIT_INTERRUPTED)
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
            _fail(f"{type(exc).__name__}: {exc}", EXIT_USER_ERROR)
        if isinstance(exc, OutputsExistError):
            _fail(str(exc), EXIT_EXISTS)
        _fail(exception_message(exc))


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------
def terminal_unusable(environ=None, platform=None) -> str | None:
    """Why the terminal cannot run the full-screen interface, or None.

    ``TERM=dumb`` always refuses. An empty or unset ``TERM`` refuses on POSIX systems, where it
    means that no terminal type is known; the Windows consoles (cmd, PowerShell, Windows
    Terminal) do not set it and are driven through the console API, so they are not refused.
    """
    import os

    env = os.environ if environ is None else environ
    plat = sys.platform if platform is None else platform
    term = str(env.get("TERM", "")).strip().lower()
    if term == "dumb":
        return "the terminal type is 'dumb'"
    if not term and not plat.startswith("win"):
        return "the TERM variable is not set"
    return None


def _cmd_tui(args):
    """Start the full-screen interface (needs a terminal)."""
    if not _interactive():
        _fail(
            "the full-screen interface needs an interactive terminal. Use 'dolphin2mintpy init "
            "--dolphin-dir DIR' and 'dolphin2mintpy load run.yaml' in scripts."
        )
    reason = terminal_unusable()
    if reason:
        _fail(TUI_CANNOT_START.format(reason=reason))
    try:
        from dolphin2mintpy.tui import run_tui
    except ImportError as exc:
        _fail(_import_message(exc))
    try:
        code = run_tui()
    except Exception as exc:  # noqa: BLE001 - the screen could not be drawn
        if args.debug:
            traceback.print_exc()
        _fail(TUI_CANNOT_START.format(reason=f"{type(exc).__name__}: {exc}"))
    sys.exit(code)


def _cmd_init(args):
    """Write a run file pre-filled from a Dolphin directory."""
    settings, pre = runconfig.build_settings(args.dolphin_dir, args.mintpy_dir, source=args.source)
    out = Path(args.out)
    path = runconfig.write_run_file(out, settings, overwrite=args.overwrite, detected=pre)
    print(f"Run file written: {path}")
    print(f"Input type: {settings['source']} ({pre['source_reason']})")
    for key in runconfig.LOAD_KEYS:
        if key in settings and key not in ("overwrite", "zeroed", "source", "dolphin_dir", "out"):
            print(f"  {key}: {settings[key]}")
    problem = runconfig.check_load_settings(settings)
    if problem:
        missing = problem.split(" requires ", 1)[1] if " requires " in problem else problem
        print(f"Still to fill in: {missing}")
    if pre["error"]:
        print(f"Note: {pre['error']}")
    print(f"\nNext: edit {path} if needed, then run: dolphin2mintpy load {path}")


def _collect(args, keys):
    """Run-file values overridden by the options that were given on the command line."""
    settings = runconfig.read_run_file(args.runfile) if args.runfile else {}
    given = {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}
    return {**settings, **given}


def _cmd_load(args):
    """Run the one-step loader."""
    from dolphin2mintpy.loader import load

    settings = _collect(args, runconfig.LOAD_KEYS)
    problem = runconfig.check_load_settings(settings)
    if problem:
        _fail(problem)
    kwargs = runconfig.load_kwargs(settings)
    out = kwargs.pop("out_dir")
    dolphin_dir, source = kwargs.pop("dolphin_dir"), kwargs.pop("source")
    with _signals_as_interrupt():
        res = load(dolphin_dir, source, out, **kwargs)

    print(f"\nWrote {res['stack']}")
    print(f"Wrote {res['geometry']}")
    print(f"Wrote {res['manifest']}")
    print(
        f"{res['num_pairs']} pairs, grid {res['shape'][0]} x {res['shape'][1]}, "
        f"{res['seconds']:.1f} s"
    )
    for w in res["warnings"]:
        print(f"WARNING: {w}")
    overridden = getattr(args, "out", None) is not None or getattr(args, "dolphin_dir", None)
    if args.runfile and not overridden:
        target = args.runfile
    else:  # the run file would point validate at the values that --out/--dolphin-dir replaced
        target = f"--dolphin-dir {dolphin_dir} --mintpy-dir {out}"
    print(f"\nNext: dolphin2mintpy validate {target}")


def _cmd_validate(args):
    """Validate written inputs; exit 1 on any FAIL (with --strict, also on a WARN)."""
    import importlib.util

    from dolphin2mintpy.protect import check_not_input, report_inputs
    from dolphin2mintpy.validate import exit_code, format_report, validate

    settings = _collect(args, ("dolphin_dir", "sample_pairs", "strict"))
    mintpy_dir = args.mintpy_dir
    if mintpy_dir is None and args.runfile:
        mintpy_dir = runconfig.read_run_file(args.runfile).get("out")
    if settings.get("dolphin_dir") is None:
        _fail("--dolphin-dir is required (give it as an option or in the run file)")
    if mintpy_dir is None:
        _fail("--mintpy-dir is required (give it as an option, or 'out' in the run file)")
    if importlib.util.find_spec("rasterio") is None:
        _fail(RASTERIO_MISSING)
    for opt, path in (("--dolphin-dir", settings["dolphin_dir"]), ("--mintpy-dir", mintpy_dir)):
        if not Path(path).is_dir():
            _fail(f"{opt} {Path(path).resolve()} is not a directory")
    inputs = None
    for opt, target in (("--report", args.report), ("--html", args.html)):
        if target:
            # a report may not land in the Dolphin directory, a recorded input or MintPy's inputs/
            inputs = inputs or report_inputs(settings["dolphin_dir"], mintpy_dir)
            check_not_input(target, opt, inputs, target_is_dir=False)

    report = validate(
        settings["dolphin_dir"],
        mintpy_dir,
        report_path=args.report,
        sample_pairs=settings.get("sample_pairs"),
        # not the run file value: load may have overridden it; None means the recorded mode
        zeroed=args.zeroed,
        strict=bool(settings.get("strict")),
    )
    print(format_report(report))
    if args.report:
        print(f"\nReport written: {args.report}")
    if args.html:
        from dolphin2mintpy.report_html import write_html

        write_html(args.html, report, Path(mintpy_dir) / "metadata_manifest.json")
        print(f"HTML report written: {args.html}")
    sys.exit(exit_code(report))


def _cmd_mintpy_config(args):
    """Write smallbaselineApp.cfg."""
    from dolphin2mintpy.config import generate_config

    path = generate_config(args.mintpy_dir, args.out, overwrite=args.overwrite)
    print(f"Config written: {path}")
    work_dir = Path(args.mintpy_dir).resolve()
    print(f"\nNext step: smallbaselineApp.py {path.resolve()} --work-dir {work_dir}")


def _cmd_info(args):
    """Summarise a Dolphin work directory."""
    from dolphin2mintpy.dolphin_io import find_products, grid_info, read_dolphin_config

    work = Path(args.dolphin_dir)
    cfg = read_dolphin_config(work)
    prod = find_products(work, zeroed=args.zeroed or "auto")
    grid = grid_info(prod.unw[0])

    dates = prod.dates
    hw = cfg.get("half_window")
    print(f"\n{'-' * 50}\n  Dolphin work directory: {work}\n{'-' * 50}")
    print(f"  Dolphin version:     {cfg.get('dolphin_version') or 'not found'}")
    print(f"  Interferograms:      {prod.num_pairs}")
    print(f"  Dates:               {len(dates)} ({_iso(dates[0])} -> {_iso(dates[-1])})")
    print(f"  Unwrapped files:     {'zeroed variants' if prod.zeroed else 'standard'}")
    print(f"  Grid (L x W):        {grid.length} x {grid.width}")
    print(f"  Geometry:            {'geocoded' if grid.is_geocoded else 'radar'}")
    if grid.epsg:
        print(f"  EPSG:                {grid.epsg}")
    print(f"  Strides (y, x):      {_pair(cfg['strides'])}")
    print(f"  Half window (y, x):  {_pair(hw)}")
    print(f"  Network:             {_text(cfg['network'].get('network_type'))}")
    print(f"  Wavelength:          {_text(cfg.get('wavelength'))}")
    print(f"  Bounds:              {_text(cfg.get('bounds'))}")
    print(f"  Input SLC files:     {len(cfg.get('cslc_file_list') or [])}")
    print(f"{'-' * 50}\n")


def _iso(date) -> str:
    """``YYYYMMDD`` as ``YYYY-MM-DD``."""
    d = str(date)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 and d.isdigit() else d


def _pair(value) -> str:
    """``(y, x)`` pair as ``y, x``; ``not set`` for a missing value."""
    if value is None:
        return "not set"
    return ", ".join(str(v) for v in value)


def _text(value) -> str:
    return "not set" if value is None else str(value)


def _get_version():
    """Get package version string."""
    try:
        from dolphin2mintpy import __version__

        return __version__
    except ImportError:
        return "unknown"


if __name__ == "__main__":
    main()
