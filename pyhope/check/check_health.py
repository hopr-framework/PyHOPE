#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of PyHOPE
#
# Copyright (c) 2024-2026 Numerics Research Group, University of Stuttgart, Prof. Andrea Beck
#
# PyHOPE is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# PyHOPE is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# PyHOPE. If not, see <http://www.gnu.org/licenses/>.

# ==================================================================================================================================
# Mesh generation library
# ==================================================================================================================================
# ----------------------------------------------------------------------------------------------------------------------------------
# Standard libraries
# ----------------------------------------------------------------------------------------------------------------------------------
import json
import urllib.request
from dataclasses import dataclass
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from typing import Optional
# ----------------------------------------------------------------------------------------------------------------------------------
# Third-party libraries
# ----------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------
# Local imports
# ----------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------
# Local definitions
# ----------------------------------------------------------------------------------------------------------------------------------
# ==================================================================================================================================


@dataclass(frozen=True, slots=True)
class PackageReason:
    name: str
    spec: SpecifierSet


def PyPIVersion(package: str, timeout: int = 10) -> Optional[Version]:
    """ Query PyPI JSON API for the latest version

        Returns:
            Optional[Version]: Version string
    """
    url = f"https://pypi.org/pypi/{package}/json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.load(resp)
            info = data.get('info', {})
            return Version(info.get('version'))
    except Exception:  # pragma: no cover
        return None


def _ParseVersion(text: str) -> Optional[Version]:
    """ Find a semver-like version in arbitrary text

        Returns:
            Optional[Version]: Version string
    """
    # Standard libraries -----------------------------------
    from re import search
    from packaging.version import Version
    # ------------------------------------------------------
    if not text:
        return None

    # Prefer to capture numeric version before a "-git" marker
    # > Example: "4.14.0-git-8425b99f0" -> capture "4.14.0"
    m = search(r"\bv?(\d+(?:\.\d+){0,3})(?=-git\b)", text)
    if m:
        try:
            return Version(m.group(1))
        except Exception:  # pragma: no cover
            return None

    # Fallback: capture semver-like token including -rc / +build etc.
    # > Example: "v1.2.3-rc1", "1.2.3+build.1"
    m = search(r"\bv?(\d+(?:\.\d+){0,3}(?:[-_a-zA-Z0-9+.]+)?)\b", text)
    if m:
        try:
            return Version(m.group(1))
        except Exception:  # pragma: no cover
            return None

    return None


def GmshVersion() -> tuple[Version | bool | None, str | None]:
    """ Query the local system for the Gmsh version

        Returns:
            tuple: (version, package)
    """
    # Standard libraries -----------------------------------
    import re
    import shutil
    import subprocess
    # ------------------------------------------------------
    path = shutil.which('gmsh')
    # ver: Version | bool | None = None
    pac: str | None = None

    if path:
        try:
            p   = subprocess.run([path, '--info'], capture_output=True, text=True, timeout=5, check=True)
            raw = (p.stdout or '') + "\n" + (p.stderr or '')
            # Parse version from the Version line if present
            # v   = _ParseVersion(raw)
            # if v:
            #     ver = v
            # Parse Packaged by: <who>
            m   = re.search(r'Packaged by\s*:\s*(.+)', raw, flags=re.IGNORECASE)
            if m:
                pac = str(m.group(1).strip())
        except Exception:  # pragma: no cover
            pass

    # If no version found yet, try generic flags
    ver = DependencyVersion('gmsh')

    # Finalize fields and return
    if not ver:  # pragma: no cover
        ver = None
    if not pac:  # pragma: no cover
        pac = None
    return ver, pac


def ParaViewVersion() -> Optional[Version | bool]:
    """ Query the local system for the ParaView version

        Returns:
            Optional[Version | bool]: Version, True (installed, unknown version) or None (not installed)
    """
    # Standard libraries -----------------------------------
    import os
    import shutil
    import subprocess
    # ------------------------------------------------------
    # Try Python metadata first (near-instant)
    v = _PackageInstalledVersion('paraview')
    if isinstance(v, Version):
        return v

    # Try headless binaries (fast)
    for cmd in ('pvpython', 'pvbatch', 'paraview'):
        path = shutil.which(cmd)
        if path is None:
            continue

        # pvpython crashes in MPI_Init when OpenMPI fails to load the ROCm accelerator
        env = {**os.environ, 'OMPI_MCA_accelerator': 'null'}
        p   = subprocess.run([path, '--version'], capture_output=True, text=True, timeout=5, check=True, env=env)
        ver = _ParseVersion((p.stdout or '') + "\n" + (p.stderr or ''))
        return ver or True

    return None


def DependencyVersion(program: str) -> Optional[Version | bool]:
    """ Query the local system for the version of a dependency

        Returns:
            Optional[Version | bool]: Version string or install status
    """
    # Standard libraries -----------------------------------
    import shutil
    import subprocess
    # ------------------------------------------------------
    path = shutil.which(program)

    # Try common version flags. Some executables print version to stdout, others to stderr
    if path:
        for flag in ('--version', '-V', 'version', '-v'):
            try:
                p = subprocess.run([path, flag], capture_output=True, text=True, timeout=5, check=True)
            except Exception:
                continue

            out = (p.stdout or '') + "\n" + (p.stderr or '')
            ver = _ParseVersion(out)
            if ver:
                return ver

        # Found dependency but failed to parse version
        return True
    return None


def DependencyHealth(program: str,
                     version: Version | bool | None,
                     status:  Optional[str] = None,
                     info:    Optional[str] = None) -> None:
    """ Print the dependency health
    """
    # Local imports ----------------------------------------
    import pyhope.output.output as hopout
    # ------------------------------------------------------

    if version:
        if isinstance(version, Version):
            status = status if status is not None else hopout.Symbols.OK
            hopout.printtest(f'{program} found [v{version}]'      + ('' if info is None else info), status)
        else:  # pragma: no cover
            status = status if status is not None else hopout.Symbols.WARN
            hopout.printtest(f'{program} found [unknown version]' + ('' if info is None else info), status)
    else:
        status = status if status is not None else hopout.Symbols.WARN
        hopout.printtest(f'{program} not installed' + ('' if info is None else info), status)


def _PackageInstalledVersion(package: str) -> Optional[Version]:
    """ Query the local system for the version of a Python package

        Returns:
            Optional[Version]: Version string
    """
    # Standard libraries -----------------------------------
    import importlib
    from importlib import metadata as importlib_metadata
    from packaging.version import Version
    # ------------------------------------------------------
    # Try distribution metadata first (package name as on PyPI)
    try:
        v = importlib_metadata.version(package)
        return Version(v)
    except Exception:
        pass

    # Fallback: try importing top-level module and reading __version__
    try:
        mod = importlib.import_module(package)
        v = getattr(mod, '__version__', None) or getattr(mod, 'version', None) or getattr(mod, 'release', None)
        if v:
            try:
                return Version(str(v))
            except Exception:  # pragma: no cover
                return None
    except Exception:  # pragma: no cover
        pass

    return None


def _PackageExtractName(package: str) -> str:
    """ Extract the clean package name from a dependency string
    """
    try:
        # packaging.Requirement will handle extras and environment markers
        return Requirement(package).name
    except Exception:  # pragma: no cover
        # If parsing fails, fall back to a simple split at first space or semicolon
        return package.split(maxsplit=1)[0].split(';', maxsplit=1)[0].split('(', maxsplit=1)[0].strip()


def _PackageExtractRequirement(p_str: str) -> tuple[str, Optional[str]]:
    """ Extract name and version specifier from a dependency string
    """
    try:
        req = Requirement(p_str)
        return req.name, str(req.specifier) if req.specifier else None
    except Exception:  # pragma: no cover
        name = p_str.split(maxsplit=1)[0].split(';', maxsplit=1)[0].split('(', maxsplit=1)[0].strip()
        return name, None


def PackageHealth(   pkg:      str,
                     version:  Version | None,
                     pypiver:  Version | None,  # noqa: E272
                     optional: Optional[bool] = False,
                     reason:   Optional['PackageReason'] = None,
                 ) -> None:
    # Local imports ----------------------------------------
    import pyhope.output.output as hopout
    # ------------------------------------------------------
    if pypiver and version:
        try:
            if version >= pypiver:
                hopout.printtest(f'{pkg} [v{version}] is up-to-date',                  hopout.Symbols.OK)
            else:
                hopout.printtest(f'{pkg} [v{version}] is outdated (PyPI: v{pypiver})', hopout.Symbols.WARN)
                if reason and (version in reason.spec) and (pypiver not in reason.spec):
                    hopout.routine(f' {hopout.Symbols.INFO} constrained by {reason.name} ({reason.spec})')
        except Exception:  # pragma: no cover
            hopout.printtest(f'{pkg} [v{version}] is installed (PyPI: v{pypiver}) -- unable to compare reliably', hopout.Symbols.WARN)  # noqa: E501
    elif version:  # pragma: no cover
        hopout.printtest(f'{pkg} [v{version}] is installed (PyPI info unavailable)', hopout.Symbols.WARN)  # noqa: E501
    else:  # pragma: no cover
        symbol = hopout.Symbols.ERR if optional is False else hopout.Symbols.INFO
        hopout.printtest(f'{pkg} (PyPI: v{pypiver}) is not installed', symbol)


def PythonHealth(program: str) -> None:
    """ Print the Python interpreter version
    """
    # Standard libraries -----------------------------------
    import platform
    import sys
    from importlib import metadata as importlib_metadata
    # Local imports ----------------------------------------
    import pyhope.output.output as hopout
    # ------------------------------------------------------

    version = platform.python_version()
    info    = f' ({platform.python_implementation()}'
    # Lazy imports (PEP 810) exist from Python 3.15 onwards
    if hasattr(sys, 'get_lazy_imports'):
        info += f', lazy imports: {sys.get_lazy_imports()}'
    info   += ')'

    # Compare against Requires-Python of the installed distribution
    try:
        requires = importlib_metadata.metadata(program).get('Requires-Python')
        # Accept pre-releases (e.g. 3.15.0b4) explicitly, independent of the packaging version
        supported = None if not requires else SpecifierSet(requires).contains(version, prereleases=True)
    except Exception:  # pragma: no cover
        requires, supported = None, None

    if supported is False:  # pragma: no cover
        hopout.printtest(f'Python [v{version}]{info} is not supported (requires {requires})', hopout.Symbols.ERR)
    else:
        hopout.printtest(f'Python [v{version}]{info}', hopout.Symbols.OK)


def CheckHealth() -> None:
    """ Internal health check
    """
    # Standard libraries -----------------------------------
    import subprocess
    from importlib import metadata as importlib_metadata
    from concurrent.futures import ThreadPoolExecutor
    # Local imports ----------------------------------------
    import pyhope.output.output as hopout
    from pyhope.common.common_vars import Common
    # ------------------------------------------------------

    common  = Common()
    program = common.program
    symbols = hopout.Symbols

    # Try to read the installed distribution metadata
    try:
        dist = importlib_metadata.distribution(program)
        pkgs = dist.requires or []
    except importlib_metadata.PackageNotFoundError:  # pragma: no cover
        # Fallback: try metadata() api to read Requires-Dist directly
        try:
            meta = importlib_metadata.metadata(program)
            # metadata.get_all returns a sequence of Requires-Dist entries if present
            pkgs = list(meta.get_all('Requires-Dist') or [])
        except Exception:
            pkgs = []

    # Map requirements to their constraints and origins
    pkg_reasons = {}
    for p in pkgs:
        name, spec = _PackageExtractRequirement(p)
        if spec:
            pkg_reasons[name] = PackageReason(name=program, spec=SpecifierSet(str(spec)))

        # Also check requirements of installed dependencies to find downstream constraints
        dep_name = _PackageExtractName(p)
        if _PackageInstalledVersion(dep_name):
            try:
                for dep in (importlib_metadata.requires(dep_name) or []):
                    sub_name, sub_spec = _PackageExtractRequirement(dep)
                    if sub_spec:
                        pkg_reasons[sub_name] = PackageReason(name=dep_name, spec=SpecifierSet(str(sub_spec)))
            except Exception:
                pass

    # Filter for required packages
    deps = [p               for p in pkgs if len(p.split(';')) == 1]  # noqa: E272
    # For optional dependencies, split the first part
    opts = [p.split(';')[0] for p in pkgs if len(p.split(';')) >  1]  # noqa: E272

    all_pkg_names = sorted(set([program] + [_PackageExtractName(p) for p in deps + opts]))

    # Fetch all versions in parallel
    with ThreadPoolExecutor(max_workers=10) as executor:
        # Submit binary checks
        gmsh_future  = executor.submit(GmshVersion)
        para_future  = executor.submit(ParaViewVersion)

        # Query PyPI for all packages
        pypi_results = list(executor.map(PyPIVersion, all_pkg_names))
        pypi_map     = dict(zip(all_pkg_names, pypi_results, strict=True))

        # Display system and packages sections
        hopout.small_banner('System')
        PackageHealth(common.program, Version(common.version), pypi_map.get(program))
        PythonHealth(program)

        hopout.info('')
        hopout.small_banner('Packages')

        if not pkgs:  # pragma: no cover
            print(hopout.warn(f'Could not discover declared Python requirements for {program}.'))
            print(hopout.warn( 'If you are running from a source checkout, install the package first (pip install -e .) to ' +
                               'enable requirement checks.'))

        for pack in sorted(deps):
            pkg     = _PackageExtractName(pack)
            pkgver  = _PackageInstalledVersion(pkg)
            PackageHealth(pkg, pkgver, pypi_map.get(pkg), reason=pkg_reasons.get(pkg))

        if len(opts):
            hopout.info('')
            hopout.info('Optional Packages:')
            for pack in sorted(opts):
                pkg     = _PackageExtractName(pack)
                pkgver  = _PackageInstalledVersion(pkg)
                PackageHealth(pkg, pkgver, pypi_map.get(pkg), optional=True, reason=pkg_reasons.get(pkg))

        # Collect binary results
        gmshv, gmshp = gmsh_future.result()

    hopout.info('')
    hopout.small_banner('Dependencies')

    # For Gmsh, also check the packager
    if gmshp is not None and gmshp.strip() == 'NRG':
        gmshi = ' (packaged by NRG)'
        gmshs = symbols.OK
    else:  # pragma: no cover
        gmshi = ' (packaged externally)'
        gmshs = symbols.WARN

    DependencyHealth('Gmsh'    , version=gmshv,  status=gmshs, info=gmshi)
    # Warn if we know that Gmsh doesn't contain the serendipity fix
    if gmshp is not None and gmshp.strip() != 'NRG':  # pragma: no cover
        print(hopout.warn('Detected Gmsh package misses serendipity fix. ' +
                          'For compatibility, replace with the updated NRG version'))

    try:
        DependencyHealth('ParaView', version=para_future.result(), info=' (optional)')
    except subprocess.SubprocessError:
        hopout.printtest('ParaView [crashed] (optional)', symbols.WARN)
