#!/opt/python/cp310-cp310/bin/python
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
import os
import sys
import build  # ty: ignore [import-not-found]
import contextlib
# import errno
import multiprocessing
import pathlib
import platform
import re
import shutil
import subprocess
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Optional, Final, cast
# ==================================================================================================================================

# Output some runtime information
print('Python version:', sys.version)


def print_header(title: str) -> None:
    """ Prints a nicely formatted header with a title
    """
    header_line = '=' * 80
    print(f'\n{header_line}\n{title:^80}\n{header_line}')


def print_step(step_description: str) -> None:
    """ Prints a step description in a consistent format
    """
    print(f'➤ {step_description}')


# Helper function for version checks
def get_latest_version(fetch_fn: Callable, name: str, fallback: str) -> str:
    """ Updates a vresion string
    """
    try:
        version = fetch_fn()
        if version:
            print_step(f' {name:<13} → resolved: {version}' + ('' if version == fallback else f' (from {fallback})'))
            return version
    except Exception as exc:
        print_step(f' {name:<13} → version check failed ({exc}), using fallback: {fallback}')
    return fallback


# Helper function for downloads
def download(url: str, dir: str) -> str:
    file = os.path.join(dir, os.path.basename(url))
    print_step(f'Downloading: {url} to {file}')
    urllib.request.urlretrieve(url, file)
    return file


# Helper function to extract .tar.gz files
def extract(file: str, dir: str) -> None:
    print_step(f'Extracting: {file} to {dir}')
    if file.endswith(('.tar.gz', '.tgz')):
        mode = 'r:gz'
    elif file.endswith('.tar.xz'):
        mode = 'r:xz'
    # elif file.endswith('.zip'):
    #     subprocess.call(['unzip', '-j', file])
    #     return None
    else:
        raise ValueError(f'Unsupported archive format: {file}')

    with tarfile.open(file, mode) as tar:
        tar.extractall(path=dir)


# Helper function to configure and build software
def configure(configure_cmd: list, cwd: Optional[str] = None, env: Optional[dict] = None) -> None:
    cwd = cwd or os.getcwd()

    # Run the configure script ...
    configure_path = os.path.join(cwd, 'configure')
    if os.path.isfile(configure_path) or configure_cmd[0] == 'cmake' or configure_cmd[0] == 'meson':
        print_step(f'Configuring with: {configure_cmd}')
        subprocess.run(configure_cmd, check=True, cwd=cwd, env=env, stderr=sys.stderr, stdout=sys.stdout)

    else:
        print('Unknown configure command')
        sys.exit(1)


def compile(install_cmd: Optional[list] = None, ncores: int = 1, cwd: Optional[str] = None, env: Optional[dict] = None) -> None:
    # Build the software
    build_dir = cwd or os.getcwd()
    if install_cmd and install_cmd[0] == 'cmake' and os.path.isfile(os.path.join(build_dir, 'CMakeCache.txt')):
        print_step(f'Building with cmake ({ncores} cores)')
        subprocess.run(['cmake', '--build', build_dir, '-j', str(ncores)],
                       check=True,
                       cwd=cwd,
                       env=env,
                       stderr=sys.stderr,
                       stdout=sys.stdout)
        print_step('Installing with cmake...')
        subprocess.run(install_cmd,
                       check=True,
                       cwd=cwd,
                       env=env,
                       stderr=sys.stderr,
                       stdout=sys.stdout)
        return

    print_step(f'Building with {ncores} cores')
    subprocess.run(['make', f'-j{ncores}'], check=True, cwd=cwd, env=env, stderr=sys.stderr, stdout=sys.stdout)

    # Run the install command if provided
    if install_cmd:
        print_step('Installing...')
        subprocess.run(install_cmd, check=True, cwd=cwd, stderr=sys.stderr, stdout=sys.stdout)


# Get systemc architecture
arch = platform.machine()

# Define paths
WORK_DIR     = '/io'
BUILD_DIR    = os.path.join(WORK_DIR, 'build')
INSTALL_DIR  = os.path.join(WORK_DIR, 'gmsh_install')
NINJA_DIR    = os.path.join(BUILD_DIR, 'ninja')
# Doxygen_DIR  = os.path.join(WORK_DIR, 'doxygen')

# HDF5
HDF5_DIR     = os.path.join(WORK_DIR, 'hdf5')
HDF5_VERSION = '2.3.0'

# zlib
ZLIB_DIR     = os.path.join(WORK_DIR, 'zlib')
ZLIB_VERSION = '1.4'
ZLIB_URL     = ('madler', 'zlib')

# minizip-ng
# MINIZIP_DIR     = os.path.join(WORK_DIR, 'minizip-ng')
# MINIZIP_VERSION = '4.0.7'
# MINIZIP_URL     = ('zlib-ng', 'minizip-ng')

# TK
TK_DIR       = os.path.join(WORK_DIR, 'tk')
TK_VERSION   = '9.1.0'
# TK_URL       = ('https://sourceforge.net/projects/tcl/files/Tcl/', r'href="[^"]+/Tcl/(\d+\.\d+\.\d+)/"')

# TCL
TCL_DIR      = os.path.join(WORK_DIR, 'tcl')
TCL_VERSION  = '9.1.0'
# TCL_URL      = ('https://sourceforge.net/projects/tcl/files/Tcl/', r'href="[^"]+/Tcl/(\d+\.\d+\.\d+)/"')

# CGNS
CGNS_DIR     = os.path.join(WORK_DIR, 'CGNS')
CGNS_VERSION = 'v4.5.2'
CGNS_URL     = ('CGNS', 'CGNS', 'v')

# OpenCASCADE
OCC_DIR      = os.path.join(WORK_DIR, 'occt')
OCC_VERSION  = 'V8_0_2'
# OCC_URL      = ('Open-Cascade-SAS', 'OCCT', 'V')

# FreeType
FREETYPE_VERSION = '2.15.0'
FREETYPE_DIR     = os.path.join(WORK_DIR, 'freetype')
FREETYPE_URL     = ('freetype', 'freetype2')

# libXFT
LIBXFT_DIR     = os.path.join(WORK_DIR, 'libxft')
LIBXFT_VERSION = '2.3.9'
LIBXFT_URL     = ('https://xorg.freedesktop.org/releases/individual/lib/', r'libXft-(\d+\.\d+\.\d+)\.tar')

# libPNG
LIBPNG_DIR     = os.path.join(WORK_DIR, 'libpng')
LIBPNG_VERSION = '1.6.59'
LIBPNG_URL     = ('glennrp', 'libpng')

# libJPEG
LIBJPEG_TURBO_DIR     = os.path.join(WORK_DIR, 'libjpeg-turbo')
LIBJPEG_TURBO_VERSION = '3.2.2'
LIBJPEG_TURBO_URL     = ('libjpeg-turbo', 'libjpeg-turbo')

# FLTK
FLTK_DIR     = os.path.join(WORK_DIR, 'fltk')
FLTK_VERSION = '1.4.5'
# FLTK_VERSION = '1.4.0'  # Currently broken, produces segfault
# FLTK_URL     = ('fltk', 'fltk', '', r'^release-1\.3\.')
FLTK_URL     = ('fltk', 'fltk')

# gperf
GPERF_VERSION = "3.3"
GPERF_URL     = ('https://ftp.gnu.org/pub/gnu/gperf/', r'gperf-(\d+\.\d+)\.tar')

# Fontconfig
FONTCONFIG_VERSION = '2.18.4'
FONTCONFIG_DIR     = os.path.join(WORK_DIR, 'fontconfig')
FONTCONFIG_URL     = ('https://www.freedesktop.org/software/fontconfig/release/', r'fontconfig-(\d+\.\d+\.\d+)\.tar')

# GLU
# GLU_DIR      = os.path.join(WORK_DIR, 'glu')
# GLU_VERSION  = '9.0.3'

# Gmsh
GMSH_VERSION = '5.0.0'
GMSH_PATCH   = '1'
GMSH_FULLVER = f'{GMSH_VERSION}.post{GMSH_PATCH}' if GMSH_PATCH else GMSH_VERSION  # ty: ignore[redundant-condition]
GMSH_STRING  = 'gmsh_{}'.format(GMSH_VERSION.replace('.', '_'))
GMSH_DIR     = os.path.join(WORK_DIR, 'gmsh')
GMSH_URL     = ('https://gmsh.info/src/', r'gmsh-(\d+\.\d+\.\d+)-source')

# Gitlab "python-gmsh" access
LIB_GITLAB   = 'gitlab.iag.uni-stuttgart.de'
# LIB_PROJECT  = 'libs/python-gmsh'
LIB_PROJECT  = '797'


# Determine the number of available cores and leave 2 for other tasks
total_cores  = multiprocessing.cpu_count()
build_cores  = max(total_cores - 2, 1)


# ------------------------------------------------------------------------
# Version checks
# ------------------------------------------------------------------------
_ATOM_NS: Final[dict] = {'atom': 'http://www.w3.org/2005/Atom'}


def _atom_tags(owner: str, repo: str) -> list[str]:
    """ Fetch all release tags from public GitHub Atom feed
    """
    url = f'https://github.com/{owner}/{repo}/releases.atom'
    with urllib.request.urlopen(url, timeout=10) as resp:
        tree = ET.parse(resp)

    entries = tree.findall('atom:entry/atom:id', _ATOM_NS)
    if not entries:
        raise ValueError(f'No releases found in Atom feed for {owner}/{repo}')

    return [cast(str, e.text).rsplit('/', 1)[-1] for e in entries]


def _parse_version(tag: str) -> Optional[str]:
    """ Extract a dotted version number from any tag format, ignoring pre-releases
    """
    if re.search(r'(rc|alpha|beta|pre)\d*', tag, re.IGNORECASE):
        return None

    nums = re.findall(r'\d+', tag)
    return '.'.join(nums) if nums else None


def _scrape_latest(url: str, pattern: str) -> str:
    """ Scrape a plain HTML index page and return the highest version matching pattern
    """
    with urllib.request.urlopen(url, timeout=10) as resp:
        html = resp.read().decode()

    versions = re.findall(pattern, html)
    if not versions:
        raise ValueError(f'No versions found at {url}')

    return max(versions, key=lambda v: list(map(int, v.split('.'))))


def _github_latest_tag(owner: str, repo: str, prefix: str = '', tag_filter: Optional[str] = None) -> str:
    """ Return the latest stable version as a dotted string, with optional prefix
    """
    for tag in _atom_tags(owner, repo):
        if tag_filter and not re.match(tag_filter, tag):
            continue

        version = _parse_version(tag)
        if version:
            return f'{prefix}{version}'

    raise ValueError(f'No stable release found for {owner}/{repo}')


# ------------------------------------------------------------------------
# Update all version strings
# ------------------------------------------------------------------------
print_header('RESOLVING DEPENDENCY VERSIONS...')
# HDF5_VERSION needs to match h5py - do not automatically update
ZLIB_VERSION          = get_latest_version(lambda: _github_latest_tag (*ZLIB_URL          )                 , 'zlib'         , ZLIB_VERSION)           # noqa: E211, E501
# MINIZIP_VERSION       = get_latest_version(lambda: _github_latest_tag (*MINIZIP_URL       )                 , 'minizip-ng'   , MINIZIP_VERSION)        # noqa: E211, E501
# TCL_VERSION           = get_latest_version(lambda: _scrape_latest     (*TK_URL           )                  , 'TCL'          , TCL_VERSION)            # noqa: E211, E501
# TK_VERSION            = get_latest_version(lambda: _scrape_latest     (*TCL_URL          )                  , 'TK'           , TK_VERSION)             # noqa: E211, E501
CGNS_VERSION          = get_latest_version(lambda: _github_latest_tag (*CGNS_URL         )                  , 'CGNS'         , CGNS_VERSION)           # noqa: E211, E501
# OCC_VERSION           = get_latest_version(lambda: _github_latest_tag (*OCC_URL          ).replace('.', '_'), 'OpenCascade'  , OCC_VERSION)            # noqa: E211, E501
FREETYPE_VERSION      = get_latest_version(lambda: _github_latest_tag (*FREETYPE_URL     )                  , 'FreeType'     , FREETYPE_VERSION)       # noqa: E211, E501
LIBXFT_VERSION        = get_latest_version(lambda: _scrape_latest     (*LIBXFT_URL       )                  , 'LibXFT'       , LIBXFT_VERSION)         # noqa: E211, E501
LIBPNG_VERSION        = get_latest_version(lambda: _github_latest_tag (*LIBPNG_URL       )                  , 'LibPNG'       , LIBPNG_VERSION)         # noqa: E211, E501
LIBJPEG_TURBO_VERSION = get_latest_version(lambda: _github_latest_tag (*LIBJPEG_TURBO_URL)                  , 'LibJPEG-TURBO', LIBJPEG_TURBO_VERSION)  # noqa: E211, E501
FLTK_VERSION          = get_latest_version(lambda: _github_latest_tag (*FLTK_URL         )                  , 'FLTK'         , FLTK_VERSION)           # noqa: E211, E501
GPERF_VERSION         = get_latest_version(lambda: _scrape_latest     (*GPERF_URL        )                  , 'gperf'        , GPERF_VERSION)          # noqa: E211, E501
# FONTCONFIG_VERSION    = get_latest_version(lambda: _scrape_latest     (*FONTCONFIG_URL   )                  , 'FontConfig'   , FONTCONFIG_VERSION)     # noqa: E211, E501

GMSH_VERSION          = get_latest_version(lambda: _scrape_latest     (*GMSH_URL         )                  , 'Gmsh'         , GMSH_VERSION)           # noqa: E211, E501
GMSH_FULLVER          = f"{GMSH_VERSION}.post{GMSH_PATCH}" if GMSH_PATCH else GMSH_VERSION  # ty: ignore[redundant-condition]
GMSH_STRING           = 'gmsh_{}'.format(GMSH_VERSION.replace('.', '_'))


# ------------------------------------------------------------------------
# Install Ninja via pip
# ------------------------------------------------------------------------
def install_ninja() -> None:
    print_header('INSTALLING NINJA...')

    if os.path.exists(NINJA_DIR):
        shutil.rmtree(NINJA_DIR)
    os.makedirs(NINJA_DIR, exist_ok=True)

    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--target', NINJA_DIR, 'ninja'],
        check=True,
        stderr=sys.stderr,
        stdout=sys.stdout,
    )

    ninja_bin = os.path.join(NINJA_DIR, 'bin')
    ninja_exe = shutil.which('ninja', path=ninja_bin) or os.path.join(ninja_bin, 'ninja')
    os.environ['PATH'] = f'{os.path.dirname(ninja_exe)}{os.pathsep}{os.environ.get("PATH", "")}'
    os.environ['CMAKE_MAKE_PROGRAM'] = ninja_exe
    print_step(f'Ninja installed at: {ninja_exe}')


# ------------------------------------------------------------------------
# Clean any previous build artifacts
# ------------------------------------------------------------------------
def clean() -> None:
    print_header('CLEANING UP PREVIOUS BUILD ARTIFACTS...')

    shutil.rmtree(BUILD_DIR,         ignore_errors=True)
    shutil.rmtree(INSTALL_DIR,       ignore_errors=True)
    # All libraries
    shutil.rmtree(ZLIB_DIR,          ignore_errors=True)
    # shutil.rmtree(MINIZIP_DIR,       ignore_errors=True)
    shutil.rmtree(HDF5_DIR,          ignore_errors=True)
    shutil.rmtree(TCL_DIR,           ignore_errors=True)
    shutil.rmtree(TK_DIR,            ignore_errors=True)
    shutil.rmtree(CGNS_DIR,          ignore_errors=True)
    shutil.rmtree(OCC_DIR,           ignore_errors=True)
    shutil.rmtree(FREETYPE_DIR,      ignore_errors=True)
    shutil.rmtree(LIBJPEG_TURBO_DIR, ignore_errors=True)
    shutil.rmtree(LIBPNG_DIR,        ignore_errors=True)
    shutil.rmtree(LIBXFT_DIR,        ignore_errors=True)
    shutil.rmtree(FLTK_DIR,          ignore_errors=True)
    shutil.rmtree(FONTCONFIG_DIR,    ignore_errors=True)
    shutil.rmtree(GMSH_DIR,          ignore_errors=True)
    # Python dist
    DIST_DIR = os.path.join(WORK_DIR, 'dist')
    EGG_DIR  = os.path.join(WORK_DIR, 'gmsh.egg-info')
    shutil.rmtree(DIST_DIR,          ignore_errors=True)
    shutil.rmtree(EGG_DIR,           ignore_errors=True)
    # Python wheel
    with contextlib.suppress(OSError):
        os.remove(os.path.join(WORK_DIR, 'dist', f'gmsh-{GMSH_FULLVER}-py3-none-any.whl'))

    os.makedirs(BUILD_DIR,   exist_ok=True)
    os.makedirs(INSTALL_DIR, exist_ok=True)


# ------------------------------------------------------------------------
# Build zlib (Static)
# ------------------------------------------------------------------------
def build_zlib() -> None:
    print_header('BUILDING ZLIB...')

    url  = f'https://github.com/madler/zlib/releases/download/v{ZLIB_VERSION}/zlib-{ZLIB_VERSION}.tar.xz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    zlib_src_dir   = os.path.join(BUILD_DIR, f'zlib-{ZLIB_VERSION}')
    zlib_build_dir = os.path.join(zlib_src_dir, 'build')
    os.makedirs(zlib_build_dir, exist_ok=True)
    conf_cmd = [ 'cmake',
                 '-G', 'Ninja',
                 f'-DCMAKE_INSTALL_PREFIX={ZLIB_DIR}',
                 '-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
                 '-DBUILD_SHARED_LIBS=OFF',
                 '-DZLIB_BUILD_EXAMPLES=OFF',
                 zlib_src_dir
               ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']   = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'

    build_cmd = ['cmake', '--install', zlib_build_dir, '--prefix', ZLIB_DIR]

    if os.path.exists(ZLIB_DIR):
        shutil.rmtree(ZLIB_DIR)

    configure(conf_cmd,              env=conf_env, cwd=zlib_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=zlib_build_dir)


# ------------------------------------------------------------------------
# Build minizip-ng (static)
# ------------------------------------------------------------------------
# def build_minizip() -> None:
#     print_header('BUILDING MINIZIP-NG...')
#
#     url  = f'https://github.com/zlib-ng/minizip-ng/archive/refs/tags/{MINIZIP_VERSION}.tar.gz'
#     file = download(url, BUILD_DIR)
#     extract(file, BUILD_DIR)
#
#     minizip_src_dir = os.path.join(BUILD_DIR, f'minizip-ng-{MINIZIP_VERSION}')
#     conf_cmd = [ 'cmake',
#                  '-G', 'Ninja',
#                  '-DCMAKE_INSTALL_PREFIX={}'.format(MINIZIP_DIR),
#                  '-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
#                  '-DBUILD_SHARED_LIBS=OFF',
#                  '-DMZ_FETCH_LIBS=OFF',
#                  '-DMZ_ZLIB=ON',
#                  '-DZLIB_ROOT={}'.format(ZLIB_DIR),
#                  '-DMZ_BZIP2=OFF',
#                  '-DMZ_LZMA=OFF',
#                  '-DMZ_ZSTD=OFF',
#                  '-DMZ_OPENSSL=OFF',
#                  '-DMZ_LIBBSD=OFF',
#                  '-DMZ_BUILD_TESTS=OFF',
#                  '.',
#                ]
#     conf_env = os.environ.copy()
#     conf_env['CFLAGS']          = '-O2 -flto -fPIC'
#     conf_env['CXXFLAGS']        = '-O2 -flto -fPIC'
#     conf_env['PKG_CONFIG_PATH'] = os.path.join(ZLIB_DIR, 'lib', 'pkgconfig')
#
#     build_cmd = ['ninja', 'install']
#
#     if os.path.exists(MINIZIP_DIR):
#         shutil.rmtree(MINIZIP_DIR)
#
#     configure(conf_cmd,              env=conf_env, cwd=minizip_src_dir)
#     compile( build_cmd, build_cores, env=conf_env, cwd=minizip_src_dir)


# ------------------------------------------------------------------------
# Build HDF5 (Static)
# ------------------------------------------------------------------------
def build_hdf5() -> None:
    print_header('BUILDING HDF5...')

    os.makedirs(BUILD_DIR, exist_ok=True)

    url  = ( f'https://github.com/HDFGroup/hdf5/releases/download/{HDF5_VERSION}/'
             f'hdf5-{HDF5_VERSION}.tar.gz')
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    hdf5_src_dir   = os.path.join(BUILD_DIR, f'hdf5-{HDF5_VERSION}')
    hdf5_build_dir = os.path.join(hdf5_src_dir, 'build')
    os.makedirs(hdf5_build_dir, exist_ok=True)

    conf_cmd = [
        'cmake', hdf5_src_dir,
        '-G', 'Ninja',
        f'-DCMAKE_INSTALL_PREFIX={HDF5_DIR}',
        '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
        '-DBUILD_SHARED_LIBS=OFF',
        '-DHDF5_BUILD_CPP_LIB=OFF',
        '-DHDF5_BUILD_FORTRAN=OFF',
        '-DHDF5_BUILD_HL_LIB=OFF',
        '-DHDF5_BUILD_TOOLS=OFF',
        '-DHDF5_BUILD_EXAMPLES=OFF',
        '-DBUILD_TESTING=OFF',
        '-DHDF5_ENABLE_ZLIB_SUPPORT=ON',
        f'-DZLIB_ROOT={ZLIB_DIR}',
    ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS'  ] = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'

    build_cmd = ['cmake', '--install', hdf5_build_dir, '--prefix', HDF5_DIR]

    if os.path.exists(HDF5_DIR):
        shutil.rmtree(HDF5_DIR)

    configure(conf_cmd,              env=conf_env, cwd=hdf5_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=hdf5_build_dir)


# ------------------------------------------------------------------------
# Build Tcl (Static)
# ------------------------------------------------------------------------
def build_tcl() -> None:
    print_header('BUILDING TCL...')

    url  = f'https://downloads.sourceforge.net/sourceforge/tcl/tcl{TCL_VERSION}-src.tar.gz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    # TCL 9 detects system minizip by looking for a 'zip' executable on PATH
    # minizip-ng is a library-only build, so we provide a stub to satisfy the check
    # zip_stub = os.path.join(BUILD_DIR, 'bin', 'zip')
    # os.makedirs(os.path.dirname(zip_stub), exist_ok=True)
    # with open(zip_stub, 'w') as f:
    #     f.write('#!/bin/sh\n')
    # os.chmod(zip_stub, 0o755)

    tcl_src_dir = os.path.join(BUILD_DIR, f'tcl{TCL_VERSION}', 'unix')
    conf_cmd = ['./configure',
                f'--prefix={TCL_DIR}',
                # '--enable-static',
                '--disable-shared',
                '--enable-64bit',
                # '--enable-shared',
                '--disable-zipfs',
                ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']          = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS']        = '-O2 -flto -fPIC'
    # conf_env['PATH']            = '{}{}{}'.format(os.path.join(BUILD_DIR, 'bin'), os.pathsep, conf_env.get('PATH', ''))
    # conf_env['PKG_CONFIG_PATH'] = os.path.join(MINIZIP_DIR, 'lib64', 'pkgconfig')
    # conf_env["TCLSH_NATIVE"]    = "/io/build/tcl9.1.0/unix/tclsh"

    build_cmd = ['make', 'install']

    if os.path.exists(TCL_DIR):
        shutil.rmtree(TCL_DIR)

    configure(conf_cmd,              env=conf_env, cwd=tcl_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=tcl_src_dir)


# ------------------------------------------------------------------------
# Build Tk (Static)
# ------------------------------------------------------------------------
def build_tk() -> None:
    print_header('BUILDING TK...')

    url  = f'https://downloads.sourceforge.net/sourceforge/tcl/tk{TK_VERSION}-src.tar.gz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    tk_src_dir = os.path.join(BUILD_DIR, f'tk{TK_VERSION}', 'unix')
    conf_cmd = ['./configure',
                f'--prefix={TK_DIR}',
                f'--with-tcl={TCL_DIR}/lib',
                # '--enable-static',
                '--disable-shared',
                '--enable-64bit',
                # '--enable-shared',
                '--disable-xss',
                '--disable-zipfs',
                '--disable-bidi',
                # '--disable-xft',
                ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']          = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS']        = '-O2 -flto -fPIC'
    # conf_env['PATH']            = '{}{}{}'.format(os.path.join(BUILD_DIR, 'bin'), os.pathsep, conf_env.get('PATH', ''))
    # conf_env['PKG_CONFIG_PATH'] = os.path.join(MINIZIP_DIR, 'lib64', 'pkgconfig')
    conf_env['LDFLAGS'        ] = '-L{}'   .format(os.path.join(LIBXFT_DIR    , 'lib'    ))
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(TCL_DIR       , 'lib'    ), conf_env['LDFLAGS' ])
    conf_env['PKG_CONFIG_PATH'] = os.pathsep.join([os.path.join(LIBXFT_DIR    , 'lib', 'pkgconfig'),
                                                   os.path.join(FONTCONFIG_DIR, 'lib', 'pkgconfig'),
                                                   os.path.join(FREETYPE_DIR  , 'lib', 'pkgconfig'),])
    conf_env['XFT_CFLAGS'] = f"-I{os.path.join(LIBXFT_DIR, 'include')}"

    build_cmd = ['make', 'install']

    if os.path.exists(TK_DIR):
        shutil.rmtree(TK_DIR)

    configure(conf_cmd,              env=conf_env, cwd=tk_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=tk_src_dir)


# ------------------------------------------------------------------------
# Build FreeTyoe
# ------------------------------------------------------------------------
def build_freetype() -> None:
    print_header('BUILDING FREETYPE2')

    freetype_src_dir = os.path.join(BUILD_DIR, f'freetype-{FREETYPE_VERSION}')

    # url = f'https://download.savannah.gnu.org/releases/freetype/freetype-{FREETYPE_VERSION}.tar.gz'
    url = f'https://deac-riga.dl.sourceforge.net/project/freetype/freetype2/{FREETYPE_VERSION}/freetype-{FREETYPE_VERSION}.tar.xz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    conf_cmd  = ['./configure',
                 f'--prefix={FREETYPE_DIR}',
                 '--enable-static',
                 '--disable-shared',
                 # '--enable-shared',
                 '--without-bzip2',
                 '--without-brotli',
                 # '--without-harfbuzz',
                 ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']          = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS']        = '-O2 -flto -fPIC'
    conf_env['PKG_CONFIG_PATH'] = os.path.join(ZLIB_DIR, 'lib', 'pkgconfig')

    build_cmd = ['make', 'install']

    if os.path.exists(FREETYPE_DIR):
        shutil.rmtree(FREETYPE_DIR)

    configure(conf_cmd,              env=conf_env, cwd=freetype_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=freetype_src_dir)

    print_step(f'FreeType2 installed at: {FREETYPE_DIR}')


# ------------------------------------------------------------------------
# Build libPNG
# ------------------------------------------------------------------------
def build_libpng() -> None:
    print_header('BUILDING LIBPNG')

    libpng_src_dir = os.path.join(BUILD_DIR, f'libpng-{LIBPNG_VERSION}')
    if os.path.exists(libpng_src_dir):
        shutil.rmtree(libpng_src_dir)

    url = f'https://download.sourceforge.net/libpng/libpng-{LIBPNG_VERSION}.tar.xz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    conf_cmd  = ['./configure',
                 f'--prefix={LIBPNG_DIR}',
                 # '--disable-static',
                 '--enable-static',
                 '--disable-shared',
                 # '--enable-shared',
                 ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']          = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS']        = '-O2 -flto -fPIC'
    conf_env['PKG_CONFIG_PATH'] = os.path.join(ZLIB_DIR, 'lib', 'pkgconfig')

    build_cmd = ['make', 'install']

    if os.path.exists(LIBPNG_DIR):
        shutil.rmtree(LIBPNG_DIR)

    configure(conf_cmd,              env=conf_env, cwd=libpng_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=libpng_src_dir)

    print_step(f'libPNG installed at: {LIBPNG_DIR}')


# ------------------------------------------------------------------------
# Build libPNG
# ------------------------------------------------------------------------
def build_libjpeg() -> None:
    print_header('BUILDING LIBJPEG(-TURBO)')

    libjpeg_src_dir   = os.path.join(BUILD_DIR, f'libjpeg-turbo-{LIBJPEG_TURBO_VERSION}')
    libjpeg_build_dir = os.path.join(libjpeg_src_dir, 'build')
    if os.path.exists(libjpeg_src_dir):
        shutil.rmtree(libjpeg_src_dir)

    url = f'https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/{LIBJPEG_TURBO_VERSION}/libjpeg-turbo-{LIBJPEG_TURBO_VERSION}.tar.gz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)
    os.makedirs(libjpeg_build_dir, exist_ok=True)

    # conf_cmd  = ['./configure',
    #              '--prefix={}'.format(LIBJPEG_TURBO_DIR),
    #              '--disable-static',
    #              # '--enable-static',
    #              # '--disable-shared',
    #              '--enable-shared',
    #              ]
    conf_cmd  = [ 'cmake',
                 '-G', 'Ninja',
                 '-DENABLE_STATIC=ON',
                 '-DENABLE_SHARED=OFF',
                 # '-DENABLE_STATIC=OFF',
                 # '-DENABLE_SHARED=ON',
                 '-DWITH_JPEG8=ON',
                 f'-DCMAKE_INSTALL_PREFIX={LIBJPEG_TURBO_DIR}',
                 '-DCMAKE_POSITION_INDEPENDENT_CODE=1',
                 '-DENABLE_EXECUTABLES=OFF',
                 '-DWITH_TURBOJPEG=OFF',
                 '-DWITH_JAVA=OFF',
                 '-DWITH_12BIT=OFF',
                 libjpeg_src_dir
                ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']   = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'

    build_cmd = ['cmake', '--install', libjpeg_build_dir, '--prefix', LIBJPEG_TURBO_DIR]

    if os.path.exists(LIBJPEG_TURBO_DIR):
        shutil.rmtree(LIBJPEG_TURBO_DIR)

    configure(conf_cmd,              env=conf_env, cwd=libjpeg_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=libjpeg_build_dir)

    print_step(f'libJPEG(-turbo) installed at: {LIBJPEG_TURBO_DIR}')


# ------------------------------------------------------------------------
# Build libxft
# ------------------------------------------------------------------------
def build_libxft() -> None:
    print_header('BUILDING LIBXFT...')

    libxft_src_dir = os.path.join(BUILD_DIR, f'libXft-{LIBXFT_VERSION}')
    if os.path.exists(libxft_src_dir):
        shutil.rmtree(libxft_src_dir)

    # Download and extract libxft
    url = f'https://xorg.freedesktop.org/releases/individual/lib/libXft-{LIBXFT_VERSION}.tar.xz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    # Configure and build libxft with freetype dependency
    conf_cmd = [
        './configure',
        f'--prefix={LIBXFT_DIR}',
        '--disable-static',
        '--enable-shared',
        # '--enable-static',
        f'--with-freetype-config={FREETYPE_DIR}/bin/freetype-config',  # Link freetype
        '--with-fontconfig'  # Fontconfig is commonly used with Xft for font handling
    ]
    conf_env  = os.environ.copy()
    conf_env['FREETYPE_LIBS'  ] = os.path.join(FREETYPE_DIR, 'lib')
    conf_env['PKG_CONFIG_PATH'] = '{}{}{}'.format(os.path.join(FREETYPE_DIR,   'lib', 'pkgconfig'), os.pathsep,
                                                  os.path.join(FONTCONFIG_DIR, 'lib', 'pkgconfig'))

    build_cmd = ['make', 'install']

    if os.path.exists(LIBXFT_DIR):
        shutil.rmtree(LIBXFT_DIR)

    configure(conf_cmd,              env=conf_env, cwd=libxft_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=libxft_src_dir)


# ------------------------------------------------------------------------
# Build Fontconfig (Static)
# ------------------------------------------------------------------------
def build_fontconfig() -> None:
    print_header('Building Fontconfig...')
    # fontconfig_url = f'https://www.freedesktop.org/software/fontconfig/release/fontconfig-{FONTCONFIG_VERSION}.tar.gz'
    fontconfig_url = f'https://gitlab.freedesktop.org/api/v4/projects/890/packages/generic/fontconfig/{FONTCONFIG_VERSION}/fontconfig-{FONTCONFIG_VERSION}.tar.xz'

    # Download and extract Fontconfig
    fontconfig_file = download(fontconfig_url, BUILD_DIR)
    extract(fontconfig_file, BUILD_DIR)

    fontconfig_src_dir = os.path.join(BUILD_DIR, f'fontconfig-{FONTCONFIG_VERSION}')
    conf_cmd = [
        './configure',
        f'--prefix={FONTCONFIG_DIR}',
        '--enable-static',
        '--enable-shared',  # We want shared fontconfig for pretty text rendering
        # '--disable-shared',
        '--disable-docs',
        # '--disable-nls',
        '--disable-cache-build',
    ]

    conf_env = os.environ.copy()
    conf_env['CFLAGS'  ] = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'
    conf_env['PKG_CONFIG_PATH'] = '{}'.format(os.path.join(FREETYPE_DIR, 'lib'  , 'pkgconfig'))
    conf_env['PATH'    ] = '{}{}{}'.format(   os.path.join(INSTALL_DIR , 'gperf', 'bin'), os.pathsep, conf_env['PATH'])

    build_cmd = ['make', 'install']

    if os.path.exists(FONTCONFIG_DIR):
        shutil.rmtree(FONTCONFIG_DIR)

    # Configure, build, and install Fontconfig
    configure(conf_cmd,              env=conf_env, cwd=fontconfig_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=fontconfig_src_dir)


# ------------------------------------------------------------------------
# Build FLTK
# ------------------------------------------------------------------------
def build_fltk() -> None:
    print_header('BUILDING FLTK')

    # Add system libjpeg-turbo-devel to PATH
    # lfs = 'yes'
    # lib = f'libjpeg-turbo-devel-1.2.90-8.el7.{arch}'
    # subprocess.run([f'curl https://{LIB_GITLAB}/api/v4/projects/{LIB_PROJECT}/repository/files/{lib}.tar.gz/raw?lfs={lfs} --output {lib}.tar.gz'],  # noqa: E501
    #                check=True,
    #                cwd=BUILD_DIR,
    #                shell=True)
    # extract(os.path.join(BUILD_DIR, f'{lib}.tar.gz'), BUILD_DIR)
    #
    # # Move files into common directory
    # shutil.copytree(os.path.join(BUILD_DIR, lib, 'usr', 'include/')  , '/io/build/include'  , dirs_exist_ok=True)
    #
    # # Add system libpng-devel to PATH
    # lib = f'libpng-devel-1.5.13-8.el7.{arch}'
    # subprocess.run([f'curl https://{LIB_GITLAB}/api/v4/projects/{LIB_PROJECT}/repository/files/{lib}.tar.gz/raw?lfs={lfs} --output {lib}.tar.gz'],  # noqa: E501
    #                check=True,
    #                cwd=BUILD_DIR,
    #                shell=True)
    # extract(os.path.join(BUILD_DIR, f'{lib}.tar.gz'), BUILD_DIR)
    #
    # # Move files into common directory
    # shutil.copytree(os.path.join(BUILD_DIR, lib, 'usr', 'include/')  , '/io/build/include'  , dirs_exist_ok=True)
    #
    # os.environ['CPPFLAGS'] = '-I{}'.format( os.path.join(BUILD_DIR, 'include'))
    # subprocess.check_call(['yum', 'install', '-y', 'libjpeg-turbo-devel', 'libpng-devel'])

    fltk_src_dir = os.path.join(BUILD_DIR, f'fltk-{FLTK_VERSION}')
    if os.path.exists(fltk_src_dir):
        shutil.rmtree(fltk_src_dir)

    # url  = f'https://www.fltk.org/pub/fltk/{FLTK_VERSION}/fltk-{FLTK_VERSION}-source.tar.gz'
    url  = f'https://github.com/fltk/fltk/releases/download/release-{FLTK_VERSION}/fltk-{FLTK_VERSION}-source.tar.gz'
    # url  = 'https://www.fltk.org/pub/fltk/snapshots/fltk-1.4.x-20241011-013e939c.tar.gz'
    file = download(url, BUILD_DIR)
    extract(file, BUILD_DIR)

    # if os.path.isdir(f'{BUILD_DIR}/fltk-1.4.0'):
    #     shutil.rmtree(f'{BUILD_DIR}/fltk-1.4.0')
    # subprocess.run(['mv', f'{BUILD_DIR}/fltk-1.4.x-20241011-013e939c', f'{BUILD_DIR}/fltk-1.4.0'], check=True)

    conf_cmd = [
        './configure',
        f'--prefix={FLTK_DIR}',
        # '--includedir={}'.format(os.path.join(BUILD_DIR, 'include')),
        # '--enable-static',
        '--disable-shared',
        # '--enable-shared',
        # '--disable-xft',
        # '--disable-xfixes'
        # '--disable-fluid',
        '--enable-localpng=no',
        '--enable-localjpeg=no',
        '--enable-localzlib=no',
        '--disable-fluid',
        # '--disable-gl',            # Gmsh provides its own GL handling via OCC
        '--disable-xinerama',      # multi-monitor extension
        '--disable-xfixes',
        '--disable-xcursor',
    ]
    # conf_cmd = [
    #     'cmake',
    #     '-G', 'Ninja',
    #     '-B build',
    #     '-D CMAKE_INSTALL_PREFIX=/usr',
    #     '-D CMAKE_BUILD_TYPE=None',
    #     '-D FLTK_LIBDIR=/usr/lib',
    #     '-D OPTION_BUILD_SHARED_LIBS=ON',
    #     '-D OPTION_BUILD_HTML_DOCUMENTATION=ON',
    #     '-D OPTION_INSTALL_HTML_DOCUMENTATION=ON',
    #     '-S $pkgbase-release-$pkgver',
    #     '-W no-dev',
    # ]
    conf_env = os.environ.copy()
    conf_env['CFLAGS']   = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'

    conf_env['CPPFLAGS'       ] = '-I{}'   .format(os.path.join(LIBPNG_DIR       , 'include'))
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(LIBXFT_DIR       , 'include'), conf_env['CPPFLAGS'])
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(FONTCONFIG_DIR   , 'include'), conf_env['CPPFLAGS'])
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'include'), conf_env['CPPFLAGS'])
    conf_env['LDFLAGS'        ] = '-L{}'   .format(os.path.join(LIBPNG_DIR       , 'lib'    ))
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(LIBXFT_DIR       , 'lib'    ), conf_env['LDFLAGS' ])
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(FONTCONFIG_DIR   , 'lib'    ), conf_env['LDFLAGS' ])
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64'  ), conf_env['LDFLAGS' ])
    if 'LD_LIBRARY_PATH' in conf_env:
        conf_env['LD_LIBRARY_PATH'] = '{}{}{}'.format(os.path.join(LIBPNG_DIR,        'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    else:
        conf_env['LD_LIBRARY_PATH'] = '{}'    .format(os.path.join(LIBPNG_DIR,        'lib'  ))
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(LIBXFT_DIR,        'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64'), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(FONTCONFIG_DIR,    'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])

    conf_env['FREETYPE_LIBS'  ] = os.path.join(FREETYPE_DIR, 'lib')
    conf_env['LIBPNG_PATH'    ] = f'{LIBPNG_DIR}'
    conf_env['PKG_CONFIG_PATH'] = '{}{}{}'.format(os.path.join(FREETYPE_DIR,      'lib',   'pkgconfig'), os.pathsep,
                                                  os.path.join(FONTCONFIG_DIR,    'lib',   'pkgconfig'))
    conf_env['PKG_CONFIG_PATH'] = '{}{}{}'.format(os.path.join(LIBPNG_DIR,        'lib',   'pkgconfig'), os.pathsep,
                                                  conf_env['PKG_CONFIG_PATH'])
    conf_env['PKG_CONFIG_PATH'] = '{}{}{}'.format(os.path.join(LIBXFT_DIR,        'lib',   'pkgconfig'), os.pathsep,
                                                  conf_env['PKG_CONFIG_PATH'])
    conf_env['PKG_CONFIG_PATH'] = '{}{}{}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64', 'pkgconfig'), os.pathsep,
                                                  conf_env['PKG_CONFIG_PATH'])

    build_cmd = ['make', 'install']
    # build_cmd = ['ninja', '-C', 'build', 'install']

    if os.path.exists(FLTK_DIR):
        shutil.rmtree(FLTK_DIR)

    # subprocess.run('./automake',     env=conf_env, cwd=fltk_src_dir, check=True, stderr=sys.stderr, stdout=sys.stdout)
    configure(conf_cmd,              env=conf_env, cwd=fltk_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=fltk_src_dir)

    print_step(f'FLTK installed at: {FLTK_DIR}')


# ------------------------------------------------------------------------
# Ensure gperf is installed
# ------------------------------------------------------------------------
def build_gperf() -> None:
    print_header('Building gperf...')
    gperf_url = f"https://ftp.gnu.org/pub/gnu/gperf/gperf-{GPERF_VERSION}.tar.gz"

    gperf_file = download(gperf_url, BUILD_DIR)
    extract(gperf_file, BUILD_DIR)

    gperf_src_dir = os.path.join(BUILD_DIR, f'gperf-{GPERF_VERSION}')
    conf_cmd = [
        './configure',
        f'--prefix={INSTALL_DIR}/gperf',
        '--enable-static',
        # '--enable-shared',
        '--disable-shared',
    ]

    conf_env = os.environ.copy()
    conf_env['CFLAGS']   = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC'

    build_cmd = ['make', 'install']

    if os.path.exists(os.path.join(INSTALL_DIR, 'gperf')):
        shutil.rmtree(os.path.join(INSTALL_DIR, 'gperf'))

    # Configure, build, and install Fontconfig
    configure(conf_cmd,              env=conf_env, cwd=gperf_src_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=gperf_src_dir)


# ------------------------------------------------------------------------
# Build CGNS (Static)
# ------------------------------------------------------------------------
def build_cgns() -> None:
    print_header('BUILDING CGNS...')

    cgns_dir       = os.path.join(BUILD_DIR, 'cgns')
    cgns_build_dir = os.path.join(CGNS_DIR, 'build')
    if os.path.exists(cgns_dir):
        shutil.rmtree(cgns_dir)

    git_url = 'https://github.com/CGNS/CGNS.git'
    subprocess.run(['git', 'clone'   , git_url     , cgns_dir], check=True)
    subprocess.run(['git', 'checkout', CGNS_VERSION          ], check=True, cwd=cgns_dir)

    conf_env = os.environ.copy()
    conf_env['CFLAGS']    = '-O2 -flto -fPIC'
    conf_env['CXXFLAGS']  = '-O2 -flto -fPIC'
    if 'PATH' in conf_env:
        conf_env['PATH']  = '{}{}{}'.format(os.path.join(HDF5_DIR), os.pathsep, conf_env['PATH'])
    else:
        conf_env['PATH']  = f'{os.path.join(HDF5_DIR)}'
    conf_env['HDF5_DIR']  = f'{os.path.join(HDF5_DIR)}'
    conf_env['HDF5_ROOT'] = f'{os.path.join(HDF5_DIR)}'
    conf_cmd = [
        'cmake', '-G', 'Ninja', cgns_dir,
        f'-DCMAKE_INSTALL_PREFIX={CGNS_DIR}/install',
        '-DCMAKE_BUILD_TYPE=Release',
        f'-DHDF5_DIR={HDF5_DIR}',
        f'-DHDF5_ROOT={HDF5_DIR}',
        f'-DHDF5_INCLUDE_DIR={HDF5_DIR}/include',
        f'-DHDF5_LIBRARY={HDF5_DIR}/lib/libhdf5.a',
        '-DCGNS_ENABLE_HDF5=ON',
        '-DCGNS_BUILD_SHARED=OFF',
        '-DCGNS_ENABLE_FORTRAN=OFF',
        '-DCGNS_BUILD_CGNSTOOLS=OFF',
        '-DCGNS_ENABLE_TESTS=OFF',
        '-DCGNS_BUILD_TESTING=OFF',
    ]

    build_cmd = ['cmake', '--install', cgns_build_dir, '--prefix', f'{CGNS_DIR}/install']

    # Only needed if not performing "clean" step
    if os.path.exists(CGNS_DIR):
        shutil.rmtree(CGNS_DIR)
    if os.path.exists(cgns_build_dir):
        shutil.rmtree(cgns_build_dir)
    os.makedirs(cgns_build_dir, exist_ok=True)

    configure(conf_cmd,              env=conf_env, cwd=cgns_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=cgns_build_dir)


# ------------------------------------------------------------------------
# Build OpenCASCADE (Static)
# ------------------------------------------------------------------------
def build_occt() -> None:
    print_header('BUILDING OPENCASCADE...')

    occ_dir       = os.path.join(BUILD_DIR, 'occ')
    occ_build_dir = os.path.join(OCC_DIR, 'build')
    if os.path.exists(occ_build_dir):
        shutil.rmtree(occ_build_dir)
    os.makedirs(occ_build_dir, exist_ok=True)

    tarball_urls = (f'https://github.com/Open-Cascade-SAS/OCCT/archive/refs/tags/{OCC_VERSION}.tar.gz',
                    f'https://git.dev.opencascade.org/gitweb/?p=occt.git;a=snapshot;h=refs/tags/{OCC_VERSION};sf=tgz',)

    extracted = False
    for url in tarball_urls:
        try:
            print_step(f'Trying: {url}')
            file = download(url, BUILD_DIR)
            extract(file, BUILD_DIR)
            extracted = True
            break

        except Exception as exc:
            print_step(f'Failed ({exc}), trying next source...')

    if not extracted:
        raise RuntimeError('All OpenCASCADE sources failed — check network or version string')

    # GitHub extracts as OCCT-V8_0_2/, opencascade.org as occt-V8_0_2/
    for candidate in (f'OCCT-{OCC_VERSION}'            , f'occt-{OCC_VERSION}',
                      f'OCCT-{OCC_VERSION.lstrip("V")}', f'occt-{OCC_VERSION.lstrip("V")}'):
        candidate_dir = os.path.join(BUILD_DIR, candidate)
        if os.path.exists(candidate_dir):
            shutil.move(candidate_dir, occ_dir)
            break
    else:
        raise RuntimeError(f'Could not find extracted OCC directory in {BUILD_DIR}')

    conf_env = os.environ.copy()
    conf_env['CFLAGS']   = '-O2 -flto -fPIC -pthread'
    conf_env['CXXFLAGS'] = '-O2 -flto -fPIC -pthread'
    conf_env['LDFLAGS']  = '-lrt'
    conf_cmd = [
        'cmake', '-G', 'Ninja', occ_dir,
        '-DCMAKE_BUILD_TYPE=Release',
        f'-DCMAKE_INSTALL_PREFIX={OCC_DIR}/install',
        '-DBUILD_LIBRARY_TYPE=Static',
        '-DBUILD_MODULE_ApplicationFramework=OFF',
        '-DBUILD_MODULE_DataExchange=ON',           # needed by Gmsh for STEP/IGES
        '-DBUILD_MODULE_DETools=OFF',
        '-DBUILD_MODULE_Draw=OFF',
        '-DBUILD_MODULE_Visualization=OFF',
        '-DBUILD_RELEASE_DISABLE_EXCEPTIONS=ON',
        # '-DUSE_TBB=OFF'
        '-DUSE_FFMPEG=OFF',
        '-DUSE_FREEIMAGE=OFF',
        '-DUSE_FREETYPE=OFF',
        '-DUSE_OPENGL=OFF',                         # Gmsh handles rendering
        '-DUSE_OPENVR=OFF',
        '-DUSE_TK=OFF',
        '-DUSE_VTK=OFF',
        # '-D3RDPARTY_TCL_INCLUDE_DIR={}/include'.format(TCL_DIR),
        # '-D3RDPARTY_TK_INCLUDE_DIR={}/include'.format(TK_DIR),
        # '-DUSE_TCL=ON',
        # '-DTCL_LIBRARY={}/lib/libtcl{}.a'.format(TCL_DIR, '.'.join(TCL_VERSION.split('.')[:2])),
        # '-DTCL_INCLUDE_PATH={}/include'.format(TCL_DIR),
        # '-DTK_LIBRARY={}/lib/libtk{}.a'.format(TK_DIR, '.'.join(TK_VERSION.split('.')[:2])),
        # '-DTK_INCLUDE_PATH={}/include'.format(TK_DIR),
        '-DUSE_TCL=OFF',
        '-DUSE_TK=OFF',
    ]

    build_cmd = ['cmake', '--install', occ_build_dir, '--prefix', f'{OCC_DIR}/install']

    occ_build_dir = os.path.join(OCC_DIR, 'build')
    # Only needed if not performing "clean" step
    if os.path.exists(occ_build_dir):
        shutil.rmtree(occ_build_dir)
    os.makedirs(occ_build_dir, exist_ok=True)

    configure(conf_cmd,              env=conf_env, cwd=occ_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=occ_build_dir)


# ------------------------------------------------------------------------
# Build GLU (Static)
# ------------------------------------------------------------------------
# def build_glu():
#     print_header('Building GLU...')
#
#     glu_src_dir = os.path.join(BUILD_DIR, f'glu-{GLU_VERSION}')
#     glu_bld_dir = os.path.join(BUILD_DIR, f'glu-{GLU_VERSION}', 'build')
#     os.makedirs(glu_bld_dir, exist_ok=True)
#
#     subprocess.check_call(['yum', 'install', '-y', 'libglvnd-devel'])
#
#     # GLU requires the meson build system
#     subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-t',
#                            os.path.join(BUILD_DIR, 'meson', 'meson')])
#     # commit  = '47b9353c331318a13eb050887eacfd61eb075746285f9baf7ef7de6ae235'
#     # version = '1.5.2'
#     # url  = f'https://files.pythonhosted.org/packages/55/a6/{commit}/meson-{version}-py3-none-any.whl'
#     # file = download(url, BUILD_DIR)
#     # zfil = os.path.join(BUILD_DIR, f'meson-{version}-py3-none-any.zip')
#     # shutil.move(file, zfil)
#     # # extract(zfil, BUILD_DIR)
#     # subprocess.call(['unzip', '-j', '-d', 'meson', zfil], cwd=os.path.join(BUILD_DIR))
#
#     # Download and extract libglu
#     url = f'https://mesa.freedesktop.org/archive/glu/glu-{GLU_VERSION}.tar.xz'
#     file = download(url, BUILD_DIR)
#     extract(file, BUILD_DIR)
#
#     # Configure and build glu with freetype dependency
#     setup_cmd = [
#             'meson',
#             'setup',
#             'build',
#     ]
#     conf_cmd = [
#             'meson',
#             'configure',
#             'build',
#             # '--buildtype=release',
#     ]
#     conf_env  = os.environ.copy()
#     # conf_env['FREETYPE_LIBS'  ] = os.path.join(FREETYPE_DIR, 'lib')
#     # conf_env['PKG_CONFIG_PATH'] = '{}:{}'.format(os.path.join(FREETYPE_DIR,   'lib', 'pkgconfig'),
#     #                                              os.path.join(FONTCONFIG_DIR, 'lib', 'pkgconfig'))
#
#     # Add meson to path
#     conf_env['PATH']       = '{}{}{}'.format(os.path.join(BUILD_DIR, 'meson', 'bin'), conf_env['PATH'])
#     try:
#         conf_env['PYTHONPATH'] = '{}{}{}'.format(os.path.join(BUILD_DIR, 'meson'  ), os.pathsep, conf_env['PYTHONPATH'])
#     except KeyError:
#         conf_env['PYTHONPATH'] = '{}'.format(    os.path.join(BUILD_DIR, 'meson'  ))
#     build_cmd = ['ninja', 'install']
#
#     configure(setup_cmd,              env=conf_env, cwd=glu_src_dir)
#     configure( conf_cmd,              env=conf_env, cwd=glu_src_dir)
#     build(    build_cmd, build_cores, env=conf_env, cwd=glu_bld_dir)


# ------------------------------------------------------------------------
# Build Gmsh with CGNS and OpenCASCADE (Static)
# ------------------------------------------------------------------------
def build_gmsh() -> None:
    print_header('BUILDING GMSH...')

    # Install system GLU
    # subprocess.check_call(['yum', 'install', '-y', 'mesa-libGLU-devel'])

    # Install system GLU runtime and development files
    for lib in (f'mesa-libGLU-9.0.0-4.el7.{arch}',
                f'mesa-libGLU-devel-9.0.0-4.el7.{arch}'):
        archive = os.path.join(WORK_DIR, f'{lib}.tar.gz')
        if not os.path.isfile(archive):
            raise FileNotFoundError(archive)
        extract(archive, BUILD_DIR)

    os.environ['PKG_CONFIG_PATH'   ] = '{}'.format( os.path.join(BUILD_DIR, 'lib64', 'pkgconfig'))
    os.environ['CMAKE_PREFIX_PATH' ] = f'{os.path.join(BUILD_DIR)}'
    os.environ['CMAKE_LIBRARY_PATH'] = '{}'.format( os.path.join(BUILD_DIR, 'lib64'  ))
    os.environ['CMAKE_INCLUDE_PATH'] = '{}'.format( os.path.join(BUILD_DIR, 'include'))
    os.environ['GLU_INCLUDE_DIR'   ] = '{}'.format( os.path.join(BUILD_DIR, 'include'))
    os.environ['GLU_LIBRARY'       ] = '{}'.format( os.path.join(BUILD_DIR, 'lib64', 'libGLU.so'))

    # Move files into common directory
    if os.path.exists(os.path.join(WORK_DIR, 'build', 'lib64')):
        shutil.rmtree(os.path.join(WORK_DIR, 'build', 'lib64'))
    # Move runtime library files into common directory
    lib = f'mesa-libGLU-9.0.0-4.el7.{arch}'
    shutil.copytree(os.path.join(BUILD_DIR, lib, 'usr', 'lib64'),   os.path.join(BUILD_DIR, 'lib64')  , dirs_exist_ok=True, symlinks=True)  # noqa: E501

    # Move development files into common directory
    lib = f'mesa-libGLU-devel-9.0.0-4.el7.{arch}'
    shutil.copytree(os.path.join(BUILD_DIR, lib, 'usr', 'lib64'),   os.path.join(BUILD_DIR, 'lib64')  , dirs_exist_ok=True, symlinks=True)  # noqa: E501
    shutil.copytree(os.path.join(BUILD_DIR, lib, 'usr', 'include'), os.path.join(BUILD_DIR, 'include'), dirs_exist_ok=True, symlinks=True)  # noqa: E501

    # Now, patch the file paths
    filedata = pathlib.Path(os.path.join(BUILD_DIR, 'lib64', 'pkgconfig', 'glu.pc')).read_text(encoding='utf-8')

    # Replace the target string
    filedata = filedata.replace('/usr', os.path.join(WORK_DIR, 'build'))

    # Write the file out again
    pathlib.Path(os.path.join(BUILD_DIR, 'lib64', 'pkgconfig', 'glu.pc')).write_text(filedata, encoding='utf-8')

    gmsh_dir       = os.path.join(WORK_DIR, 'gmsh')
    gmsh_build_dir = os.path.join(gmsh_dir, 'build')
    if os.path.exists(gmsh_dir):
        shutil.rmtree(gmsh_dir)
    if os.path.exists(gmsh_build_dir):
        shutil.rmtree(gmsh_build_dir, ignore_errors=True)
        os.makedirs(gmsh_build_dir, exist_ok=True)

    git_url = 'https://gitlab.onelab.info/gmsh/gmsh.git'
    subprocess.run(['git', 'clone'   , git_url, gmsh_dir], check=True)
    subprocess.run(['git', 'checkout', GMSH_STRING      ], check=True, cwd=gmsh_dir)

    # Apply patches to gmsh source code
    patch_dir = os.path.abspath('patches')                # Get absolute path of patches directory

    for patch_file in os.listdir(patch_dir):
        patch_path = os.path.join(patch_dir, patch_file)  # Full path to patch file
        if patch_file.endswith('.patch'):                 # Ensure it's a patch file
            subprocess.run(['git', 'apply', patch_path], check=True, cwd=gmsh_dir)

    conf_env = os.environ.copy()

    # We need to include a whole bunch of our libraries manually, so here we go ...
    fltk_flags = subprocess.check_output([f'{FLTK_DIR}/bin/fltk-config', '--use-images', '--ldstaticflags']).decode('utf-8')
    conf_env['LDFLAGS']   = f'-Wl,-lrt,{fltk_flags.rstrip()}'
    fltk_flags = subprocess.check_output([f'{FLTK_DIR}/bin/fltk-config', '--use-images', '--cflags'       ]).decode('utf-8')
    conf_env['CFLAGS']    = f'{fltk_flags.rstrip()}'
    fltk_flags = subprocess.check_output([f'{FLTK_DIR}/bin/fltk-config', '--use-images', '--cxxflags'     ]).decode('utf-8')
    conf_env['CXXFLAGS']  = f'{fltk_flags.rstrip()}'

    conf_env['CPPFLAGS'       ] = '-I{}'   .format(os.path.join(LIBPNG_DIR       , 'include' ))
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(LIBXFT_DIR       , 'include' ), conf_env['CPPFLAGS'])
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(FONTCONFIG_DIR   , 'include' ), conf_env['CPPFLAGS'])
    conf_env['CPPFLAGS'       ] = '-I{} {}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'include' ), conf_env['CPPFLAGS'])

    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(LIBPNG_DIR       , 'lib'     ), conf_env['LDFLAGS' ])
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(LIBXFT_DIR       , 'lib'     ), conf_env['LDFLAGS' ])
    conf_env['LDFLAGS'        ] = '-L{} {}'.format(os.path.join(FONTCONFIG_DIR   , 'lib'     ), conf_env['LDFLAGS' ])
    conf_env['LDFLAGS'        ] = '-L{} -ljpeg {}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64'   ), conf_env['LDFLAGS' ])
    if 'LD_LIBRARY_PATH' in conf_env:
        conf_env['LD_LIBRARY_PATH'] = '{}{}{}'.format(os.path.join(LIBPNG_DIR,        'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    else:
        conf_env['LD_LIBRARY_PATH'] = '{}'    .format(os.path.join(LIBPNG_DIR,        'lib'  ))
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(LIBXFT_DIR,        'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64'), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    conf_env['LD_LIBRARY_PATH'] = '{}{}{}'    .format(os.path.join(FONTCONFIG_DIR,    'lib'  ), os.pathsep,
                                                      conf_env['LD_LIBRARY_PATH'])
    conf_env['CMAKE_INCLUDE_PATH'] = '{}{}{}'.format(os.path.join(LIBJPEG_TURBO_DIR, 'lib64', 'cmake', 'libjpeg-turbo'), os.pathsep,
                                                     conf_env['CMAKE_INCLUDE_PATH'])

    # Now, patch the file paths
    filedata = pathlib.Path(os.path.join(WORK_DIR, 'gmsh', 'CMakeLists.txt')).read_text(encoding='utf-8')

    # Replace the target string
    filedata = filedata.replace('--use-gl --use-images --ldflags', '--use-gl --use-images --ldstaticflags')

    # Write the file out again
    pathlib.Path(os.path.join(WORK_DIR, 'gmsh', 'CMakeLists.txt')).write_text(filedata, encoding='utf-8')

    conf_env['PATH']      = '{}{}{}'.format(os.path.join(HDF5_DIR, 'bin'), os.pathsep, conf_env['PATH'])
    conf_env['PATH']      = '{}{}{}'.format(os.path.join(FLTK_DIR, 'bin'), os.pathsep, conf_env['PATH'])
    conf_env['PATH']      = '{}{}{}'.format(os.path.join(HDF5_DIR)       , os.pathsep, conf_env['PATH'])
    conf_env['FLTK_DIR']  = f'{os.path.join(FLTK_DIR)}'
    conf_env['HDF5_DIR']  = f'{os.path.join(HDF5_DIR)}'
    # conf_env['HDF5_ROOT'    ] = os.path.join(HDF5_DIR)
    # conf_env['FREETYPE_LIBS'] = os.path.join(FREETYPE_DIR, 'lib')
    conf_env['CASROOT']   = os.path.join(OCC_DIR , 'install')
    conf_env['CGNS_ROOT'] = os.path.join(CGNS_DIR, 'install')
    conf_cmd = [
        'cmake', '-G', 'Ninja', '..',
        '-DCMAKE_BUILD_TYPE=Release',
        f'-DCMAKE_INSTALL_PREFIX={INSTALL_DIR}',
        f'-DCMAKE_PREFIX_PATH={BUILD_DIR};{HDF5_DIR};{CGNS_DIR}/install',
        # HDF5 (static)
        '-DHDF5_USE_STATIC_LIBRARIES=ON',
        f'-DHDF5_ROOT={HDF5_DIR}',
        f'-DHDF5_C_LIBRARIES={HDF5_DIR}/lib/libhdf5.a;{ZLIB_DIR}/lib/libz.a;dl;m',
        f'-DHDF5_INCLUDE_DIRS={HDF5_DIR}/include',
        f'-DHDF5_LIBRARIES={HDF5_DIR}/lib/libhdf5.a;{ZLIB_DIR}/lib/libz.a;dl;m',
        # FreeType
        f'-DFREETYPE_LIBRARY={FREETYPE_DIR}/lib/libfreetype.a',
        f'-DFREETYPE_INCLUDE_DIRS={FREETYPE_DIR}/include',
        f'-DJPEG_LIBRARY={LIBJPEG_TURBO_DIR}/lib64/libjpeg.a',
        f'-DJPEG_INCLUDE_DIR={LIBJPEG_TURBO_DIR}/include',
        # '-DPNG_LIBRARY={}/lib/libpng.so'.format(LIBPNG_DIR),
        f'-DPNG_LIBRARY={LIBPNG_DIR}/lib/libpng.a',
        f'-DPNG_INCLUDE_DIR={LIBPNG_DIR}/include',
        f'-DPNG_PNG_INCLUDE_DIR={LIBPNG_DIR}/include',
        '-DENABLE_BUILD_LIB=ON',
        '-DENABLE_BUILD_SHARED=ON',
        '-DENABLE_CGNS=ON',
        '-DENABLE_DOMHEX=OFF',
        '-DENABLE_FLTK=ON',
        '-DENABLE_GETDP=OFF',
        '-DENABLE_MESH=ON',
        '-DENABLE_MPEG_ENCODE=OFF',
        '-DENABLE_NETGEN=0',
        '-DENABLE_OCC=ON',
        '-DENABLE_OCC_STATIC=ON',
        '-DENABLE_OPENMP=ON',
        '-DENABLE_PETSC=OFF',
        '-DENABLE_PLUGINS=ON',
        '-DENABLE_POPPLER=OFF',
        '-DENABLE_POST=ON',
        '-DENABLE_PACKAGE_STRIP=ON',
        # '-DENABLE_SOLVER=OFF',
        '-DENABLE_SYSTEM_CONTRIB=OFF',
        '-DENABLE_TOUCHBAR=OFF',
        '-DGMSH_PACKAGER=NRG',
        # '-DX11_ICE_LIB=OFF'  # Force disable libICE support with a very ugly hack
    ]

    build_cmd = ['cmake', '--install', gmsh_build_dir, '--prefix', INSTALL_DIR]

    gmsh_build_dir = os.path.join(gmsh_dir, 'build')
    os.makedirs(os.path.join(gmsh_dir, 'build'), exist_ok=True)

    # subprocess.run(conf_cmd, check=True, cwd=gmsh_build_dir)
    configure(conf_cmd,              env=conf_env, cwd=gmsh_build_dir)
    compile( build_cmd, build_cores, env=conf_env, cwd=gmsh_build_dir)

    print_step('Stripping generated libraries')

    subprocess.run(['strip', os.path.join('bin'  ,  'gmsh'                     )], check=True, cwd=INSTALL_DIR)
    subprocess.run(['strip', os.path.join('lib64', f'libgmsh.so.{GMSH_VERSION}')], check=True, cwd=INSTALL_DIR)


def package() -> None:
    print_header('PREPARING GMSH PYTHON WHEEL...')
    PYTHON_DIR   = os.path.join(INSTALL_DIR, 'python')
    # PYTHON_WHEEL = f'gmsh-{GMSH_FULLVER}-py3-none-manylinux_{arch}.whl'
    PYTHON_WHEEL = f'gmsh-{GMSH_FULLVER}-py3-none-linux_{arch}.whl'
    GMESH_PY_API = os.path.join(WORK_DIR   , 'gmsh', 'api'    , 'gmsh.py')
    # GMESH_PY_DST = os.path.join(PYTHON_DIR , 'gmsh', 'gmsh.py')
    GMESH_PY_DST = os.path.join(WORK_DIR   , 'gmsh.py')

    # Create the required directory structure for packaging
    python_gmsh_dir = os.path.join(PYTHON_DIR, 'gmsh')
    os.makedirs(python_gmsh_dir, exist_ok=True)

    # Strip the Gmsh files
    subprocess.run(['strip', os.path.join('bin'  ,  'gmsh'                     )], check=True, cwd=INSTALL_DIR)
    subprocess.run(['strip', os.path.join('lib64', f'libgmsh.so.{GMSH_VERSION}')], check=True, cwd=INSTALL_DIR)

    # Copy the CGNS adf2hdf executable
    CGNS_ADF2HDF = os.path.join(WORK_DIR   , 'CGNS', 'install', 'bin', 'adf2hdf')
    CGNS_ADF_DIR = os.path.join(INSTALL_DIR, 'bin' , 'adf2hdf')
    print_step(f'Copying adf2hdf from {CGNS_ADF2HDF} to {CGNS_ADF_DIR}')
    shutil.copy(CGNS_ADF2HDF, CGNS_ADF_DIR)

    # Copy the CGNS cgnsconvert executable
    CGNS_CGNSCON = os.path.join(WORK_DIR   , 'CGNS', 'install', 'bin', 'cgnsconvert')
    CGNS_CGN_DIR = os.path.join(INSTALL_DIR, 'bin' , 'cgnsconvert')
    print_step(f'Copying cgnsconvert from {CGNS_CGNSCON} to {CGNS_CGN_DIR}')
    shutil.copy(CGNS_CGNSCON, CGNS_CGN_DIR)

    # Copy the Gmsh files to the Python directory
    # print_step('Copying Gmsh files to {}'.format(python_gmsh_dir))
    # gmsh_share_dir = os.path.join(INSTALL_DIR, 'share/gmsh')
    # shutil.copytree(gmsh_share_dir, python_gmsh_dir, dirs_exist_ok=True)

    # Copy the libJPEG library file
    # LIBJPG_NAM = 'libjpeg.so'
    # LIBJPG_LIB = os.path.join(LIBJPEG_TURBO_DIR, 'lib64', LIBJPG_NAM)
    # LIBJPG_DST = os.path.join(INSTALL_DIR      , 'lib64', LIBJPG_NAM)
    # print_step('Copying libJPEG from {} to {}'.format(LIBJPG_LIB, LIBJPG_DST))
    # if os.path.exists(os.path.join(LIBJPG_DST, LIBJPG_NAM)):
    #     shutil.rmtree(os.path.join(LIBJPG_DST, LIBJPG_NAM))
    # shutil.copy(LIBJPG_LIB, LIBJPG_DST, follow_symlinks=False)
    #
    # LIBJPG_NAM = 'libjpeg.so.62'
    # LIBJPG_LIB = os.path.join(LIBJPEG_TURBO_DIR, 'lib64', LIBJPG_NAM)
    # LIBJPG_DST = os.path.join(INSTALL_DIR      , 'lib64', LIBJPG_NAM)
    # print_step('Copying libJPEG from {} to {}'.format(LIBJPG_LIB, LIBJPG_DST))
    # if os.path.exists(os.path.join(LIBJPG_DST, LIBJPG_NAM)):
    #     shutil.rmtree(os.path.join(LIBJPG_DST, LIBJPG_NAM))
    # shutil.copy(LIBJPG_LIB, LIBJPG_DST, follow_symlinks=False)
    #
    # LIBJPG_NAM = 'libjpeg.so.62.4.0'
    # LIBJPG_LIB = os.path.join(LIBJPEG_TURBO_DIR, 'lib64', LIBJPG_NAM)
    # LIBJPG_DST = os.path.join(INSTALL_DIR      , 'lib64', LIBJPG_NAM)
    # print_step('Copying libJPEG from {} to {}'.format(LIBJPG_LIB, LIBJPG_DST))
    # if os.path.exists(os.path.join(LIBJPG_DST, LIBJPG_NAM)):
    #     shutil.rmtree(os.path.join(LIBJPG_DST, LIBJPG_NAM))
    # shutil.copy(LIBJPG_LIB, LIBJPG_DST, follow_symlinks=False)

    # Copy the Gmsh Python API file
    print_step(f'Copying gmsh.py from {GMESH_PY_API} to {GMESH_PY_DST}')
    shutil.copy(GMESH_PY_API, GMESH_PY_DST)

    # Run setup to build the Python wheel
    print_step('Running setup to build the Python wheel...')

    # Set the cache to a writable directory
    env = os.environ.copy()
    import tempfile
    tmp_dir = tempfile.mkdtemp()
    env['UV_CACHE_DIR'] = os.path.join(tmp_dir, '.cache')

    # Write pyproject.toml file
    pyproject = f"""[build-system]
    requires      = ['setuptools>=70.1.0']
    build-backend = 'setuptools.build_meta'
    # requires        = ['uv_build>=0.7.19']
    # build-backend   = "uv_build"

    [project]
    name        = 'gmsh'
    version     = '{GMSH_VERSION}-1'
    description = 'Gmsh with updated CGNS, OpenCASCADE, and local static libraries'
    readme      = 'README.md'
    authors     = [
                    {{ name='Patrick Kopper', email='kopper@iag.uni-stuttgart.de' }},
                    {{ name='Marcel Blind',   email='blind@iag.uni-stuttgart.de'  }}
    ]
    requires-python = '>=3.6'
    license     = {{ text = 'GNU General Public License v2 (GPLv2)' }}
    classifiers = [
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: GNU General Public License v2 (GPLv2)',
        'Operating System :: Linux',
        'Intended Audience :: NRG'
    ]
    dependencies = []  # Add any required dependencies

    [project.urls]
    homepage    = 'https://gitlab.iag.uni-stuttgart.de/libs/python-gmsh'

    [tool.setuptools]
    packages    = ['gmsh']
    py-modules  = ['gmsh']
    package-dir = {{ 'gmsh' = 'gmsh' }}
    # include-package-data = true

    [tool.setuptools.package-data]
    gmsh = [
        'share/gmsh/examples/api/*.py',
        'share/gmsh/examples/api/*.stl',
        'share/gmsh/examples/api/*.geo',
    ]

    [tool.setuptools.data-files]
    'share/gmsh' = [
        'gmsh_install/share/doc/gmsh/CHANGELOG.txt',
        'gmsh_install/share/doc/gmsh/CREDITS.txt'
    ]
    'bin' = [
        'gmsh_install/bin/adf2hdf',
        'gmsh_install/bin/cgnsconvert',
        'gmsh_install/bin/gmsh'
    ]
    'lib' = [
        'gmsh_install/lib64/libgmsh.so',
        'gmsh_install/lib64/libgmsh.so.{GMSH_VERSION.rsplit('.', 1)[0]}',
        'gmsh_install/lib64/libgmsh.so.{GMSH_VERSION}',
        # 'gmsh_install/lib64/libjpeg.so',
        # 'gmsh_install/lib64/libjpeg.so.62',
        # 'gmsh_install/lib64/libjpeg.so.62.4.0'
    ]
    """

    # Open the file in write mode and write the content
    pathlib.Path(os.path.join(WORK_DIR, 'pyproject.toml')).write_text(pyproject, encoding='utf-8')

    builder = build.ProjectBuilder(WORK_DIR)
    builder.build('wheel', os.path.join(WORK_DIR, 'dist'))

    # subprocess.run(['uv', 'build', '--wheel', '--out-dir', os.path.join(WORK_DIR, 'dist')],
    #                env   = env,       # noqa: E251
    #                check = True,      # noqa: E251
    #                cwd   = WORK_DIR)  # noqa: E251

    # Rename the generated Python wheel
    print_step(f'Renaming the wheel to {PYTHON_WHEEL}')
    shutil.move(os.path.join(WORK_DIR, 'dist', f'gmsh-{GMSH_FULLVER}-py3-none-any.whl'), os.path.join(WORK_DIR, PYTHON_WHEEL))

    print_header('PYTHON WHEEL BUILD COMPLETED!')

    result = subprocess.run(['sha256sum', os.path.join(WORK_DIR, PYTHON_WHEEL)], stdout=subprocess.PIPE, text=True, check=True)
    print_step(f'Wheel : {os.path.join(WORK_DIR, PYTHON_WHEEL)}')
    print_step('SHA256: {}'.format(result.stdout.split(' ')[0]))


# Run the build steps in order
if __name__ == '__main__':
    clean()
    install_ninja()
    # Build all dependencies
    build_zlib()
    # build_minizip()
    build_hdf5()
    build_tcl()
    build_freetype()
    build_gperf()
    build_fontconfig()
    build_libxft()
    build_tk()
    build_libpng()
    build_libjpeg()
    build_fltk()
    build_cgns()
    build_occt()
    # build_glu()
    build_gmsh()

    # Package the Gmsh Python wheel
    package()
