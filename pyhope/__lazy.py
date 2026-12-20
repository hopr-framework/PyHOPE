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
from __future__ import annotations
import os
import sys
# ----------------------------------------------------------------------------------------------------------------------------------
# Third-party libraries
# ----------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------
# Local imports
# ----------------------------------------------------------------------------------------------------------------------------------
# ==================================================================================================================================

# Top-level eager packages (importing)
EAGER_IN = frozenset({
    'meshio',
    })

# Top-level eager packages (imported)
EAGER_OF = frozenset({
    })

_ROOT = __name__.partition('.')[0]  # 'pyhope'


def _hit(name: str, tokens: frozenset[str]) -> bool:  # pragma: no cover
    return any(name == t or (t.partition('.')[0] != _ROOT and name.startswith(t + '.')) for t in tokens)


def _keep_lazy(importing: str | None, imported: str, fromlist: tuple[str, ...] | None = None) -> bool:  # noqa: F841
    """ Called by the interpreter for every import that would otherwise be lazy
    """
    try:  # pragma: no cover
        return not (_hit(importing or '', EAGER_IN) or _hit(imported, EAGER_OF))
    except Exception:  # pragma: no cover
        return False


def enable() -> bool:
    """ Activate the policy. Returns True if lazy imports are active
    """
    if os.environ.get('PYHOPE_LAZY_IMPORTS', '1') == '0':  # pragma: no cover
        return False

    # Python < 3.15 does not know lazy imports
    if not hasattr(sys, 'set_lazy_imports_filter'):  # pragma: no cover
        return False

    sys.set_lazy_imports_filter(_keep_lazy)
    sys.set_lazy_imports('all')
    return True


ACTIVE = enable()           # noqa: F841
