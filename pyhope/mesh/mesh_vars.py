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
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, unique
from functools import cache
from typing import Final, Optional, final
# ----------------------------------------------------------------------------------------------------------------------------------
# Third-party libraries
# ----------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------
# Typing libraries
# ----------------------------------------------------------------------------------------------------------------------------------
import typing
if typing.TYPE_CHECKING:
    import meshio
    import numpy.typing as npt
# ----------------------------------------------------------------------------------------------------------------------------------
# Local imports
# ----------------------------------------------------------------------------------------------------------------------------------
from pyhope.common.common_vars import Policy
# ----------------------------------------------------------------------------------------------------------------------------------
# Local definitions
# ----------------------------------------------------------------------------------------------------------------------------------
# ==================================================================================================================================
mode     : int                                    # Mesh generation mode (1 - Internal, 2 - External (MeshIO))
mesh     : meshio.Mesh                            # MeshIO object holding the mesh
nGeo     : int                                    # Order of spline-reconstruction for curved surfaces

bcs      : list[BC]                               # [list of dict] - Boundary conditions
vvs      : list                                   # [list of dict] - Periodic vectors

nZones   : int       = 1                          # Number of zones
elemTypes: list[int] = []                         # Element types per zone
elems    : list[ELEM]                             # [list of list] - Element nodes
sides    : list[SIDE]                             # [list of list] - Side    nodes

# Periodic nodes
periNodes: dict                                   # Mapping from the periodic nodes to the master nodes

# Mesh curving
already_curved: bool                              # Flag if mesh is already curved

# Mesh sorting
nElemsIJK: Optional[npt.NDArray]                  # Number of elements in each structured dimension

# Mesh connectitivity
doMortars: bool                                   # Flag if mortars are enabled
doMortarRebuild: Policy                           # Policy if mortars should be rebuilt
doPeriodicCorrect: bool                           # Flag if displacement between periodic elements should be corrected

# Mesh extrusion
doExtrude: bool

# Internal variables
tolInternal: Final[float] = 1.E-10                # Tolerance for mesh connect (internal sides)
tolExternal: Final[float] = 1.E-8                 # Tolerance for mesh connect (external sides)
tolPeriodic: Final[float] = 5.E-2                 # Tolerance for mesh connect (periodic sides)

# Mortars
hasMortars: bool                                  # Flag if mesh has mortars
hasMortarsInterzone: bool                         # Flag if mesh has mortars between zones, potentially requiring rebuild


@unique
class MeshMode(Enum):
    Internal = 1
    External = 3


@unique
class MeshSort(Enum):
    NONE  = 0
    SFC   = 1
    IJK   = 2
    LEX   = 3
    Snake = 4


@unique
class MeshSortSFC(Enum):
    default  = 0
    hilbert  = 1
    hilbertZ = 2
    morton   = 3
    mortonZ  = 4


@dataclass(init=False, repr=False, eq=False, slots=False)
class CGNS:
    regenerate_BCs: bool = False                  # Flag if CGNS needs BC regeneration


@dataclass(init=True, repr=False, eq=False, slots=True)
class SIDE:
    # INFO: This is only valid since we immediately fill it with values
    elemID      : int = None          # ty: ignore[invalid-assignment]
    sideID      : int = None          # ty: ignore[invalid-assignment]
    locSide     : int = None          # ty: ignore[invalid-assignment]
    face        : Optional[str] = None
    corners     : Optional[npt.NDArray] = None
    sideType    : Optional[int] = None
    # Sorting
    globalSideID: Optional[int] = None
    # Connection
    MS          : Optional[int] = None
    connection  : Optional[int] = None
    flip        : Optional[int] = None
    # nbLocSide   : Optional[int] = None
    # Boundary Conditions
    bcid        : Optional[int] = None
    # Mortar
    locMortar   : Optional[int] = None

    # def update(self, **kwargs):
    #     for key, value in kwargs.items():
    #         setattr(self, key, value)

    # def dict(self):
    #     """Return a dictionary of the SIDE object
    #     """
    #     return {key: value for key, value in self.__dict__.items() if value is not None}

    # Comparison operator for bisect
    def __lt__(self, other: ELEM) -> bool:
        return self.sideID < other.sideID


@dataclass(init=True, repr=False, eq=False, slots=True)
class ELEM:
    # INFO: This is only valid since we immediately fill it with values
    type        : int = None          # ty: ignore[invalid-assignment]
    zone        : Optional[int]  = None
    elemID      : int = None          # ty: ignore[invalid-assignment]
    sides       : Optional[list | npt.NDArray] = None
    nodes       : npt.NDArray = None  # ty: ignore[invalid-assignment]
    # Sorting
    elemIJK     : Optional[npt.NDArray] = None
    # Jacobian
    jacobian    : Optional[float] = None
    # FEM connectivity
    edgeInfo    : Optional[dict[int,                    # locEdgeIdx
                                tuple[int,              # locEdge
                                      int | None,       # globalEdge
                                      tuple[int, ...],  # FEMVertexID
                                      tuple[int, ...]   # NodeID
                                     ]
                                ]] = None
    vertexInfo  : Optional[dict[int,                    # locNodeIdx
                                tuple[int,              # FEMVertexID
                                      tuple[int, ...]   # Vertex connectivity
                                     ]
                                ]] = None

    # def update(self, **kwargs):
    #     for key, value in kwargs.items():
    #         setattr(self, key, value)

    # def dict(self):
    #     """Return a dictionary of the ELEM object
    #     """
    #     return {key: value for key, value in self.__dict__.items() if value is not None}

    # Comparison operator for bisect
    def __lt__(self, other: ELEM) -> bool:
        return self.elemID < other.elemID


@dataclass(init=True, repr=False, eq=False, slots=True)
class BC:
    # INFO: This is only valid since we immediately fill it with values
    name        : str                   = field(init=False)
    bcid        : int                   = field(init=False)
    type        : npt.NDArray           = field(init=False)
    dir         : Optional[list]        = None

    # def update(self, **kwargs):
    #     for key, value in kwargs.items():
    #         if hasattr(self, key):
    #             setattr(self, key, value)
    #         else:
    #             raise AttributeError(f'"BC" object has no attribute "{key}"')
    #
    # def dict(self):
    #     """Return a dictionary of the BC object
    #     """
    #     return {key: value for key, value in self.__dict__.items() if value is not None}


@final
class ELEMTYPE:
    type = {'tetra'     : 4,  # noqa: RUF012
            'pyramid'   : 5,
            'wedge'     : 5,
            'hexahedron': 6}
    name = {'tetra'     : 104, 'tetra10'      : 204, 'tetra20'       : 204, 'tetra35'       : 204, 'tetra56'       : 204,  # noqa: RUF012
                               'tetra84'      : 204, 'tetra120'      : 204, 'tetra165'      : 204, 'tetra220'      : 204,
                               'tetra286'     : 204,
            'pyramid'   : 105, 'pyramid13'    : 205, 'pyramid14'     : 205, 'pyramid30'     : 205, 'pyramid55'     : 205,
            'wedge'     : 106, 'wedge15'      : 206, 'wedge18'       : 206, 'wedge40'       : 206, 'wedge75'       : 206,
                               'wedge126'     : 206, 'wedge196'      : 206, 'wedge288'      : 206, 'wedge405'      : 206,
                               'wedge550'     : 206,
            'hexahedron': 108, 'hexahedron20' : 208, 'hexahedron24'  : 208, 'hexahedron27'  : 208, 'hexahedron64'  : 208,
                               'hexahedron125': 208, 'hexahedron216' : 208, 'hexahedron343' : 208, 'hexahedron512' : 208,
                               'hexahedron729': 208, 'hexahedron1000': 208, 'hexahedron1331': 208}
    inam = defaultdict(list)  # noqa: RUF012
    for key, value in name.items():
        inam[value].append(key)


# @final
# @cache
# class SIDETYPE:
#     type = {'tri'      : 3,
#             'quad'     : 4}


@cache
def ELEMMAP(meshioType: str) -> int:
    elemMap = {  # Linear or curved tetrahedron
                 'tetra'     : (104, 204),
                 # Linear or curved pyramid
                 'pyramid'   : (105, 205),
                 # Linear or curved wedge / prism
                 'wedge'     : (106, 206),
                 # Linear or curved hexahedron
                 'hexahedron': (108, 208)}

    for key, (linear, curved) in elemMap.items():
        if key in meshioType:
            return linear if meshioType == key else curved
    raise ValueError(f'Unknown element type {meshioType}')
