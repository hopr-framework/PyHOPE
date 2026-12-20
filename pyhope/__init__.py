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
from pyhope import __lazy                 # noqa: F401
from collections import namedtuple
from collections.abc import Callable
from contextlib import contextmanager
from functools import update_wrapper
from typing import final
from typing import ParamSpec, TypeVar
# ----------------------------------------------------------------------------------------------------------------------------------
# Third-party libraries
# ----------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------
# Typing libraries
# ----------------------------------------------------------------------------------------------------------------------------------
import typing
if typing.TYPE_CHECKING:
    from types import GeneratorType
# ----------------------------------------------------------------------------------------------------------------------------------
# Local imports
# ----------------------------------------------------------------------------------------------------------------------------------
P = ParamSpec('P')
R = TypeVar(  'R')
# ==================================================================================================================================


def _staticwrapper(func: Callable[P, R]) -> Callable[P, R]:
    """ Custom helper to lift the (annotations, doc, etc.) to the staticmethod
    """
    # Create a wrapper that carries the metadata
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return func(*args, **kwargs)

    # Lift metadata (annotations, doc, etc.) to the wrapper
    update_wrapper(wrapper, func)

    # Convert the metadata-rich wrapper into a staticmethod
    return staticmethod(wrapper)


@final
class Basis:
    """ Basis class to hold all basis related functions and variables
    """
    # Local imports ----------------------------------------
    from pyhope.basis.basis_basis import legendre_gauss_nodes, legendre_gauss_lobatto_nodes
    from pyhope.basis.basis_basis import barycentric_weights
    from pyhope.basis.basis_basis import polynomial_derivative_matrix, polynomial_derivative_matrix_prism
    from pyhope.basis.basis_basis import polynomial_derivative_matrix_pyram, polynomial_derivative_matrix_tetra
    from pyhope.basis.basis_basis import lagrange_interpolation_polys, calc_vandermonde
    from pyhope.basis.basis_basis import change_basis_3D, change_basis_2D, change_basis_1D
    from pyhope.basis.basis_basis import equi_nodes_prism, equi_nodes_pyram, equi_nodes_tetra
    from pyhope.basis.basis_basis import evaluate_jacobian, evaluate_jacobian_simplex
    # ------------------------------------------------------
    legendre_gauss_nodes               = _staticwrapper(legendre_gauss_nodes)
    legendre_gauss_lobatto_nodes       = _staticwrapper(legendre_gauss_lobatto_nodes)
    barycentric_weights                = _staticwrapper(barycentric_weights)
    polynomial_derivative_matrix       = _staticwrapper(polynomial_derivative_matrix)
    polynomial_derivative_matrix_prism = _staticwrapper(polynomial_derivative_matrix_prism)
    polynomial_derivative_matrix_pyram = _staticwrapper(polynomial_derivative_matrix_pyram)
    polynomial_derivative_matrix_tetra = _staticwrapper(polynomial_derivative_matrix_tetra)
    lagrange_interpolation_polys       = _staticwrapper(lagrange_interpolation_polys)
    calc_vandermonde                   = _staticwrapper(calc_vandermonde)
    change_basis_3D                    = _staticwrapper(change_basis_3D)
    change_basis_2D                    = _staticwrapper(change_basis_2D)
    change_basis_1D                    = _staticwrapper(change_basis_1D)
    equi_nodes_prism                   = _staticwrapper(equi_nodes_prism)
    equi_nodes_pyram                   = _staticwrapper(equi_nodes_pyram)
    equi_nodes_tetra                   = _staticwrapper(equi_nodes_tetra)
    evaluate_jacobian                  = _staticwrapper(evaluate_jacobian)
    evaluate_jacobian_simplex          = _staticwrapper(evaluate_jacobian_simplex)


@final
class Mapping:
    """ Mapping class to hold all mapping related functions and variables
    """
    # Local imports ----------------------------------------
    from pyhope.mesh.mesh_common import LINMAP
    # ------------------------------------------------------
    mesh_format_to_tensor_product      = _staticwrapper(LINMAP)


# Define a named tuple to hold the mesh data
MeshContainer = namedtuple('Mesh',   # ty: ignore [mismatched-namedtuple-name]
                          ['mesh',   # The generated mesh object
                           'nGeo',   # Polynomial order
                           'bcs',    # Boundary conditions
                           'vvs',    # Periodic vectors
                           'elems',  # Elements
                           'sides'   # Sides
                          ])


@contextmanager
def Mesh(*args: str, stdout: bool = False, stderr: bool = True) -> GeneratorType:
    """ Mesh context manager to generate a mesh from a given file

        Args:
            *args: The mesh file path(s) to be processed
            stdout (bool): If False, standard output is suppressed
            stderr (bool): If False, standard error  is suppressed

        Yields:
            Mesh: An object containing the generated mesh and its properties
    """
    # Standard libraries -----------------------------------
    import os
    # Third-party libraries --------------------------------
    import h5py
    from contextlib import redirect_stdout, redirect_stderr, ExitStack
    # Local imports ----------------------------------------
    import pyhope.config.config as config
    import pyhope.mesh.mesh_vars as mesh_vars
    from pyhope.common.common import DefineCommon, InitCommon
    from pyhope.io.io import DefineIO, InitIO
    from pyhope.mesh.connect.connect import ConnectMesh
    from pyhope.mesh.mesh import DefineMesh, InitMesh, GenerateMesh
    from pyhope.mesh.mesh_sides import GenerateSides
    from pyhope.readintools.readintools import DefineConfig, ReadConfig
    # ------------------------------------------------------

    try:
        # Check if the arguments provided are valid mesh files
        if not args:
            raise ValueError('No mesh file provided.')

        for arg in args:
            # Check if the argument is a valid file path
            if not os.path.isfile(arg):
                raise FileNotFoundError(f'Mesh file not found: {arg}')

            # Check if the argument is a valid HDF5 file
            if not h5py.is_hdf5(arg):
                raise ValueError(f'Mesh file not a valid HDF5 file: {arg}')

        # Suppress output to standard output
        with ExitStack() as stack, open(os.devnull, 'w', encoding='utf-8') as null:
            if not stdout:
                stack.enter_context(redirect_stdout(null))
            if not stderr:
                stack.enter_context(redirect_stderr(null))

            # Perform the reduced PyHOPE initialization
            with DefineConfig() as dc:
                config.prms = dc
                DefineCommon()
                DefineIO()
                DefineMesh()

            with ReadConfig(args[0]) as rc:
                config.params = rc

            # Read-in required parameters
            InitCommon()
            InitIO()
            InitMesh()

            # Generate the actual mesh
            GenerateMesh()

            # Build our data structures
            GenerateSides()
            ConnectMesh()

        # Export mesh variables
        mesh  = mesh_vars.mesh

        nGeo  = mesh_vars.nGeo
        bcs   = mesh_vars.bcs
        vvs   = mesh_vars.vvs

        elems = mesh_vars.elems
        sides = mesh_vars.sides

        yield MeshContainer(mesh  = mesh,   # noqa: E251
                            nGeo  = nGeo,   # noqa: E251
                            bcs   = bcs,    # noqa: E251
                            vvs   = vvs,    # noqa: E251
                            elems = elems,  # noqa: E251
                            sides = sides   # noqa: E251
                           )

    finally:
        # Cleanup resources after exiting the context
        del mesh_vars.mesh
        del mesh_vars.nGeo
        del mesh_vars.bcs
        del mesh_vars.elems
        del mesh_vars.sides
