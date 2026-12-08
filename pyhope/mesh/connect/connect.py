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
# import copy
import gc
import sys
from collections import defaultdict
from itertools import chain
from typing import Final, Optional, cast
# from multiprocessing import Pool
# ----------------------------------------------------------------------------------------------------------------------------------
# Third-party libraries
# ----------------------------------------------------------------------------------------------------------------------------------
import numpy as np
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
import pyhope.output.output as hopout
# ----------------------------------------------------------------------------------------------------------------------------------
# Local definitions
# ----------------------------------------------------------------------------------------------------------------------------------
# ==================================================================================================================================


def flip_analytic(side: int, nbside: npt.NDArray) -> int:
    """ Determines the flip of the side-to-side connection based on the analytic side ID
        flip = 1 : 1st node of neighbor side = 1st node of side
        flip = 2 : 2nd node of neighbor side = 1st node of side
        flip = 3 : 3rd node of neighbor side = 1st node of side
        flip = 4 : 4th node of neighbor side = 1st node of side
    """
    # Local imports ----------------------------------------
    from pyhope.common.common import find_index
    # ------------------------------------------------------
    # PERF: Finding in list is faster than numpy
    # return int(np.nonzero(nbside == side)[0])
    return find_index(nbside, side)


def stack_corners(sides: list) -> npt.NDArray:
    """ Corner nodes of all sides (nSides, 4), triangles are padded with -1
    """
    nSides = len(sides)
    try:
        corners = np.array([s.corners for s in sides], dtype=np.int64)
    except ValueError:  # Mixed triangles and quadrilaterals
        corners = np.full((nSides, 4), -1, dtype=np.int64)
        lengths = np.fromiter((len(s.corners) for s in sides), dtype=np.int64, count=nSides)
        for nCorners in (3, 4):
            ids = np.flatnonzero(lengths == nCorners)
            if ids.size > 0:
                corners[ids, :nCorners] = np.array([sides[i].corners for i in ids], dtype=np.int64)
        return corners

    if corners.shape[1] == 3:  # Only triangles, pad at the end so that the first column is always a corner
        corners = np.pad(corners, ((0, 0), (0, 1)), constant_values=-1)

    return corners


def side_keys(corners: npt.NDArray) -> list[int]:
    """ Build side keys from sorted corner nodes
    """
    # Two sides share a key if they share all corners, triangles are padded with -1
    return [hash(tuple(c) if c[0] >= 0 else tuple(c[1:])) for c in np.sort(corners, axis=1).tolist()]


def connect_sides(sideIDs: list[int], sides: list, flipID: int) -> None:
    """ Connect the master and slave sides
    """
    # sides[sideIDs[0]].update(
    #     # Master side contains positive global side ID
    #     MS         = 1,                         # noqa: E251
    #     connection = sideIDs[1],                # noqa: E251
    #     flip       = flipID,                    # noqa: E251
    #     nbLocSide  = sides[sideIDs[1]].locSide  # noqa: E251
    # )
    # sides[sideIDs[1]].update(
    #     MS         = 0,                         # noqa: E251
    #     connection = sideIDs[0],                # noqa: E251
    #     flip       = flipID,                    # noqa: E251
    #     nbLocSide  = sides[sideIDs[0]].locSide  # noqa: E251
    # )
    # Periodic sides must be sorted along the SFC
    sideIDs: Final[list[int]] = sorted(sideIDs)
    masterSide = sides[sideIDs[0]]
    slaveSide  = sides[sideIDs[1]]

    masterSide.MS         = 1                          # noqa: E251
    masterSide.connection = sideIDs[1]                 # noqa: E251
    masterSide.flip       = flipID                     # noqa: E251
    # masterSide.nbLocSide  = sides[sideIDs[1]].locSide  # noqa: E251
    slaveSide.MS          = 0                          # noqa: E251
    slaveSide.connection  = sideIDs[0]                 # noqa: E251
    slaveSide.flip        = flipID                     # noqa: E251
    # slaveSide.nbLocSide   = sides[sideIDs[0]].locSide  # noqa: E251


def connect_plain_sides(sides: list, corners: npt.NDArray, pairs: npt.NDArray) -> None:
    """ Connect all pairs of sides
        > Only valid for sides without boundary condition
    """
    first, second = pairs[:, 0], pairs[:, 1]
    hit  = corners[second] == corners[first, :1]
    flip = np.where(hit.any(axis=1), hit.argmax(axis=1), -1) + 1

    # Periodic sides must be sorted along the SFC, the master side is the one with the lower ID
    master = np.minimum(first, second).tolist()
    slave  = np.maximum(first, second).tolist()

    for iMaster, iSlave, flipID in zip(master, slave, flip.tolist(), strict=True):
        masterSide = sides[iMaster]
        slaveSide  = sides[iSlave]

        masterSide.MS         = 1                      # noqa: E251
        masterSide.connection = iSlave                 # noqa: E251
        masterSide.flip       = flipID                 # noqa: E251
        slaveSide.MS          = 0                      # noqa: E251
        slaveSide.connection  = iMaster                # noqa: E251
        slaveSide.flip        = flipID                 # noqa: E251


def find_bc_index(bcs: list | tuple, key: str) -> Optional[int]:
    """ Find the index of a BC from its name in the list of BCs
    """
    for iBC, bc in enumerate(bcs):
        if key == bc.name:
            return iBC
        # Try again without the leading 'BC_'
        if key[:3] == 'BC_' and key[3:] == bc.name or \
           key[:3] == 'bc_' and key[3:] == bc.name:
            return iBC
    return None


# def find_closest_side(points: npt.NDArray, stree: KDTree, tol: float, msg: str, doMortars: bool = False) -> int:
#     """ Query the tree for the closest side
#     """
#     trSide = stree.query(points)
#
#     # Check if the found side is within tolerance
#     # trSide contains the Euclidean distance and the index of the
#     # opposing side in the nbFaceSet
#     if trSide[0] > tol:
#         # Mortar sides are allowed to be not connected
#         if doMortars:
#             return -1
#
#         hopout.error(f'Could not find {msg} side within tolerance {tol}, exiting...', traceback=True)
#     return cast(int, trSide[1])


# def get_side_id(corners: npt.NDArray, side_dict: dict) -> int:
#     """ Get sorted corners and hash them to get the side ID
#     """
#     corners_hash = hash(np.sort(corners).tobytes())
#     return side_dict[corners_hash][0]


def side_centers(sides: list, points: npt.NDArray) -> npt.NDArray:
    """ Centers of the given sides
    """
    if len({len(s.corners) for s in sides}) == 1:
        corners = np.array([s.corners for s in sides], dtype=np.int64)
        return points[corners].mean(axis=1)

    return np.array([np.mean(points[s.corners], axis=0) for s in sides])


def get_nonconnected_sides(sides: list, mesh: meshio.Mesh) -> tuple[tuple, npt.NDArray]:
    """ Get a list of internal sides that are not connected to any
        other side together with a list of their centers
    """
    # Local imports ----------------------------------------
    import pyhope.mesh.mesh_vars as mesh_vars
    # ------------------------------------------------------
    # Update the list
    nConnSide   = tuple(s for s in sides if   s.connection is None  # noqa: E271
                                         and (s.bcid is None or mesh_vars.bcs[s.bcid].type[0] in (0, 1, 100)))

    nConnCenter = side_centers(nConnSide, mesh.points)
    return nConnSide, nConnCenter


def periodic_pair_nodes(sides: tuple, elems: tuple) -> tuple[npt.NDArray, npt.NDArray]:
    """ Return the matched master and slave node IDs of a periodic side pair
    """
    # Local imports ----------------------------------------
    import pyhope.mesh.mesh_vars as mesh_vars
    from pyhope.mesh.mesh_common import sidetovol2
    # ------------------------------------------------------
    nGeo:     Final[int] = mesh_vars.nGeo
    elemType: Final[int] = elems[0].type

    # Map the meshio nodes to the tensor-product nodes
    nodes   = elems[0].nodes[sidetovol2(nGeo, 0            , sides[0].face, elemType)]
    nbNodes = elems[1].nodes[sidetovol2(nGeo, sides[1].flip, sides[1].face, elemType)]

    # INFO: THIS CURRENTLY MIGHT NOT WORK SINCE WE POTENTIALLY ONLY HAVE THE CORNER NODES AVAILABLE
    try:
        # Translate to periodic nodes
        nbCheck = np.vectorize(lambda s: mesh_vars.periNodes[(s, mesh_vars.bcs[sides[1].bcid].name)], otypes=[int])(nbNodes)

        # Check if the node IDs match
        if not np.array_equal(nodes, nbCheck):
            # Print the node IDs
            print(hopout.warn(f'NodeIDs side[-]: {nodes  }'))
            print(hopout.warn(f'NodeIDs side[+]: {nbCheck}'))
            hopout.error('Error in periodic update, node IDs do not match!')
    # Fallback to comparison of physical coordinates
    except KeyError:
        pass

    return nodes, nbNodes


def periodic_update(pairs: list[tuple[npt.NDArray, npt.NDArray, npt.NDArray]]) -> None:
    """ Update the mesh after connecting periodic sides
    """
    # Local imports ----------------------------------------
    import pyhope.mesh.mesh_vars as mesh_vars
    # ------------------------------------------------------
    points: Final[npt.NDArray] = mesh_vars.mesh.points
    tol:    Final[float]       = mesh_vars.tolPeriodic

    refPoints:    Final[npt.NDArray] = points.copy()
    targetSum:    npt.NDArray        = np.zeros_like(points, dtype=float)
    targetCount:  npt.NDArray        = np.zeros(len(points), dtype=np.int64)

    for nodes, nbNodes, vv in pairs:
        # Check if periodic vector matches using vectorized np.allclose
        if not np.allclose(refPoints[nodes] + vv, refPoints[nbNodes], rtol=tol, atol=tol):
            # Print the node coordinates
            print(hopout.warn(f'Coordinates side[-]: {refPoints[nodes]  }'))
            print(hopout.warn(f'Coordinates side[+]: {refPoints[nbNodes]}'))
            hopout.error('Error in periodic update, periodic vector does not match!')

        # Calculate the center for both points
        centers = 0.5 * (refPoints[nodes] + refPoints[nbNodes])

        # Update the mesh points for both node and nbNode
        np.add.at(targetSum,   nodes,   centers - 0.5*vv)
        np.add.at(targetSum,   nbNodes, centers + 0.5*vv)
        np.add.at(targetCount, nodes,   1)
        np.add.at(targetCount, nbNodes, 1)

    # Write each touched node as the average of its targets
    touched = targetCount > 0
    points[touched] = targetSum[touched] / targetCount[touched, None]


# PERF: The parallel version does not really speed up the process
# def init_side_worker(s) -> None:
#     """ Initialize the worker with the side data
#     """
#     global worker_sides
#     worker_sides = s


# PERF: The parallel version does not really speed up the process
# def compute_side_hash(side) -> tuple:
#     """ Compute the hash of the side using the global sides
#     """
#     sorted_bytes = np.sort(worker_sides[side].corners).tobytes()
#     return side, hash(sorted_bytes)


def ConnectMesh() -> None:
    # Local imports ----------------------------------------
    import pyhope.io.io_vars as io_vars
    import pyhope.mesh.mesh_vars as mesh_vars
    from pyhope.common.common_progress import ProgressBar
    # from pyhope.common.common_vars import np_mtp
    from pyhope.io.io_debug import DebugIO
    from pyhope.io.io_vars import MeshFormat, ELEM, ELEMTYPE, SIDE
    from pyhope.readintools.readintools import CountOption, GetLogical, GetIntFromStr
    from pyhope.mesh.connect.connect_mortar import ConnectMortar
    # from pyhope.mesh.mesh_common import sidetovol2
    from pyhope.mesh.mesh_common import face_to_nodes
    # ------------------------------------------------------

    match io_vars.outputformat:
        case MeshFormat.HDF5.value:
            pass
        case _:
            return

    hopout.separator()
    hopout.info('CONNECT MESH...')
    hopout.sep()

    mesh_vars.doPeriodicCorrect = GetLogical(   'doPeriodicCorrect')
    mesh_vars.doMortars         = GetLogical(   'doMortars')
    mesh_vars.doMortarRebuild   = GetIntFromStr('doMortarRebuild')
    doPeriodicCorrect = mesh_vars.doPeriodicCorrect
    doMortars         = mesh_vars.doMortars

    # Temporally disable the garbage collector
    gc.disable()

    mesh    = mesh_vars.mesh
    elems   = mesh_vars.elems
    sides   = mesh_vars.sides
    nGeo    = mesh_vars.nGeo

    # Native meshio data
    points: Final[npt.NDArray] = mesh.points
    cells:  Final[list]        = mesh.cells
    csets:  Final[dict]        = mesh.cell_sets
    cdict:  Final[dict]        = mesh.cells_dict

    # Set BC and periodic sides
    bcs:    Final[tuple]       = tuple(mesh_vars.bcs)
    vvs:    Final[tuple]       = tuple(mesh_vars.vvs)

    checkInternalBoundaries   = True
    if CountOption('CheckInternalBoundaries') > 0:
        checkInternalBoundaries = GetLogical('CheckInternalBoundaries')

    # Consistency check for 2D boundary conditions
    prefixes: Final[tuple[str]] = ('quad', 'triangle')
    if not any(k.startswith(p) for p in prefixes for k in cdict):  # pragma: no cover
        if bcs is not None and len(bcs) > 0:
            print(hopout.warn(f'Detected boundary conditions {[bc.name for bc in bcs]}'))
        hopout.error('Could not find any 2D boundary conditions, exiting...')

    # Use a moderate chunk size to bound intermediate progress updates
    chunk = max(1, min(1000, max(10, int(len(sides)/(400)))))
    bar = ProgressBar(value=len(sides), title='│                 Preparing Sides', length=33, chunk=chunk, threshold=1)

    # Map sides to BC
    # > Create a dict containing only the face corners
    # PERF: The parallel version does not really speed up the process
    # if np_mtp > 0:
    #     # Run in parallel with a chunk size
    #     # > Dispatch the tasks to the workers, minimum 10 tasks per worker, maximum 1000 tasks per worker
    #     sides_lst = tuple(s for elem in elems for s in elem.sides)
    #     with Pool(processes=np_mtp, initializer=init_side_worker, initargs=(sides,)) as pool:
    #         results = pool.map(compute_side_hash, sides_lst)
    #     side_corners = dict(results)
    # else:
    #     side_corners = {side: hash(np.sort(sides[side].corners).tobytes()) for elem in elems for side in elem.sides}

    # Build the reverse dictionary
    sideCorners = stack_corners(sides)
    sideKeys    = side_keys(sideCorners)
    corner_side = defaultdict(list)
    for side in chain.from_iterable(cast(list | np.ndarray, elem.sides) for elem in cast(list[ELEM], elems)):
        corner_side[sideKeys[side]].append(side)

    # > Create a dict containing only the periodic corners
    peri_corners = {}

    # Find the mapping to the (N-1)-dim elements
    csetMap = { key: tuple(i for i, cell in enumerate(cset) if cell is not None and cast(np.ndarray, cell).size > 0)
                             for key, cset in csets.items()}

    bar.title('│                Processing Sides')
    for key, cset in csets.items():
        # Check if the set is a BC
        bcID = find_bc_index(bcs, key)

        # Ignore the volume zones
        volumeBC = False
        for iMap in csetMap[key]:
            if not any(s in tuple(cdict)[iMap] for s in ('quad', 'triangle')):
                volumeBC = True
                break
        if volumeBC:
            continue

        if bcID is None:
            hopout.error(f'Could not find BC {key} in list, exiting...')

        # Get the list of sides
        for iMap in csetMap[key]:
            # Cache cell types for this mapping to avoid repeated list creation
            cell_types = tuple(cdict)[iMap]
            # Only 2D faces
            if not any(s in cell_types for s in prefixes):
                continue

            iBCsides = np.array(cset[iMap]).astype(int)
            mapFaces = cells[iMap].data
            # Support for hybrid meshes
            nCorners = 4 if 'quad' in cell_types else 3

            # Map the unique BC sides to our non-unique elem sides
            for iSide in iBCsides:
                # Get the corner nodes
                corners = hash(tuple(sorted(mapFaces[iSide][:nCorners])))

                if corners not in corner_side:
                    print()
                    print(hopout.warn('Malformatted side corners, exiting...'))
                    corners = np.sort(mapFaces[iSide][:nCorners])
                    print(hopout.warn(f'> Side {cell_types}, Nodes {corners}'))
                    for corner in corners:
                        print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in mesh.points[corner]) + ']'))
                    # traceback.print_stack(file=sys.stdout)
                    sys.exit(1)

                # Boundary faces are unique, except for inner/periodic sides
                if len(corner_side[corners]) == 0:
                    continue

                # sideID  = find_keys(face_corners, corners)
                sideIDs = corner_side[corners]
                # Multiple sides with the same corners are only allowed for inner [0,100] and periodic [1] BCs
                match cast(np.ndarray, bcs[bcID].type)[0]:
                    case 0 | 100:  # Inner side
                        pass
                    case 1:        # Periodic side
                        # Only take the first (positive BC_alpha) side
                        sideIDs = [sideIDs[0]]
                    case _:        # Boundary side
                        # Abort if there are multiple sides with the same corners
                        if len(sideIDs) > 1 and checkInternalBoundaries:
                            hopout.error(f'Found internal face with multiple BCs [{bcID}], exiting...', traceback=True)

                for sideID in sideIDs:
                    # sides[sideID].update(bcid=bcID)
                    sides[sideID].bcid = bcID

                    # Add the periodic nodes of the periodic sides to the side_corners
                    # > Only negative BC_alpha allowed here
                    if cast(np.ndarray, bcs[bcID].type)[0] == 1 and \
                       cast(np.ndarray, bcs[bcID].type)[3]  > 0:
                        pNodes = hash(tuple(sorted(mesh_vars.periNodes[(s, key)] for s in mapFaces[iSide][:nCorners])))
                        peri_corners[sideID] = pNodes
                        # Update the reverse dictionary immediately
                        corner_side[pNodes].append(sideID)

                    if cast(np.ndarray, bcs[bcID].type)[0] not in (0, 1, 100):
                        bar.step()

    # Try to connect the inner / periodic sides
    passedTypes = {}
    internal    = []
    for val in corner_side.values():
        match len(val):
            case 1:  # BC side
                continue
            case 2:  # Internal side
                internal.append(val)
            case _:  # Zero or more than 2 sides
                hopout.error('Found internal side with more than two adjacent elements, exiting...', traceback=True)

    # Connect sides without any boundary condition
    internal = np.array(internal, dtype=np.int64).reshape(-1, 2)
    hasBC    = np.fromiter((s.bcid is not None for s in cast(list | np.ndarray, sides)), dtype=bool, count=len(sides))
    plain    = ~hasBC[internal].any(axis=1)
    connect_plain_sides(sides, sideCorners, internal[plain])

    bar.step(2*int(np.count_nonzero(plain)))

    # Periodic node pairs are collected here and applied once after the loop
    periodicPairs: list[tuple[npt.NDArray, npt.NDArray, npt.NDArray]] = []

    # The remaining sides carry an inner / periodic BC
    for val in internal[~plain].tolist():
        sideIDs   = val
        # Flip pyramids
        # if elems[sides[sideIDs[0]].elemID].type % 10 != 5 and \
        #    elems[sides[sideIDs[1]].elemID].type % 10 == 5:
        #     sideIDs   = sideIDs[::-1]

        side0     = sides[sideIDs[0]]
        side1     = sides[sideIDs[1]]

        # Ignore true BCs on inner faces for connect
        if side0.bcid is not None:
            if side1.bcid is None:
                hopout.error('Found internal face with one BC, exiting...')
            if bcs[side0.bcid].type[0] not in (0, 1, 100):
                continue

        corners   = side0.corners
        nbcorners = side1.corners

        # Translate to periodic nodes if required
        if side0.bcid is not None and side1.bcid is not None and bcs[side1.bcid].type[0] == 1:
            nbcorners = np.fromiter((mesh_vars.periNodes[(s, bcs[side1.bcid].name)] for s in side1.corners), dtype=int)

        # Connect the sides
        connect_sides(sideIDs, sides, flip_analytic(corners[0], nbcorners) + 1)
        # Update the progress bar
        bar.step(2)

        # Use guard clauses to avoid unnecessary checks
        if side0.bcid is None:
            continue     # No boundary condition on first side
        if bcs[side0.bcid].type[0] != 1:
            continue     # Not a periodic BC on first side
        if bcs[side1.bcid].type[0] != 1:
            hopout.error('Found internal side with inconsistent BC types, exiting...')
        if not doPeriodicCorrect:
            continue     # Periodic correction not enabled

        # At this point, we know both sides have periodic BCs
        iVV = bcs[side0.bcid].type[3]
        VV  = vvs[np.abs(iVV) - 1]['Dir'] * np.sign(iVV)
        locSides = tuple(sides[s]        for s in sideIDs)  # noqa: E272
        locElems = tuple(elems[s.elemID] for s in locSides)

        # Only update hexahedral elements
        if any(e.type % 10 != 8 for e in locElems):
            for e in locElems:
                passedTypes[e.type] = passedTypes.get(e.type, 0) + 1
        else:
            nodes, nbNodes = periodic_pair_nodes(locSides, locElems)
            periodicPairs.append((nodes, nbNodes, VV))

    # Apply all periodic corrections
    if doPeriodicCorrect:
        periodic_update(periodicPairs)

    if passedTypes:
        print(hopout.warn(hopout.Colors.WARN + '─'*(46-16) + hopout.Colors.END))
        print(hopout.warn('Periodic correction skipped for elements:'))
        print(hopout.warn(hopout.Colors.WARN + '─'*(46-16) + hopout.Colors.END))
        for elemType in ELEM.TYPES:
            if elemType in passedTypes and passedTypes[elemType] > 0:
                print(hopout.warn( ELEMTYPE(elemType) + f': {passedTypes[elemType]:12d}'))

    nConnSide, nConnCenter = get_nonconnected_sides(sides, mesh)

    # Mortar sides
    mesh_vars.hasMortars = len(nConnSide) > 0

    if doMortars:
        # Connect the mortar sides
        elems, sides = ConnectMortar(nConnSide, nConnCenter, elems, sides, bar)

    # Close the progress bar
    bar.close()

    nConnSide, _ = get_nonconnected_sides(sides, mesh)
    if len(nConnSide) > 0:
        hopout.info('')  # Empty line for spacing
        for side in nConnSide:
            print(hopout.warn(f'> Element {side.elemID+1}, Side {side.face}, Side {side.sideID+1}'))  # noqa: E501
            elem  = elems[side.elemID]
            # nodes = elem.nodes[sidetovol2(nGeo, 0     , side.face, elem.type)]
            nodes = np.transpose(np.array([elem.nodes[s] for s in face_to_nodes(side.face, elem.type, nGeo)]))
            if elem.type % 10 == 8:
                nodes = np.transpose(points[nodes]         , axes=(2, 0, 1))
                print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in nodes[:,  0,  0]) + ']'))
                print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in nodes[:,  0, -1]) + ']'))
                print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in nodes[:, -1,  0]) + ']'))
                print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in nodes[:, -1, -1]) + ']'))
                if side is not nConnSide[-1]:
                    hopout.info('')  # Empty line for spacing
            else:
                nodes = points[nodes]
                for node in nodes:
                    print(hopout.warn('- Coordinates  : [' + ' '.join(f'{s:13.8f}' for s in node) + ']'))
                if side is not nConnSide[-1]:
                    hopout.info('')  # Empty line for spacing

        # Write a low-order debug mesh if requested
        if io_vars.debugmesh:
            hopout.info('')
            DebugIO(errSides=[s.sideID for s in nConnSide])

        hopout.error('Could not connect {} / {} side{}'.format(len(nConnSide), len(sides), '' if len(sides) == 1 else 's'))

    # Count the sides
    nsides             = len(sides)
    sides_conn         = np.empty(nsides, dtype=bool)
    sides_bc           = np.empty(nsides, dtype=bool)
    sides_periodic     = np.empty(nsides, dtype=bool)
    sides_mortar_big   = np.empty(nsides, dtype=bool)
    sides_mortar_small = np.empty(nsides, dtype=bool)

    for i, s in enumerate(cast(list[SIDE], sides)):
        sides_conn[        i] = s.connection is not None
        sides_bc[          i] = s.bcid       is not None and bcs[s.bcid].type[0] != 100  # noqa: E272
        sides_periodic[    i] = s.bcid       is not None and bcs[s.bcid].type[0] == 1    # noqa: E272
        sides_mortar_big[  i] = s.connection is not None and s.connection < 0
        sides_mortar_small[i] = s.locMortar  is not None                                 # noqa: E272

    # Count each type of side
    ninnersides        = np.sum( sides_conn & ~sides_bc       & ~sides_mortar_small & ~sides_mortar_big)
    nperiodicsides     = np.sum( sides_conn &  sides_periodic & ~sides_mortar_small & ~sides_mortar_big)
    nbcsides           = np.sum(~sides_conn &  sides_bc       & ~sides_mortar_small & ~sides_mortar_big)
    nmortarbigsides    = np.sum(                                                       sides_mortar_big)
    nmortarsmallsides  = np.sum(                                 sides_mortar_small                    )
    nsides             = len(sides) - nmortarsmallsides

    hopout.sep()
    hopout.info(f' Number of sides                : {nsides:12d}')
    hopout.info(f' Number of inner sides          : {ninnersides:12d}')
    hopout.info(f' Number of mortar sides (big)   : {nmortarbigsides:12d}')
    hopout.info(f' Number of mortar sides (small) : {nmortarsmallsides:12d}')
    hopout.info(f' Number of boundary sides       : {nbcsides:12d}')
    hopout.info(f' Number of periodic sides       : {nperiodicsides:12d}')

    mesh_vars.sides = sides
    mesh_vars.elems = elems

    # Clean-up
    del sides_conn, sides_bc, sides_periodic, sides_mortar_big, sides_mortar_small

    # Run garbage collector to release memory
    gc.collect()
    gc.enable()

    # hopout.sep()
    # hopout.info('CONNECT MESH DONE!')
