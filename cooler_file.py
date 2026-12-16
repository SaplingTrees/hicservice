import cooler
import h5py
from pathlib import Path
from typing import cast

import numpy as np
from fastapi import HTTPException
import math


TILE_SIZE = 256


class CoolFile:
    def __init__(self, path: Path):
        self.filepath = path
        self.name = path.stem
        self.is_multires = True
        self.n_levels = 1
        self.resolutions = []
        self.sizes = []
        self.chromosomes = {}
        self.open(path)

    def open(self, filepath):
        if cooler.fileops.is_cooler(str(filepath)) and filepath.suffix != ".mcool":
            self.is_multires = False
            self.n_levels = 1
            c: cooler.Cooler = cooler.Cooler(str(filepath))
            info = c.info
            self.resolutions = [info['bin-size']]
            self.sizes = [info['nbins']]
            chromosomes = c.chroms()[:]
            self.chromosomes = dict(zip(chromosomes["name"], chromosomes["length"]))
        else:
            with h5py.File(str(filepath), "r") as f:
                self.is_multires = True
                resolutions = [int(res) for res in cast(h5py.Group, f["resolutions"]).keys()]
                resolutions.sort(reverse=True)
                self.n_levels = len(resolutions)
                self.resolutions = list(resolutions)
            sizes = []
            for resolution in self.resolutions:
                c: cooler.Cooler = cooler.Cooler(str(filepath) + "::/resolutions/" + str(resolution))
                sizes.append(int(c.info['nbins']))
            self.sizes = sizes
            c: cooler.Cooler = cooler.Cooler(str(filepath) + "::/resolutions/" + str(self.resolutions[0]))
            chromosomes = c.chroms()[:]
            self.chromosomes = dict(zip(chromosomes["name"], chromosomes["length"]))

    def get_identifier(self):
        return self.name

    def get_info(self):
        return {
            "multires": self.is_multires,
            "levels": self.n_levels,
            "resolutions": self.resolutions,
            "sizes": self.sizes,
            "chromosomes": self.chromosomes,
            "tile_size": TILE_SIZE
        }

    def verify(self):
        for level in range(self.n_levels):
            self.get_region_pos(level, 0, 16, 0, 16, balanced=False)

    def get_chromosome_annotations(self, level: int = 0):
        """
        Cumulative base-pair ranges of the chromosomes as the cooler lays them out.

        Cooler stores ceil(size / resolution) bins for each chromosome, so the
        cumulative matrix offsets are built from rounded-up chromosome sizes.
        Annotation ranges are inclusive of their endpoints, so a chromosome's end
        is the start of its own last bin; the next chromosome starts at the
        following bin, keeping the regions from overlapping.
        """
        c = self.open_cooler(level)
        res = self.resolutions[level]
        result = []
        bin_offset = 0
        for chromosome, size in c.chromsizes.items():
            bins = math.ceil(size / res)
            if bins <= 0:
                continue
            start = bin_offset * res
            bin_offset += bins
            end = (bin_offset - 1) * res
            result.append((chromosome, start, end))
        return result

    def open_cooler(self, level):
        if level >= self.n_levels:
            raise HTTPException(status_code=404, detail=f"Attempted to open cooler with level out of bounds.")

        if self.is_multires:
            return cooler.Cooler(str(self.filepath) + "::resolutions/" + str(self.resolutions[level]))
        else:
            return cooler.Cooler(str(self.filepath))

    def create_tile(self, level, start_x, end_x, start_y, end_y, balanced=False):
        size = self.sizes[level]
        if start_x > size or start_y > size:
            raise ValueError(f"Tile coordinates out of range.")

        c = self.open_cooler(level)
        
        if balanced and not 'weight' in c.bins().columns:
            cooler.balance_cooler(c, store=True)
        data = c.matrix(balance=balanced)
        # TODO: Probably add some safeguards to ensure that start and end values are in bounds of the matrix...
        # TODO 2: Should check how doing the slicing in this way handles cells with no entries
        #  Should be NaNs, but likely will be 0, in which case i need to use a different access method...
        slice = data[start_y:min(end_y, size), start_x:min(end_x, size)]
        cleaned = np.nan_to_num(slice, nan=-1)
        return cleaned

    def get_tile(self, level, tile_x, tile_y, balanced=False, pad=True):
        if level >= self.n_levels:
            raise ValueError(f"Attempted to fetch tile from level out of bounds.")

        start_x = tile_x * TILE_SIZE
        start_y = tile_y * TILE_SIZE

        tile = self.create_tile(level, start_x, start_x + TILE_SIZE, start_y, start_y + TILE_SIZE, balanced)

        if not pad:
            return tile

        height, width = tile.shape
        pad_h = max(0, TILE_SIZE - height)
        pad_w = max(0, TILE_SIZE - width)

        return np.pad(
            tile.astype(float),
            ((0, pad_h), (0, pad_w)),
            mode='constant',
            constant_values=-1
        )

    def get_region_pos(self, level, start_x, end_x, start_y, end_y, balanced=False):
        if level >= self.n_levels:
            raise ValueError(f"Attempted to fetch tile from level out of bounds.")

        # end_x/end_y are inclusive bin indices, matching annotation ranges whose end
        # is the position of their last bin.
        return self.create_tile(level, start_x, end_x + 1, start_y, end_y + 1, balanced)

    def get_region(self, level, region_start_x, region_end_x, region_start_y, region_end_y, balanced=False):
        if level >= self.n_levels:
            raise ValueError(f"Attempted to fetch tile from level out of bounds.")

        resolution = self.resolutions[level]
        return self.create_tile(level,
                                region_start_x // resolution, (region_end_x + resolution) // resolution,
                                region_start_y // resolution, (region_end_y + resolution) // resolution, balanced)
