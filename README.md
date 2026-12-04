# hicservice

A Python FastAPI server used for serving tiled Hi-C (cooler) data and
preprocessing them.

## Tiles

The existing tile flow is unchanged:

```
GET /datasets
GET /info/{identifier}
GET /data/{identifier}/level/{level}/tile/{x}/{y}/balanced/{balanced}
GET /chromosomes/{identifier}
```

Tiles are 256x256 `float32` blocks of the flattened whole-genome matrix
(chromosomes laid end to end on both axes), gzip-compressed, with the tile
maximum in `X-Tile-Max-Value`.

## Statistics

Data-wide constants are computed once per dataset and resolution by a
background worker started with the server:

```
GET /stats            # readiness of every dataset
GET /stats/{identifier}
```

For each level this includes total contacts, non-zero pixel count, min/max
value, and the per-chromosome / per-distance aggregates used by normalization.
The results are cached in `stats/` (see `stats_dir`).

## Joint normalization

Joint normalization is a group operation over replicate datasets.  The
dedicated endpoint takes an array of dataset keys:

```
POST /normalize
{
  "datasets": ["rep1", "rep2", "rep3"],
  "method": "cyclic_loess",       // or "fastlo", "hic_scale"
  "levels": [0, 1, 2],             // level indices, omit for all
  "iterations": 3,
  "span": 0.5,
  "max_pool": 0.7,
  "loess_bins": 512,
  "universe": "max",               // or "reference"
  "scale_scope": "block"           // or "genome"
}
-> {"normalization_id": "...", "status": "queued"}
```

At submission time the datasets are checked for identical resolutions, matrix
sizes, chromosome names/order/lengths, and (in the worker) identical bin
offsets.  The job runs in the background; poll it with:

```
GET /normalize/{normalization_id}
```

Normalized data is deliberately *not* served through `/data/...`.  Use the
dedicated normalized tile endpoint:

```
GET /normalize/{normalization_id}/dataset/{dataset_key}/level/{level}/tile/{x}/{y}
```

It returns the same gzip/`float32`/`X-Tile-Max-Value` format as the normal tile
endpoint.

### Method notes

* `cyclic_loess` and `hic_scale` are exact functions of per-distance and
  per-block aggregates, so they never revisit individual pixels.
* `span` defaults to 0.5 for `cyclic_loess` and 0.7 for `fastlo`.  R's
  `span = NA` (GCV) search is not ported in this first version; set an explicit
  span, as recommended by the multiHiCcompare vignette for large data.
* `fastlo` is per-pixel; it processes one chromosome at a time and stores a
  sparse CSR of additive deltas.  `A` is quantile-binned (`loess_bins`) before
  the LOESS fit and interpolated back, which keeps it linear in the number of
  pixels.
* Additive deltas are in `log2(IF + 1)` space and applied as
  `expm1(log1p(raw) + delta)`.  Original zero pixels stay zero.
* Trans interactions have no genomic distance.  They are normalized as one
  pooled block: a constant log-ratio for `cyclic_loess`, one pooled distance
  pool for `fastlo`, and one library factor for `hic_scale`.
* `universe="max"` approximates R's full join using the per-distance maximum
  pixel count across samples; `"reference"` uses the first dataset's pixel set.
  For replicates produced by the same pipeline these are nearly identical.
