# Results

> **Status, 11 December 2026.** Haninge only. Sundbyberg has not been measured yet: no model has been run there and
> no reference has been built for it. Every number below comes from saved model outputs and is reproduced by
> [`tools/building_accuracy.py`](../tools/building_accuracy.py) (see [Reproducing](#reproducing)).

The project's aim is to find **new** construction so that a person checks as few places as possible, and most of
them turn out to be real. So the project's own measure is per run of the whole pipeline: how many places a person
must check, the share of those that are real new buildings (yield), and the share of all new buildings found
(coverage). Section 1 gives that headline. Section 2 measures one step inside the pipeline, recognising buildings
that stand in an image, with the precision, recall, F1 and IoU figures usually asked for. Section 2 is a
diagnostic of that step, not a measure of the alarm.

## 1. Headline: finding new buildings, 2018 to 2024

The best change model so far (project log entry #67) is gradient-boosted trees (XGBoost) on satellite data
only: Sentinel-1 radar and Sentinel-2 optical images (Copernicus) and NISAR radar including its interferometric
coherence, on a 10 m grid, for the change from 2018 to 2024 across the whole municipality. Its scores are
out-of-fold: five-fold spatial cross-validation by block, so no place is scored by a model that trained on it. A new
building is a base-map building the LiDAR dates to 2018–2024 (after the project owner's checks); the headline
counts 1,394 of them. For its alarm list at a nominal inspection budget of 500, counted as the places a person
looks at:

| Places to check | On a new building | On a building standing in 2018 | On a building of unsettled age | On nothing | Yield | Checks per real new building | Coverage of the 1,394 new buildings |
|---|---|---|---|---|---|---|---|
| 323 | 142 | 96 | 44 | 41 | 0.44 | 2.3 | 26.0 % |

Coverage by building size: 15–25 m² 9.2 %, 25–50 m² 12.1 %, 50–100 m² 26.8 %, 100–200 m² 42.2 %, 200–400 m²
49.6 %, 400 m² and more 44.4 %.

This is one model trained once; no confidence interval was computed for this table (the project's five-seed study
gives the spread at other list lengths). It is cross-validation in space on one pair of years, not yet a test on
later years. The checks on buildings that stood in 2018 are what an automatic verification step would remove; that
step is not built yet.

## 2. Building recognition on held-out tiles (diagnostic)

How well do the models outline the buildings that stand in one image? Measured on map tiles the models never saw
in training.

### 2.1 Method

**Area and split.** Haninge municipality, on its 1 km × 1 km orthophoto map tiles (coordinate system SWEREF 99
18 00, EPSG:3011). Tiles were eligible when they had both the colour and the near-infrared photo and at least 15
base-map buildings of 15 m² or more: 344 tiles. 340 of them were taken at an even stride through the list sorted by
building count, so that rural and dense tiles are both represented. These were split at random by whole tile, with a
fixed seed: 204 for training, 68 for validation (watched during training; the weights kept are the last epoch's,
not chosen on validation) and **68 held out for testing**. The split is stored in each model file and stamped on
each output raster; only the held-out tiles are scored here.

**Models and images.**

| Run | Model | Image | Pixel | Scored on |
|---|---|---|---|---|
| U-Net, aerial photo 0.5 m | U-Net, ResNet-34 encoder, trained from scratch | Aerial orthophoto 2024, RGB + near-infrared, 0.08 m averaged to 0.5 m | 0.5 m | 68 held-out tiles, 68.0 km² |
| U-Net, aerial photo 3.5 m | U-Net, ResNet-34 encoder, trained from scratch | Aerial orthophoto 2024, RGB + near-infrared, averaged to 3.5 m (a stand-in for PlanetScope) | 3.5 m | 68 held-out tiles, 67.7 km² |
| U-Net 3.5 m, PlanetScope | The 3.5 m U-Net above, unchanged; image radiometry matched to its input on training tiles | PlanetScope satellite image 2026-07-17, 4 bands, on the 3.5 m grid | 3.5 m | 29 held-out tiles, 23.6 km² |
| SAM 3 | SAM 3 (facebook/sam3), text prompt 'building', no training | Aerial orthophoto 2024, RGB, 0.08 m | 0.08 m | one held-out tile, section 2.4 |

All three U-Net runs are the same architecture (U-Net with a ResNet-34 encoder, from the
`segmentation_models_pytorch` library), trained from scratch (no pre-trained weights) on the training tiles only.
The 0.5 m model was trained for 40 epochs and the 3.5 m model for 80. Their training labels were the municipal
base map's building polygons of 15 m² and more (extract of 19 January 2026), painted onto the image; smaller
buildings were background in training. The PlanetScope run applies the 3.5 m model, unchanged, to a real
PlanetScope image whose brightness was matched to the model's training input on training tiles only. SAM 3 is a
general-purpose segmentation model used as it comes, with the text prompt "building", and was run only on one
small area (Hermanstorp), of which one held-out tile is scored (section 2.4).

**Reference.** The buildings standing in 2024, as the project counts them for a standing-building model:

- **54,413 base-map polygons of 15 m² and more, checked against airborne LiDAR of 2018 and 2024.** The
  LiDAR dates each polygon from whether a roof-like surface stood there in each year; the project owner checked
  doubtful polygons by hand (713 relabelled, 43 removed as not buildings, 18 missing buildings drawn). Polygons the
  LiDAR calls demolished by 2024 are left out (290). Polygons the LiDAR could not settle (heights in a grey zone, or
  outside the 2018 LiDAR) count as standing.
- **12,519 base-map polygons under 15 m²**, taken as they are: they are not checked against the LiDAR. The 7
  marked as deregistered are left out.

**Matching rule.** A predicted building is a group of pixels with probability above 0.5 that share an edge
(4-connectivity), whatever its size. It **matches** a reference polygon when their **IoU ≥ 0.5** (area of
intersection divided by area of union, computed on the polygons: prediction pixels as squares, the reference as
surveyed), one-to-one, highest IoU first. This is the threshold used by SpaceNet (Van Etten, Lindenbaum & Bacastow
2018, [arXiv:1807.01232](https://arxiv.org/abs/1807.01232)).

- **Precision** = matched predictions / all predictions (those ignored at tile edges, below, left out).
  **Recall** = matched reference buildings / all reference buildings. **F1** = 2 × precision × recall / (precision + recall).
- **Size class**: a match and a missed building by the reference polygon's area; a false prediction by its own area.
  Classes: under 15 m², 15–50 m² (small houses and sheds, *attefallshus* up to 30 m² and *friggebod* up to 15 m²,
  fall here or below), 50 m² and more.
- **Tile edges**: a reference building belongs to the tile that holds its representative point and is scored on its
  part inside that tile. A prediction that overlaps only buildings belonging to a neighbouring tile is ignored.
- **Pixel-level IoU**: the area of predicted building pixels that lies on reference footprints, divided by the area
  covered by either, summed over the held-out tiles.
- **95 % confidence intervals**: percentile bootstrap, 2,000 draws, resampling whole tiles with replacement
  (buildings on one tile are not independent). For the one-tile comparison in section 2.4, 250 m blocks are
  resampled instead.
- **Chance baseline**: each tile's predictions moved onto another held-out tile (no tile onto itself) and scored the
  same way, 20 times (section 2.4: shifted 100–400 m in a random direction). It shows what the rule gives a model
  that knows nothing about where buildings are.

### 2.2 Results, all sizes

| Run | Tiles | km² | Reference buildings | Predicted | Precision % [95 % CI] | Recall % [95 % CI] | F1 % [95 % CI] | Pixel IoU % [95 % CI] | Chance F1 % | Chance pixel IoU % |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net, aerial photo 0.5 m | 68 | 68.0 | 12,728 | 8,128 | 61.4 [57.6, 64.5] | 39.2 [36.1, 43.1] | 47.9 [44.7, 51.2] | 69.2 [62.3, 75.7] | 0.04 | 0.94 |
| U-Net, aerial photo 3.5 m | 68 | 67.7 | 12,668 | 9,829 | 15.8 [13.1, 18.5] | 12.3 [11.0, 13.8] | 13.8 [12.3, 15.4] | 38.1 [32.4, 42.4] | 0.04 | 1.23 |
| U-Net 3.5 m, PlanetScope | 29 | 23.6 | 8,303 | 1,414 | 11.2 [9.1, 13.6] | 1.9 [1.5, 2.6] | 3.3 [2.6, 4.4] | 15.5 [12.9, 18.9] | 0.03 | 1.43 |

Chance F1 and chance pixel IoU: the mean of 20 draws of the chance baseline.

### 2.3 Results by building size

| Run | Size | Reference buildings | Matched | Missed | False | Precision % [95 % CI] | Recall % [95 % CI] | F1 % [95 % CI] | Chance F1 % |
|---|---|---|---|---|---|---|---|---|---|
| U-Net, aerial photo 0.5 m | under 15 m² | 2,386 | 85 | 2,301 | 1,766 | 4.6 [3.1, 6.2] | 3.6 [2.4, 5.2] | 4.0 [2.8, 5.5] | 0.01 |
| U-Net, aerial photo 0.5 m | 15–50 m² | 4,483 | 1,249 | 3,234 | 610 | 67.2 [62.2, 71.4] | 27.9 [23.4, 32.8] | 39.4 [34.5, 44.5] | 0.03 |
| U-Net, aerial photo 0.5 m | 50 m² and more | 5,859 | 3,657 | 2,202 | 761 | 82.8 [78.9, 86.5] | 62.4 [55.1, 71.4] | 71.2 [64.9, 78.1] | 0.06 |
| U-Net, aerial photo 3.5 m | under 15 m² | 2,374 | 2 | 2,372 | 1,511 | 0.1 [0.0, 0.4] | 0.1 [0.0, 0.3] | 0.1 [0.0, 0.3] | 0.00 |
| U-Net, aerial photo 3.5 m | 15–50 m² | 4,462 | 63 | 4,399 | 2,424 | 2.5 [1.4, 3.9] | 1.4 [0.8, 2.2] | 1.8 [1.0, 2.8] | 0.02 |
| U-Net, aerial photo 3.5 m | 50 m² and more | 5,832 | 1,491 | 4,341 | 4,338 | 25.6 [21.8, 29.0] | 25.6 [21.9, 30.3] | 25.6 [22.4, 28.8] | 0.07 |
| U-Net 3.5 m, PlanetScope | under 15 m² | 1,718 | 0 | 1,718 | 164 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.00 |
| U-Net 3.5 m, PlanetScope | 15–50 m² | 2,441 | 3 | 2,438 | 298 | 1.0 [0.0, 2.3] | 0.1 [0.0, 0.3] | 0.2 [0.0, 0.5] | 0.01 |
| U-Net 3.5 m, PlanetScope | 50 m² and more | 4,144 | 155 | 3,989 | 794 | 16.3 [13.6, 19.4] | 3.7 [2.8, 5.3] | 6.1 [4.7, 8.4] | 0.05 |

Matched, missed: reference buildings of that size; false: predicted objects of that size that match nothing.

### 2.4 SAM 3 and the 0.5 m U-Net on the same ground

Hermanstorp (1.6 km² of the municipality) is the only area SAM 3 was run on. One held-out tile lies inside it,
6563_156, of which 0.477 km² is within the area, holding 320 reference buildings. SAM 3 gives outlines on overlapping
image chips of about 80 m, so one building can be outlined several times: outlines overlapping by at least half of
the smaller one were merged into one object (692 outlines became 316). The 0.5 m U-Net is scored on exactly the same
ground. The intervals resample the 11 blocks of 250 m that make up the area.

| Run | Size | Reference buildings | Matched | Missed | False | Precision % [95 % CI] | Recall % [95 % CI] | F1 % [95 % CI] | Pixel IoU % [95 % CI] | Chance F1 % |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3, aerial photo 0.08 m | under 15 m² | 92 | 34 | 58 | 36 | 48.6 [32.3, 66.2] | 37.0 [29.7, 43.6] | 42.0 [31.3, 51.5] |  | 0.07 |
| SAM 3, aerial photo 0.08 m | 15–50 m² | 121 | 69 | 52 | 60 | 53.5 [48.6, 60.5] | 57.0 [52.1, 61.0] | 55.2 [50.6, 60.2] |  | 0.00 |
| SAM 3, aerial photo 0.08 m | 50 m² and more | 107 | 80 | 27 | 29 | 73.4 [66.1, 79.7] | 74.8 [62.2, 87.3] | 74.1 [64.9, 82.3] |  | 0.26 |
| SAM 3, aerial photo 0.08 m | all | 320 | 183 | 137 | 125 | 59.4 [52.0, 66.0] | 57.2 [50.6, 63.0] | 58.3 [52.1, 63.4] | 50.3 [45.2, 55.2] | 0.11 |
| U-Net, aerial photo 0.5 m | under 15 m² | 92 | 3 | 89 | 36 | 7.7 [0.0, 21.1] | 3.3 [0.0, 6.8] | 4.6 [0.0, 10.1] |  | 0.00 |
| U-Net, aerial photo 0.5 m | 15–50 m² | 121 | 35 | 86 | 13 | 72.9 [62.2, 82.1] | 28.9 [21.6, 34.5] | 41.4 [32.7, 47.5] |  | 0.00 |
| U-Net, aerial photo 0.5 m | 50 m² and more | 107 | 77 | 30 | 5 | 93.9 [86.1, 100.0] | 72.0 [65.7, 80.0] | 81.5 [77.7, 86.7] |  | 0.12 |
| U-Net, aerial photo 0.5 m | all | 320 | 115 | 205 | 54 | 68.0 [62.7, 74.3] | 35.9 [30.7, 39.3] | 47.0 [42.2, 49.9] | 48.9 [44.7, 54.0] | 0.04 |

### 2.5 What the numbers say

- **On aerial photographs at 0.5 m**, the U-Net outlines 62 % of the buildings of 50 m² and more and 28 % of
  those of 15–50 m², and 83 % and 67 % of its outlines in those classes are right. Under 15 m² it finds almost
  nothing (recall 3.6 %): such buildings were background in its training.
- **Pixel IoU (69 %) is well above object F1 (48 %)**: most building area is found, but many outlines miss the
  IoU ≥ 0.5 bar, small buildings above all, or join neighbours into one object.
- **The best recognition figures come from aerial photographs, not satellite images.** The same photo averaged to
  3.5 m gives F1 14 %, and the 3.5 m model on a real PlanetScope image gives F1 3 % (recall 1.9 %). At 3.5 m a
  building of 15–50 m² covers about 1 to 4 pixels, and the model, trained on the averaged photo, does not carry
  over to the satellite image.
- **SAM 3 as it comes finds more buildings than the trained 0.5 m U-Net on the one comparable tile** (recall 57 %
  against 36 %; precision 59 % against 68 %; F1 58 % [52, 63] against 47 % [42, 50]), on 320 buildings in 0.48 km².
- **None of these is the project's target measure.** The target (README: buildings of 30 m² and more, at least 80 %
  accuracy, with combined radar and optical data) is for the whole method. The recognition step measured here does
  not reach 80 % F1 in any size class on the 68 held-out tiles; the closest is 71 % [65, 78] for 50 m² and more on
  aerial photographs.

## 3. Known limitations

- **Errors in the reference count against the models.**
  - The base map lacks some buildings. In one area of 1.6 km² (Hermanstorp), a first look at 310 candidates on the
    2018 and 2024 photos found 88 roofed structures that the base map lacks (not yet reviewed); a model that
    outlines such a building is counted as wrong.
  - Base-map outlines are drawn where the walls meet the ground, while an orthophoto shows the roof of a tall
    building shifted away from the camera (relief displacement). A correct roof outline then has a lower IoU.
  - Polygons under 15 m² are not checked against the LiDAR. Polygons whose 2024 state the LiDAR could not settle
    count as standing, so a building finished after the 2024 LiDAR flight but before the January 2026 base-map
    extract can be in the reference and not in the image.
  - The PlanetScope image is from July 2026, two years after the reference: buildings built since count as false.
- **Class imbalance and sampling.** The held-out tiles were drawn from tiles with at least 15 buildings, so forest,
  open water and the outer archipelago are under-represented: how many false outlines a model makes there per km²
  is not measured. On the held-out tiles there are 2,386 buildings under 15 m², 4,483 of 15–50 m² and 5,859 of
  50 m² and more (0.5 m run); buildings under 15 m² were background in training.
- **Resolution limits for small buildings.** At 3.5 m a building of 15–50 m² is about 1 to 4 pixels, so an outline
  with IoU ≥ 0.5 is close to impossible; pixel IoU is the fairer measure there. At 0.5 m a 15 m² building is 60
  pixels.
- **The matching rule is strict.** One predicted object over terraced houses, or over a house and a garage drawn as
  separate polygons, matches none of them. Predictions have no size floor: specks count as false.
- **What the intervals cover.** They cover the sampling of tiles only: not errors in the reference, not training
  randomness (each model is one training run with one seed), and not other municipalities.
- **The SAM 3 comparison is one tile** (0.477 km², 320 buildings), and SAM's outlines were merged by the rule in
  section 2.4; that merge can join a small building to a larger outline it overlaps.
- **One municipality.** Haninge only; how the models carry over to Sundbyberg's dense urban setting is not measured.

## Reproducing

The scorer and its tests are in this repository; the inputs are not, because they contain the municipality's base
map geometry and model outputs on its aerial photographs.

```
python tests/test_building_accuracy.py
python tools/building_accuracy.py --runs results/haninge/runs.json --data-root <the project's Haninge results folder> --out results/haninge/accuracy.csv
```

[`results/haninge/runs.json`](../results/haninge/runs.json) names every input; the output of the run reported here is
[`results/haninge/accuracy.csv`](../results/haninge/accuracy.csv) (one row per run and size class, with the counts,
the intervals and the chance baseline). The reference file is written by the project's working repository
(`tools/accuracy_reference.py`, its experiment log entry #106), which is not public yet. Libraries used: numpy,
scipy, shapely 2, geopandas, rasterio.

## Not measured

- **Sundbyberg**: no model output and no reference yet.
- **XGBoost and random forest**: the project's XGBoost models look for change on a 10 m grid (Sentinel-1,
  Sentinel-2, NISAR), where one pixel is 100 m²; outlining single buildings at IoU ≥ 0.5 is not what they do, and
  they are measured in section 1. No random-forest model has been trained.
