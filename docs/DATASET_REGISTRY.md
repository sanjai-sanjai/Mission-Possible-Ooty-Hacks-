# Dataset registry

Generated 2026-12-22 09:57 by `make registry-docs` from the acquisition log and the validated inventory. Raw data is stored outside the repository and is not committed.

| Source | Licence | Attribution | Redistribution | Acquisition status |
|---|---|---|---|---|
| [iNaturalist research-grade observations (Western Ghats)](https://api.inaturalist.org/v2) | per record: CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA (no-derivatives media excluded) | observers credited per record (photo/sound attribution strings kept) | per record licence | ok |
| [ESC-50 environmental sound clips](https://github.com/karoldvl/ESC-50) | CC BY-NC 3.0 (ESC-10 subset CC BY 3.0) | Piczak, K. J. ESC: Dataset for Environmental Sound Classification. ACM MM 2015 | non-commercial | ok |
| [WorldClim 2.1 bioclimatic variables and elevation](https://www.worldclim.org/data/worldclim21.html) | free for non-commercial use; cite the source | Fick, S.E. and Hijmans, R.J. (2017) Int. J. Climatology 37:4302-4315 | not redistributed; downloaded by make data-download | ok |
| [Caltech Camera Traps (subset)](https://lila.science/datasets/caltech-camera-traps) | CDLA-Permissive-1.0 | Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018 | yes (permissive) | ok |
| [iNaturalist occurrence records for species distribution models](https://api.inaturalist.org/v2) | per record CC licences | iNaturalist observers | coordinates only; not redistributed | ok |
| [GBIF backbone taxonomy matches](https://api.gbif.org/v1/species/match) | CC BY 4.0 | GBIF Secretariat | yes with attribution | ok |
| [eBird records via GBIF (independent ecological test)](https://api.gbif.org/v1/occurrence/search) | CC BY 4.0 (eBird Observation Dataset) | Cornell Lab of Ornithology via GBIF | not redistributed | ok |
| [Open-Meteo historical weather](https://open-meteo.com) | CC BY 4.0 | Open-Meteo.com | values cached locally | ok |
| [Perch 2 bioacoustic model (pretrained weights)](https://www.kaggle.com/models/google/bird-vocalization-classifier) | Apache 2.0 | Google Research | weights not committed | model weights |
| [BioCLIP 2 vision model (pretrained weights)](https://huggingface.co/imageomics/bioclip-2) | MIT | Imageomics Institute | weights not committed | model weights |
| [torchvision Faster R-CNN MobileNetV3 detector (COCO weights)](https://pytorch.org/vision/stable/models.html) | BSD-3-Clause (code); COCO-trained weights | PyTorch / torchvision | weights not committed | model weights |
| [MegaDetector V6 MDV6-apa-rtdetr-c animal detector (pretrained weights, exported to ONNX)](https://zenodo.org/records/15398270) | Apache-2.0 (PytorchWildlife model zoo; Zenodo record lists CC BY 4.0); RT-DETRv2 code Apache-2.0 | Microsoft AI for Good Lab (Pytorch-Wildlife); RT-DETRv2 by W. Lv et al. | weights not committed | model weights |

## Acquisition log

- **worldclim**: ok in 418.2 s, finished 2026-12-19T13:15:17Z. {"rasters": 19, "sha256": "00513224583665ec0f2f955a4ec252730c4deb2004cce9e793492a3f26df4dcf", "bytes": 49869449}
- **esc50**: ok in 1185.2 s, finished 2026-12-19T13:35:02Z. {"clips": 720, "classes": 34}
- **occurrences**: ok in 1983.4 s, finished 2026-12-19T14:08:06Z. {"rows": 130571, "presence": 115571, "background": 15000}
- **gbif_taxonomy**: ok in 116.4 s, finished 2026-12-19T14:10:02Z. {"names": 117, "synonyms": 6, "differing": 1}
- **gbif_ebird**: ok in 311.4 s, finished 2026-12-19T14:15:14Z. {"records": 12900, "species": 86}
- **wc_elevation**: ok in 15.7 s, finished 2026-12-19T14:21:46Z. {"sha256": "6761259f10b4d5ac421e9949d38cc80e8f586c54bba4ef30b1f257c4475774a9", "bytes": 17566799, "resolution": "2.5 arc-minutes"}
- **camera_traps**: ok in 305.2 s, finished 2026-12-19T14:26:51Z. {"images": 608, "locations": 85, "licence": "CDLA-Permissive-1.0", "citation": "Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018"}
- **inat**: ok in 2375.8 s, finished 2026-12-19T14:27:07Z. {"ok": 10338, "skipped_too_large": 0, "failed": 0, "truncated": 718}
- **weather**: ok in 154.1 s, finished 2026-12-19T14:29:26Z. {"values": 1503, "location_calls": 1503, "dates": 1812}

## Validated inventory

```json
{
 "created": "2026-12-19T15:11:29Z",
 "profile": "hackathon",
 "sources": {
  "iNaturalist": {
   "url": "https://api.inaturalist.org/v1 (API) + iNaturalist Open Data (photos)",
   "terms": "per-media Creative Commons licence; CC0, CC-BY, CC-BY-NC, CC-BY-SA, CC-BY-NC-SA kept; ND excluded",
   "redistributable": "media redistributable only under each item's own licence, with attribution",
   "records": 10213,
   "unique_observations": 10038,
   "roles": {
    "known": 7937,
    "known_xregion": 920,
    "unknown_val": 677,
    "unknown_test": 679
   },
   "species": 117,
   "species_count_min_median_max": [
    20,
    114,
    163
   ],
   "media_status": {
    "photo:ok": 8753,
    "sound:ok": 1585
   },
   "media_bytes": {
    "photo": 1137528751,
    "sound": 927148521
   },
   "corrupt_examples": [],
   "photo_licences": {
    "cc-by-nc": 7278,
    "cc0": 101,
    "cc-by": 1146,
    "cc-by-nc-sa": 114,
    "cc-by-sa": 118
   },
   "sound_licences": {
    "cc-by-nc": 1329,
    "cc-by": 199,
    "cc0": 19,
    "cc-by-nc-sa": 22,
    "cc-by-sa": 23
   },
   "bbox": {
    "lat": [
     8.0197648112,
     34.013990009
    ],
    "lon": [
     69.638543863,
     95.6078653783
    ]
   },
   "date_range": [
    "1980-01-01",
    "2026-12-19"
   ],
   "missing_fields": {
    "lat": 0,
    "observed_on": 0,
    "time_observed_at": 357,
    "positional_accuracy": 1554,
    "tz": 0,
    "photo": 1281,
    "sound": 8446
   },
   "annotation_quality": "research grade (community agreement); per-observation agreement counts kept"
  },
  "ESC-50": {
   "url": "https://github.com/karolpiczak/ESC-50",
   "licence": "CC BY-NC 3.0 (clips from freesound.org)",
   "redistributable": "non-commercial, with attribution",
   "clips": 720,
   "status": {
    "ok": 720
   },
   "problems": [],
   "classes": {
    "airplane": 25,
    "breathing": 15,
    "car_horn": 25,
    "cat": 15,
    "chainsaw": 25,
    "chirping_birds": 25,
    "clapping": 15,
    "coughing": 15,
    "cow": 15,
    "crackling_fire": 25,
    "crickets": 25,
    "crow": 25,
    "dog": 15,
    "engine": 25,
    "fireworks": 25,
    "footsteps": 15,
    "frog": 25,
    "hand_saw": 25,
    "helicopter": 25,
    "hen": 15,
    "insects": 25,
    "laughing": 15,
    "pig": 15,
    "pouring_water": 25,
    "rain": 25,
    "rooster": 15,
    "sea_waves": 25,
    "sheep": 15,
    "siren": 25,
    "sneezing": 15,
    "thunderstorm": 25,
    "train": 25,
    "water_drops": 25,
    "wind": 25
   },
   "groups": {
    "machine": 225,
    "human": 90,
    "domestic_animal": 105,
    "wildlife": 125,
    "geophony": 175
   },
   "folds": {
    "1": 144,
    "2": 144,
    "3": 144,
    "4": 144,
    "5": 144
   }
  },
  "Caltech Camera Traps (LILA BC)": {
   "url": "https://lila.science/datasets/caltech-camera-traps",
   "licence": "CDLA-Permissive-1.0",
   "citation": "Beery, Van Horn, Perona. Recognition in Terra Incognita. ECCV 2018",
   "images": 608,
   "status": {
    "ok": 608
   },
   "categories": {
    "dog": 58,
    "empty": 72,
    "rodent": 34,
    "coyote": 94,
    "bird": 169,
    "fox": 22,
    "car": 3,
    "rabbit": 52,
    "raccoon": 101,
    "skunk": 15,
    "deer": 114,
    "opossum": 29,
    "bobcat": 25,
    "mountain_lion": 15,
    "cat": 14,
    "squirrel": 14,
    "lizard": 2
   },
   "locations": 85,
   "boxes": 833,
   "region": "south-western USA (used for detector evaluation and camera-trap robustness only)"
  },
  "iNaturalist occurrences (ecology)": {
   "rows": 130571,
   "kinds": {
    "presence": 115571,
    "background": 15000
   },
   "taxa": 973,
   "region": "peninsular India box lat 8-21.5, lon 72.5-80.5",
   "note": "presence-only research-grade records plus a target-group background sample"
  },
  "GBIF eBird sample (independent ecology test)": {
   "url": "https://www.gbif.org/dataset/4fa7b334-ce0d-4e88-aaae-2e0c138d049e",
   "records": 12900,
   "licences": {
    "http://creativecommons.org/licenses/by/4.0/legalcode": 12900
   },
   "species": 86
  },
  "GBIF backbone taxonomy": {
   "url": "https://api.gbif.org/v1/species/match",
   "names": 117,
   "status": {
    "SYNONYM": 6,
    "ACCEPTED": 110,
    "DOUBTFUL": 1
   },
   "match_types": {
    "EXACT": 116,
    "HIGHERRANK": 1
   }
  },
  "WorldClim 2.1": {
   "url": "https://www.worldclim.org/data/worldclim21.html",
   "rasters": [
    "wc2.1_10m_bio_1.tif",
    "wc2.1_10m_bio_10.tif",
    "wc2.1_10m_bio_11.tif",
    "wc2.1_10m_bio_12.tif",
    "wc2.1_10m_bio_13.tif",
    "wc2.1_10m_bio_14.tif",
    "wc2.1_10m_bio_15.tif",
    "wc2.1_10m_bio_16.tif",
    "wc2.1_10m_bio_17.tif",
    "wc2.1_10m_bio_18.tif",
    "wc2.1_10m_bio_19.tif",
    "wc2.1_10m_bio_2.tif",
    "wc2.1_10m_bio_3.tif",
    "wc2.1_10m_bio_4.tif",
    "wc2.1_10m_bio_5.tif",
    "wc2.1_10m_bio_6.tif",
    "wc2.1_10m_bio_7.tif",
    "wc2.1_10m_bio_8.tif",
    "wc2.1_10m_bio_9.tif",
    "wc2.1_2.5m_elev.tif"
   ],
   "licence": "free for research use, citation required (Fick & Hijmans 2017)"
  },
  "Open-Meteo historical weather": {
   "url": "https://open-meteo.com/en/docs/historical-weather-api",
   "values": 1503,
   "licence": "CC BY 4.0",
   "missing": {
    "temp": 0
   }
  }
 },
 "acquisition_log": {
  "worldclim": {
   "status": "ok",
   "result": {
    "rasters": 19,
    "sha256": "00513224583665ec0f2f955a4ec252730c4deb2004cce9e793492a3f26df4dcf",
    "bytes": 49869449
   },
   "seconds": 418.2,
   "finished_at": "2026-12-19T13:15:17Z"
  },
  "esc50": {
   "status": "ok",
   "result": {
    "clips": 720,
    "failed": [],
    "classes": 34
   },
   "seconds": 1185.2,
   "finished_at": "2026-12-19T13:35:02Z"
  },
  "occurrences": {
   "status": "ok",
   "result": {
    "rows": 130571,
    "presence": 115571,
    "background": 15000
   },
   "seconds": 1983.4,
   "finished_at": "2026-12-19T14:08:06Z"
  },
  "gbif_taxonomy": {
   "status": "ok",
   "result": {
    "names": 117,
    "synonyms": 6,
    "differing": 1
   },
   "seconds": 116.4,
   "finished_at": "2026-12-19T14:10:02Z"
  },
  
```

## Splits

```json
{
 "created": "2026-12-19T17:15:51Z",
 "frozen": true,
 "method": "StratifiedGroupKFold(7) over observer+near-duplicate groups: fold0=test, fold1=val, folds2-6=train; unknown species are whole held-out species; cross-region test excludes training observers",
 "counts": {
  "train": 8094,
  "val": 1391,
  "test": 1431,
  "xregion_test": 510,
  "unknown_val": 623,
  "unknown_test": 627
 },
 "image_counts": {
  "train": 7620,
  "val": 1128,
  "test": 1261,
  "xregion_test": 510,
  "unknown_val": 445,
  "unknown_test": 449
 },
 "audio_counts": {
  "val": 307,
  "train": 666,
  "test": 188,
  "unknown_val": 205,
  "unknown_test": 207
 },
 "esc50_counts": {
  "train": 432,
  "val": 144,
  "test": 144
 },
 "known_species": 83,
 "unknown_val_species": 24,
 "unknown_test_species": 24,
 "audits": {
  "groups_in_more_than_one_split": 0,
  "near_duplicate_clusters_across_splits": 2,
  "unknown_species_also_known": [],
  "unknown_val_test_species_overlap": [],
  "known_species_without_test_examples": [],
  "xregion_removed_for_training_observers": 410
 },
 "hashes": {
  "test": "31b731657f672c2eb083f4b9f9bd8a6dc9917d5521d882ec3da88145317bb24f",
  "train": "38e6c6ce77955e64489177e11815cddebadd542150500747ff0ae8d6b247fc80",
  "unknown_test": "4e0bd93c1c4143db054a147c4d2fe6b1a906b288166a8fb6712b86139e156fb0",
  "unknown_val": "1f8dc31b4b9d607e5bbfdeb3b10cac5b0ffff3b665eea2b6c490d5dcb9ea954e",
  "val": "4dbb0e8ff6cef9d7577414d29b84df2368c38b4fb849e354ed60feb474b035a3",
  "xregion_test": "8bb6e89e728e33f83a11533c14e181b7d004cbc7f0a9e6b32c303371864aca84"
 },
 "esc50_hash": "6476ae7674cc12963bf8de4122a86abbd2539eb30c7717f5992b661c24154a47",
 "extensions": [
  {
   "id": "ext-2026-12-20",
   "created": "2026-12-20T02:35:14Z",
   "method": "rows of the added species only: observer + near-duplicate groups; a group with existing rows keeps their split; other groups StratifiedGroupKFold(7) (fold0=test, fold1=val, folds2-6=train); groups linking existing rows of different splits are left out",
   "species": [
    28868,
    30687,
    32150,
    41651,
    41963,
    41967,
    42134,
    43694,
    43697,
    47144,
    53492,
    74113,
    75053,
    96224,
    118552,
    357910
   ],
   "moved_from_unknown": {
    "unknown_val": 29,
    "unknown_test": 29
   },
   "added_rows": {
    "val": 330,
    "train": 2243,
    "test": 602
   },
   "added_per_species": {
    "28868": {
     "test": 45,
     "train": 134,
     "val": 14
    },
    "30687": {
     "test": 38,
     "train": 133,
     "val": 29
    },
    "32150": {
     "test": 45,
     "train": 122,
     "val": 31
    },
    "41651": {
     "test": 34,
     "train": 146,
     "val": 16
    },
    "41963": {
     "test": 45,
     "train": 142,
     "val": 5
    },
    "41967": {
     "test": 43,
     "train": 139,
     "val": 16
    },
    "42134": {
     "test": 41,
     "train": 135,
     "val": 16
    },
    "43694": {
     "test": 17,
     "train": 162,
     "val": 21
    },
    "43697": {
     "test": 35,
     "train": 134,
     "val": 28
    },
    "47144": {
     "test": 49,
     "train": 124,
     "val": 26
    },
    "53492": {
     "test": 38,
     "train": 128,
     "val": 32
    },
    "74113": {
     "test": 43,
     "train": 128,
     "val": 28
    },
    "75053": {
     "test": 30,
     "train": 168,
     "val": 19
    },
    "96224": {
     "test": 26,
     "train": 147,
     "val": 24
    },
    "118552": {
     "test": 56,
     "train": 133,
     "val": 11
    },
    "357910": {
     "test": 17,
     "train": 168,
     "val": 14
    }
   },
   "placed_by_existing_group": 1337,
   "left_out_conflicting_groups": 36,
   "audits": {
    "groups_in_more_than_one_split": 0,
    "near_duplicate_clusters_across_splits": 0,
    "added_species_without_test_examples": []
   },
   "csv_sha256_before": "d2442bfb0a111779d2b739cbe75f3ca3478dae30518c9bb3152505d2549ddb7e",
   "csv_sha256_after": "19676514afc6997a8bff626edb814f906ff5b9320874ad4420771d4a465b3d8e",
   "previous": {
    "counts": {
     "train": 5851,
     "val": 1061,
     "test": 829,
     "xregion_test": 510,
     "unknown_val": 652,
     "unknown_test": 656
    },
    "image_counts": {
     "train": 5377,
     "val": 798,
     "test": 659,
     "xregion_test": 510,
     "unknown_val": 474,
     "unknown_test": 478
    },
    "audio_counts": {
     "val": 307,
     "train": 666,
     "test": 188,
     "unknown_val": 205,
     "unknown_test": 207
    },
    "hashes": {
     "test": "0b8e888d3b4dd14380bb78310209990e7b4ce0c6707ec92598204f59f056f762",
     "train": "e7024e8767b74ddd9cbdfcbe00adc1f2cdaca5dfc44e6b2855a69c5cb1f802b1",
     "unknown_test": "b2efbea4c0ec007c5a282419abf839cfe1bc87887c40f24ae74966bfe43bf403",
     "unknown_val": "8a0e0a10949d73d7bc539038dc73d96f7a40e0f5c4eb98ec8cbcf308d44e4017",
     "val": "27ad56068d65feaef1e6e6aafe5490bc81f258d8592b58454816701870728f3b",
     "xregion_test": "8bb6e89e728e33f83a11533c14e181b7d004cbc7f0a9e6b32c303371864aca84"
    },
    "known_species": 67,
    "unkn
```
