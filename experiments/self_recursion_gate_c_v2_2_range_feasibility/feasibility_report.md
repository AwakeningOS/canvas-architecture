# Gate C v2.2 Range Feasibility

Static enumeration only; no model was loaded and no dataset was selected.

| N values | Allowed range | Train classes 0..6 | Validation classes 0..6 | Test classes 0..6 | All pass |
|---:|---:|---|---|---|---|
| 7 | 0..6 | [21, 26, 29, 30, 29, 26, 21] | [15, 10, 7, 6, 7, 10, 15] | [126, 156, 174, 180, 174, 156, 126] | False |
| 10 | 0..9 | [45, 53, 59, 63, 65, 65, 63] | [36, 28, 22, 18, 16, 16, 18] | [405, 477, 531, 567, 585, 585, 567] | False |
| 14 | 0..13 | [55, 74, 92, 109, 115, 119, 121] | [72, 64, 56, 48, 42, 38, 36] | [659, 903, 1138, 1359, 1437, 1489, 1515] | False |
| 20 | 0..19 | [55, 74, 92, 109, 125, 140, 154] | [99, 97, 95, 93, 91, 89, 87] | [715, 1013, 1314, 1613, 1905, 2185, 2448] | False |

## Result

An exhaustive sweep of N=7..60 found no passing range. Counts plateau from N=27.

Plateau Train counts: `[55, 74, 92, 109, 125, 140, 154]` (requires at least 100 in every class).
Plateau Validation counts: `[100, 100, 101, 103, 106, 110, 115]`.
Plateau Test counts: `[715, 1015, 1322, 1633, 1945, 2255, 2560]`.

With final answers fixed to 0..6 and operation magnitudes capped at 10, widening only the allowed start/intermediate range cannot create additional Train paths for low final classes after saturation.

Decision: **STOP_RANGE_WIDENING_INSUFFICIENT**

No balanced dataset was generated; clean preflight remains prohibited.
