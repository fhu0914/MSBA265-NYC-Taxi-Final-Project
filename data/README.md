# Data: access and schema

## Access

Official dataset: https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data

Accept the Kaggle competition rules, download `train.zip`, and save it as
`data/train.zip` **without unzipping**. The scripts read the zip directly.

The raw data is not redistributed in this repository, in line with the
competition rules. `data/` is gitignored apart from this file.

## Provenance

Kaggle's New York City Taxi Trip Duration competition, derived from 2016 NYC
yellow-taxi trip records published by the NYC Taxi and Limousine Commission.
One row is one completed trip. The source file has 1,458,644 rows.

## Source fields used by the analysis

The source file contains more columns than this; only the fields below are read.

| Field | Type | Unit / range | Meaning |
|---|---|---|---|
| `pickup_datetime` | timestamp | local NYC time | When the meter started. Used only to derive `pickup_hour`. |
| `pickup_latitude` | float | degrees, WGS84 | Pickup latitude. |
| `pickup_longitude` | float | degrees, WGS84 | Pickup longitude. |
| `dropoff_latitude` | float | degrees, WGS84 | Dropoff latitude. |
| `dropoff_longitude` | float | degrees, WGS84 | Dropoff longitude. |
| `trip_duration` | integer | seconds | **Target variable.** Elapsed trip time. |

`dropoff_datetime` exists in the source file and is **deliberately excluded**,
because it encodes the target and would leak the answer into the model.

## Derived features

| Feature | Type | Unit | How it is computed |
|---|---|---|---|
| `distance_km` | float | kilometres | Great-circle (haversine) distance between the pickup and dropoff coordinates. Straight-line, not road distance. |
| `pickup_hour` | integer | 0-23 | Local hour extracted from `pickup_datetime`. |

## Target and model output

| Name | Unit | Note |
|---|---|---|
| `trip_duration` (source) | seconds | Model is fitted on `log1p(trip_duration)`. |
| `predicted_minutes` (API) | minutes | Converted back from the log scale, floored at 0 and capped at 360. |

## Scope applied before modelling

Rows are kept only where trip duration is at most 6 hours and great-circle
distance is at most 200 km. This removes 2,072 rows (0.142%), leaving
1,456,572. The rule uses the outcome variable, which is a stated limitation of
the prototype rather than a production-ready filter.
