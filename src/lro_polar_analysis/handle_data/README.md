## Brightness Data
This script aggregates multiple .IMG files and produces a single TIF. Due to the large file size, the data is down selected from 10 m resolution to 100 m resolution. This resolution is used to build the spatial grid for the hypercube of data.

## Elevation Data
This script reads in the DEM and down selects it to the ROI.

## Slope Data
This script reads in the DSM and down selects it to the ROI.

## Thermal Data
This script reads in the tabular data and transforms it to a unified coordinate system. The other datasets are all geotagged with GeoTIFF files, so this script projects the thermal data onto the same CRS. 