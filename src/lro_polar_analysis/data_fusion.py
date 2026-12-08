import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from pyproj import CRS, Transformer
from scipy.spatial import KDTree


LAYER_NAMES = [
    "brightness",
    "elevation",
    "slope",
    "temp_avg",
    "temp_max"
]


def inspect_array(name, array):

    valid = np.isfinite(array)

    print("\n" + "=" * 55)
    print(f"{name.upper()} INSPECTION")
    print("=" * 55)

    print(f"Dimensions: {array.shape}")
    print(f"Valid pixels: {np.count_nonzero(valid)}")
    print(f"Missing pixels: {np.count_nonzero(~valid)}")
    print(f"Coverage: {np.mean(valid) * 100:.2f}%")

    if np.any(valid):
        values = array[valid]

        print(f"Minimum: {np.min(values):.4f}")
        print(f"Maximum: {np.max(values):.4f}")
        print(f"Mean: {np.mean(values):.4f}")
        print(f"Standard deviation: {np.std(values):.4f}")


def read_master_raster(path):
    with rasterio.open(path) as src:
        data = src.read(1, masked=True, out_dtype="float32")
        data = data.filled(np.nan)

        # scale and offset data
        scale = src.scales[0] if src.scales else 1.0
        offset = src.offsets[0] if src.offsets else 0.0
        data = data * scale + offset

        metadata = {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "bounds": src.bounds,
            "resolution": src.res,
        }

    return data, metadata


def read_and_project_to_master(path, master_metadata, resample=Resampling.average):
    """Read and project to master CRS.

    Used for Elevation and Slope datasets.
    """
    src, src_metadata = read_master_raster(path)

    destination = np.full(
        (master_metadata["height"], master_metadata["width"]), np.nan, dtype=np.float32
    )

    reproject(
        source=src,
        destination=destination,

        src_transform=src_metadata["transform"],
        src_crs=src_metadata["crs"],

        dst_transform=master_metadata["transform"],
        dst_crs=master_metadata["crs"],

        src_nodata=np.nan,
        dst_nodata=np.nan,

        resampling=resample,
    )

    return destination


def load_thermal(path, metadata, method = "nn", threshold = 250):
    data = np.load(path)

    x = data["X"]
    y = data["Y"]
    temp_avg = data["temp_avg"]
    temp_max = data["temp_max"]

    # read in each CRS
    thermal_crs = CRS.from_wkt(str(data["crs_wkt"].item()))
    master_crs = CRS.from_wkt(metadata["crs"].to_wkt())

    # Transform coordinates
    transformer = Transformer.from_crs(thermal_crs, master_crs, always_xy=True)
    x, y = transformer.transform(x, y)
    points = np.column_stack([
        x.ravel(),
        y.ravel(),
    ])

    # Calculate master grid central points
    height = metadata["height"]
    width = metadata["width"]
    transform = metadata["transform"]

    columns = np.arange(width)
    rows = np.arange(height)

    x_center = transform.c + (columns + 0.5) * transform.a
    y_center = transform.f + (rows + 0.5) * transform.e

    # Project to grid
    grid_x, grid_y = np.meshgrid(x_center, y_center)
    grid_points = np.column_stack([
        grid_x.ravel(),
        grid_y.ravel(),
    ])

    # Assign points based on nearest neighbor
    if method == "nn":
        # build kd tree
        tree = KDTree(points)

        # Query tree
        distances, indices = tree.query(grid_points, k=1)

        # Assign nearest temperatures to the grid if within threshold
        temp_avg_grid = np.full(len(grid_points), np.nan, dtype=np.float32)
        temp_max_grid = np.full(len(grid_points), np.nan, dtype=np.float32)

        valid_distance = distances <= threshold

        temp_avg_grid[valid_distance] = temp_avg[indices[valid_distance]]
        temp_max_grid[valid_distance] = temp_max[indices[valid_distance]]

        temp_avg_grid = temp_avg_grid.reshape(height, width)
        temp_max_grid = temp_max_grid.reshape(height, width)

    # Diagnostics
    print("\nDIVINER nearest-neighbor assignment")
    print(f"Maximum accepted distance: {threshold} m")
    print(f"Grid cells: {len(grid_points)}")
    print(f"Accepted cells: {np.count_nonzero(valid_distance)}")
    print(f"Rejected cells: {np.count_nonzero(~valid_distance)}")
    print(f"Coverage: {np.mean(valid_distance) * 100:.2f}%")

    print(f"Median nearest distance: {np.median(distances):.2f} m")
    print(f"Mean nearest distance: {np.mean(distances):.2f} m")
    print(f"95th percentile distance: {np.percentile(distances, 95):.2f} m")

    return temp_avg_grid, temp_max_grid


def save_fused_dataset(layers, metadata):
    """Save fused dataset to be used for Clustering."""
    hypercube = np.stack(
        [layers[name] for name in LAYER_NAMES],
        axis=-1
    ).astype(np.float32)

    # Create valid mask where all features have values
    valid_mask = np.all(np.isfinite(hypercube), axis=-1)

    # Save data
    np.savez_compressed(
        "../../results/lro_hypercube.npz",
        hypercube=hypercube,
        valid_mask=valid_mask,
        layer_names = np.array(LAYER_NAMES),
        crs_wkt = np.array(metadata["crs"].to_wkt()),
        transform = np.array(tuple(metadata["transform"])),
        resolution = np.array(metadata["resolution"])
    )


def main():
    """Script to fuse the 4 different data sources to 1 grid.

    Steps:
    1. Load in brightness data
    2. Build master CRS from brightness data
    3. Read in elevation and slope data
    4. Project elevation and slope data to master CRS
    5. Read in thermal data
    6. Project thermal data to master CRS
    7. Combine into hypercube
    8. Save results
    """
    brightness_data = "../../results/surface_brightness.tif"
    thermal_data = "../../results/max_temperature.npz"
    elevation_data = "../../results/surface_elevation.tif"
    slope_data = "../../results/surface_slope.tif"

    # Read in brightness data and build metadata
    print("Loading brightness data")
    brightness, metadata = read_master_raster(brightness_data)

    # Read and project elevation and slope data
    print("Loading elevation data")
    elevation = read_and_project_to_master(elevation_data, metadata)
    print("Loading slope data")
    slope = read_and_project_to_master(slope_data, metadata)

    # Read and project thermal data
    print("Loading thermal data")
    temp_avg, temp_max = load_thermal(thermal_data, metadata)

    layers = {
        "brightness": brightness,
        "elevation": elevation,
        "slope": slope,
        "temp_avg": temp_avg,
        "temp_max": temp_max,
    }

    for name, array in layers.items():
        inspect_array(name, array)

    inspect_array(
        "DIVINER nearest-neighbor distance",
        temp_avg
    )

    save_fused_dataset(layers, metadata)

    print("Data Fusion complete")


if __name__ == "__main__":
    main()