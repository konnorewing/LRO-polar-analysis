import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
import plotly.express as px
from matplotlib.colors import LightSource

from src.lro_polar_analysis.roi import roi


DEM_PATH = "../../../data/ldem_85s_10m.lbl.txt"
OUTPUT_PATH = "../../../results/surface_elevation.TIF"
OUTPUT_PLOT_PATH = "../../../results/surface_elevation.html"


def read_averaged(src, max_px=1500):
    """Down sample and transform raw """
    h, w = src.height, src.width
    transform = src.transform

    # Calculate step size
    step = max(1, int(np.ceil(max(h, w) / max_px)))

    # Define resulting shape
    out_shape = (max(1, h // step), max(1, w // step))

    # Downselect the DEM data
    arr = src.read(
        1,
        out_shape=out_shape,
        resampling=Resampling.average,
        masked=True,
        out_dtype="float32"
    )
    arr = np.ma.filled(arr, np.nan) * src.scales[0] + src.offsets[0]

    # Define bounds of results
    x0, y1 = transform * (0, 0)
    x1, y0 = transform * (w, h)

    return arr, (x0, x1, y0, y1)


def plot_hillshade(z, extent, title, output_path):
    """Create Hillshade and visualize"""
    x0, x1, y0, y1 = extent
    h, w = z.shape
    pix = (x1 - x0) / w  # Meters per pixel

    # Compute hillshade
    nodata = np.isnan(z)
    filled = np.where(nodata, np.nanmean(z), z)
    hillshade = (LightSource(azdeg=225, altdeg=0)
          .hillshade(filled, vert_exag=1.0, dx=pix, dy=pix))
    hillshade[nodata] = np.nan

    # Convert pixel center from m to km
    x = (np.linspace(x0, x1, w, endpoint=False) + pix / 2) / 1000
    y = (np.linspace(y1, y0, h, endpoint=False) - pix / 2) / 1000

    # Plot
    fig = px.imshow(
        hillshade,
        x=x,
        y=y,
        zmin=0,
        zmax=1,
        color_continuous_scale="gray",
        aspect="equal",
        labels=dict(x="X [km]", y="Y [km]", color="Shade"),
        title=f"{title} ({pix:.0f} m/px shown)"
    )
    fig.update_layout(width=900, height=900)
    fig.update_yaxes(autorange=True)
    fig.show()
    fig.write_html(output_path)


def main():
    """Handle the DEM data from LOLA.

    Steps:
    1. Define ROI window
    2. Open the DEM ROI
    3. Save ROI dataset
    5. Visualize ROI subset
    """
    # Open DEM file
    with rasterio.open(DEM_PATH) as src:
        scale = src.scales[0]

        # Define ROI window
        window = from_bounds(
            roi["xmin"],
            roi["ymin"],
            roi["xmax"],
            roi["ymax"],
            transform=src.transform
        )
        window = window.round_offsets().round_lengths()

        # Open DEM from window
        dem = src.read(1, window=window, masked=True, out_dtype="float32")
        dem = np.ma.filled(dem, np.nan) * scale
        transform = src.window_transform(window)

        # Save dataset
        with rasterio.open(
            OUTPUT_PATH, "w", driver="GTiff",
            height=dem.shape[0], width=dem.shape[1], count=1, dtype="float32",
            crs=src.crs, transform=transform, nodata=np.nan, compress="deflate",
        ) as dst:
            dst.write(dem, 1)

    # Visualize windowed region
    with rasterio.open(OUTPUT_PATH) as src:
        roi_view, roi_ext = read_averaged(src, max_px=1500)
        plot_hillshade(roi_view, roi_ext, "Surface Elevation", OUTPUT_PLOT_PATH)


if __name__ == "__main__":
    main()