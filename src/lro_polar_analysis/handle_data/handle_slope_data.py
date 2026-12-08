import numpy as np
import rasterio
from rasterio.windows import from_bounds
import plotly.express as px

from src.lro_polar_analysis.roi import roi
from handle_elevation_data import read_averaged


def plot_slope(data, extent, title, output_path):
    x0, x1, y0, y1 = extent
    h, w = data.shape
    pix = (x1 - x0) / w  # Meters per pixel

    # Convert pixel center from m to km
    x = (np.linspace(x0, x1, w, endpoint=False) + pix / 2) / 1000
    y = (np.linspace(y1, y0, h, endpoint=False) - pix / 2) / 1000

    z_min, z_max = np.nanpercentile(data, [1, 99])

    # Plot
    fig = px.imshow(
        data,
        x=x,
        y=y,
        zmin=z_min,
        zmax=z_max,
        aspect="equal",
        labels=dict(x="X [km]", y="Y [km]", color="Slope"),
        title=title
    )
    fig.update_layout(width=900, height=900)
    fig.update_yaxes(autorange=True)
    fig.show()
    fig.write_html(output_path)


def main():
    """Handle the DSM data from LOLA."""
    dsm_path = "../../../data/ldsm_85s_40m.lbl.txt"
    output_path = "../../../results/surface_slope.TIF"
    output_plot_path = "../../../results/surface_slope.html"

    # Open DSM file
    with rasterio.open(dsm_path) as src:
        scale = src.scales[0]
        offset = src.offsets[0]

        # Define ROI window
        window = from_bounds(
            roi["xmin"],
            roi["ymin"],
            roi["xmax"],
            roi["ymax"],
            transform=src.transform
        ).round_offsets().round_lengths()

        # Open raw DSM from window and filter noise
        raw_dsm = src.read(1, window=window)
        valid = (raw_dsm != 0) & (raw_dsm != -32768)
        dsm = np.where(valid, raw_dsm.astype(np.float32) * scale + offset, np.nan)
        transform = src.window_transform(window)
        # Save dataset
        with rasterio.open(
            output_path, "w", driver="GTiff",
            height=dsm.shape[0], width=dsm.shape[1], count=1, dtype="float32",
            crs=src.crs, transform=transform, nodata=np.nan, compress="deflate",
        ) as dst:
            dst.write(dsm, 1)

    # Visualize windowed region
    with rasterio.open(output_path) as src:
        roi_view, roi_ext = read_averaged(src, max_px=1500)
        plot_slope(
            roi_view, roi_ext, "Surface Slope [deg]", output_plot_path
        )


if __name__ == "__main__":
    main()