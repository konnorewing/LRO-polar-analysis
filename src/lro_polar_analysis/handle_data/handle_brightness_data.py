import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling
import numpy as np
import plotly.graph_objs as go

from src.lro_polar_analysis.roi import roi


def open_files(img_paths):
    # Open images
    sources = []
    for img_path in img_paths:
        dataset = rasterio.open(img_path)
        sources.append(dataset)
    return sources


def create_img_mosaic(sources, target_res=100.0):
    """Create image mosaic."""
    mosaic, transform = merge(
        sources,
        bounds=(
            roi["xmin"],
            roi["ymin"],
            roi["xmax"],
            roi["ymax"]
        ),
        res=target_res,
        resampling=Resampling.average,
        nodata=np.nan
    )

    metadata = sources[0].meta.copy()
    metadata.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": transform,
        "nodata": np.nan
    })

    return mosaic, metadata


def save_lroc(mosaic, metadata):
    """Save downselected LROC mosaic raster."""

    with rasterio.open(
            "../../../results/surface_brightness.TIF",
        "w",
        **metadata
    ) as dst:
        dst.write(mosaic)


def plot_lroc(mosaic, metadata):
    """Plot downselected LROC mosaic raster."""
    # Extract single band as data only has one
    image = mosaic[0]

    # Calculate per pixel center coordinates
    transform = metadata['transform']

    height, width = image.shape

    x = (
        transform.c + (np.arange(width) + 0.5) * transform.a
    ) / 1000    # resulting in km

    y = (
        transform.f + (np.arange(height) + 0.5) * transform.e
    ) / 1000

    vmin, max = np.nanpercentile(image, (2, 98))

    fig = go.Figure(
        data=go.Heatmap(
            x=x,
            y=y,
            z=image,
            colorscale="Gray",
            zmin=vmin,
            zmax=max,
            colorbar=dict(title="Surface Brightness"),
        )
    )

    fig.update_layout(
        title="LROC ROI Surface Brightness",
        xaxis_title="X [km]",
        yaxis_title="Y [km]",
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1,
        ),
        width=900,
        height=900,
    )

    fig.show()
    fig.write_html("../../../results/surface_brightness.html")


def main():
    """Handle Brightness data.

    Steps:
    1. Open the 4 LROC files
    2. Create mosaic of data from ROI
    3. Save resulting mosaic as GeoTIFF
    4. Visualize mosaic
    """
    # specify file path
    img_path_1 = "../../../data/NAC_POLE_SOUTH_CM_MAX_P892S0450.IMG"
    img_path_2 = "../../../data/NAC_POLE_SOUTH_CM_MAX_P892S1350.IMG"
    img_path_3 = "../../../data/NAC_POLE_SOUTH_CM_MAX_P892S2250.IMG"
    img_path_4 = "../../../data/NAC_POLE_SOUTH_CM_MAX_P892S3150.IMG"

    img_paths = [img_path_1, img_path_2, img_path_3, img_path_4]

    sources = open_files(img_paths)

    try:
        # Create Mosaic
        mosaic, metadata = create_img_mosaic(sources)

        # Save Mosaic
        save_lroc(mosaic, metadata)

        # Visualize Mosaic
        plot_lroc(mosaic, metadata)

    finally:
        for src in sources:
            src.close()


if __name__ == "__main__":
    main()