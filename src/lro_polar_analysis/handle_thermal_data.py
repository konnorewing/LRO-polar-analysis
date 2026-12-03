import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import plotly.express as px
from roi import roi

def load_diviner(file_path):
    """Load in diviner data."""
    # Load dataset
    diviner = pd.read_csv(
        file_path,
        sep=",",
        header=0,
        skipinitialspace=True
    )

    # Clean column names
    diviner.columns = diviner.columns.str.strip().str.upper()

    return diviner


def project_diviner(diviner):
    """Project diviner data to new CRS."""
    # Define Lat/Lon Lunar CRS
    moon_geographic = CRS.from_proj4(
        "+proj=lonlat "
        "+R=1737400 "
        "+no_defs"
    )

    # Define lunar south pole CRS
    moon_south_pole = CRS.from_proj4(
        "+proj=stere "
        "+lat_0=-90 "
        "+lat_ts=-90 "
        "+lon_0=0 "
        "+R=1737400 "
        "+x_0=0 "
        "+y_0=0 "
        "+units=m "
        "+no_defs"
    )

    transformer = Transformer.from_crs(moon_geographic, moon_south_pole, always_xy=True)

    # Convert lat/lon/alt to X/Y/Z
    lat_column = "TRI_CLAT"
    lon_column = "TRI_CLON"

    diviner["X"], diviner["Y"] = transformer.transform(
        diviner[lon_column].to_numpy(),
        diviner[lat_column].to_numpy(),
    )

    # convert values from m to km
    diviner["X_km"] = diviner["X"] / 1000
    diviner["Y_km"] = diviner["Y"] / 1000

    return diviner


def select_roi(data):
    """Down select data only within ROI"""
    roi_data = data[
        (data["X"] >= roi["xmin"]) &
        (data["X"] <= roi["xmax"]) &
        (data["Y"] >= roi["ymin"]) &
        (data["Y"] <= roi["ymax"])
    ].copy()
    return roi_data


def save_diviner_roi(diviner):
    np.savez_compressed(
        "../../results/roi_annual_temperature.npz",
        X=diviner["X"].to_numpy(),
        Y=diviner["Y"].to_numpy(),
        latitude=diviner["TRI_CLAT"].to_numpy(),
        longitude=diviner["TRI_CLON"].to_numpy(),
        temperature=diviner["TEMP_AVG"].to_numpy(),
    )


def plot_entire_data(diviner: pd.DataFrame):
    fig = px.scatter(
        diviner,
        x="X_km",
        y="Y_km",
        color="TEMP_AVG",
        color_continuous_scale="Inferno",
        title="Diviner South Pole Annual Temperature",
        labels={
            "X_km": "X [km]",
            "Y_km": "Y [km]",
            "TEMP_AVG": "Temperature [K]",
        },
        hover_data=["X_km", "Y_km", "TEMP_AVG"],
    )

    fig.update_traces(marker=dict(size=2))

    fig.update_layout(
        width=900,
        height=900,
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1,
        )
    )

    #fig.show()
    fig.write_html("../../results/south_pole_annual_temperature.html")


def plot_roi_data(diviner: pd.DataFrame):
    fig = px.scatter(
        diviner,
        x="X_km",
        y="Y_km",
        color="TEMP_AVG",
        color_continuous_scale="Inferno",
        title="Diviner ROI Annual Temperature",
        labels={
            "X_km": "X [km]",
            "Y_km": "Y [km]",
            "TEMP_AVG": "Temperature [K]",
        },
        hover_data=["X_km", "Y_km", "TEMP_AVG"],
    )

    fig.update_traces(marker=dict(size=2))

    fig.update_layout(
        width=900,
        height=900,
        yaxis=dict(
            scaleanchor="x",
            scaleratio=1,
        )
    )

    #fig.show()
    fig.write_html("../../results/roi_annual_temperature.html")


def main():
    """Handle thermal data.

    Steps:
    1. Load data
    2. Project data to new CRS
    3. Define ROI
    4. Down select ROI
    5. Visualize entire dataset
    6. Visualize ROI
    """
    # specify filepath
    file_path = "../../data/dlre_prp_south.tab.txt"

    # Load dataset
    diviner = load_diviner(file_path)

    # Project data to new CRS
    diviner = project_diviner(diviner)

    # Clean data
    diviner = diviner.dropna(
        subset=["X_km", "Y_km", "TEMP_AVG"]
    )

    # Down select data to ROI
    diviner_roi = select_roi(diviner)

    # Save data
    save_diviner_roi(diviner_roi)

    # Set up plotting
    diviner_plot_df = diviner.iloc[::].copy()
    diviner_roi_plot_df = diviner_roi.iloc[::].copy()

    # Visualize entire dataset
    plot_entire_data(diviner_plot_df)

    # Visualize the selected region
    plot_roi_data(diviner_roi_plot_df)


if __name__ == "__main__":
    main()