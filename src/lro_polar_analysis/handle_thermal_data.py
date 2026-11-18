import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import plotly.express as px


def plot_entire_data(diviner: pd.DataFrame, temperature: str):
    fig = px.scatter(
        diviner,
        x="X_km",
        y="Y_km",
        color=temperature,
        color_continuous_scale="Inferno",
        title="Diviner South Pole Annual Temperature",
        labels={
            "X_km": "X [km]",
            "Y_km": "Y [km]",
            temperature: "Temperature [K]",
        },
        hover_data=["X_km", "Y_km", temperature],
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


def main():
    """Handle thermal data.

    Steps:
    1. Load data
    2. Project data to new CRS
    3. Plot entire dataset
    4. Plot selected region
    5. Save selected region for later analysis
    """

    # specify filepath
    file_path = "../../data/dlre_prp_south.tab.txt"

    # Load dataset
    diviner = pd.read_csv(
        file_path,
        sep=",",
        header=0,
        skipinitialspace=True
    )

    # Clean column names
    diviner.columns = diviner.columns.str.strip().str.upper()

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

    # extract temperature data
    temperature_column = "TEMP_AVG"

    diviner_plot_df = diviner.iloc[::].copy()
    diviner_plot_df = diviner_plot_df.dropna(
        subset=["X_km", "Y_km", temperature_column]
    )

    # Visualize entire dataset
    plot_entire_data(diviner_plot_df, temperature_column)

    # Create Specific region from data


    # Save region for later analysis


    # Plot selected region



if __name__ == "__main__":
    main()