# Overview
This repo consists of 2 different types of scripts. There are the data handling scripts and the data analysis scripts. The data handling scripts take in the raw NASA data, down select, visualize, and project the data. The data analysis scripts utilize the results of the data handling scripts, fusing the data together, iterating over it to determine the amount of clusters to use, and to perform the final clustering.

## Data Fusion
This script takes in the output .tif and .npz files from the data handling scripts and projects the data onto a single unified grid.

## Elbow Analysis
This script takes the output of `data_fusion.py` and performs the elbow method on it to determine the best number of clusters to use on the dataset. The resulting plot indicates 5 clusters is best.

## Clustering Analysis
This script is the main analysis script where the results of `data_fusion.py` are pulled in, and PCA is run on the data for dimensional reduction. From there, K-Means clustering is performed on the output of the PCA, using 99% variance. The final results are plotted in PCA space and reprojected back onto the original map.

### Region of Interest
This script is a configuration file for the data handlers scripts to have a unified region of interest when downselecting different datasets.

