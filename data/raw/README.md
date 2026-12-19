# Raw data (not included)

The raw source files are too large to keep in this repository. To rebuild `data/processed/`, put them here:

- `CISO.xlsx`: EIA-930 balancing authority file for CISO, from https://www.eia.gov/electricity/gridmonitor/
- `weather/*.psv`: NOAA GHCNh yearly station files for 2019-2025, stations USW00093193, USW00023293, USW00023129, USW00003102, USW00023188, USW00023155, USW00023182

Then run `data_cleaning.R` from the project root. See the main README for details.
