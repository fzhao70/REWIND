"""Where did the air over seven US cities come from? Four days back on WRF met.

Los Angeles, San Francisco, New York, Washington DC, Atlanta, Denver and Miami, each the surface
grid box that holds it, observed as an hourly mean ending at ``--end`` (default 2018-03-03
00 UTC). All seven go back in time in one run of ``rewind.backtrack`` on the US 36 km grid
(155 x 119 x 48).

Prints and writes what ``01_china_wrf.py`` does, to ``examples/output/us_*``.

Run: python examples/03_us_wrf.py [--wrf-dir /path/to/wrfout_files]
     (default /mnt/x/us_new: wrfout_d01_YYYY-MM-DD_00:00:00 or ..._mean.nc, 48 records a day)
About 15 minutes on a CPU for 96 hours.
"""

from city_backtrack import run

WRF_DIR = "/mnt/x/us_new"  # 48 layers, half-hourly history files

# name, latitude, longitude, colour
CITIES = [
    ("Los Angeles", 34.05, -118.24, "#0072B2"),
    ("San Francisco", 37.77, -122.42, "#56B4E9"),
    ("Denver", 39.74, -104.99, "#E69F00"),
    ("Atlanta", 33.75, -84.39, "#009E73"),
    ("Miami", 25.76, -80.19, "#CC79A7"),
    ("Washington DC", 38.91, -77.04, "#D55E00"),
    ("New York", 40.71, -74.01, "#444444"),
]

if __name__ == "__main__":
    run(CITIES, prefix="us", description=__doc__.split("\n")[0], wrf_dir=WRF_DIR)
