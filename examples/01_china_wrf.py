"""Where did the air over four Chinese cities come from? Four days back on WRF met.

Beijing, Shanghai, Guangzhou and Chengdu, each the surface grid box that holds it, observed as
an hourly mean ending at ``--end`` (default 2018-03-03 00 UTC). All four go back in time in one
run of ``rewind.backtrack`` on the China 36 km grid (169 x 113 x 48).

Prints, per city, where the observed air was 24, 48, 72 and 96 hours earlier, how high, and how
much of it had come in through the domain boundary, and writes to ``examples/output``

* ``china_influence.png``: the share of the observed air above each cell, at four times back;
* ``china_footprint.png``: the sensitivity of each observation to surface emissions over the
  whole period, with the mean back trajectory;
* ``china_profile.png``: how high the observed air was, as a time-height section and as
  vertical profiles at four times back;
* ``china_backtrack.gif``: the influence plumes going back in time, hour by hour.

Run: python examples/01_china_wrf.py [--wrf-dir /path/to/wrfout_files]
     (default /mnt/x/china_new: wrfout_d01_YYYY-MM-DD_00:00:00 or ..._mean.nc, 48 records a day)
About 8 minutes on a CPU for 96 hours.
"""

from city_backtrack import run

WRF_DIR = "/mnt/x/china_new"  # 48 layers, half-hourly history files

# name, latitude, longitude, colour
CITIES = [
    ("Beijing", 39.90, 116.40, "#0072B2"),
    ("Shanghai", 31.23, 121.47, "#D55E00"),
    ("Guangzhou", 23.13, 113.26, "#009E73"),
    ("Chengdu", 30.57, 104.07, "#CC79A7"),
]

if __name__ == "__main__":
    run(CITIES, prefix="china", description=__doc__.split("\n")[0], wrf_dir=WRF_DIR)
