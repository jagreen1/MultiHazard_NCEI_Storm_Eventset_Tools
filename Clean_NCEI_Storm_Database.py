###########################################################################
"""
Published 2026
@author: Joshua Green - University of Southampton

Please cite the datasets and preprocessing script if used in any publications:
Green, J. (2026) NCEI Storm Multihazard Eventset. [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.20285674.
Green, J. (2026) MultiHazard_NCEI_Storm_Eventset_Tools. Github. https://github.com/jagreen1/MultiHazard_NCEI_Storm_Eventset_Tools.

This module processes and cleans storm event data from NOAA NCEI's Storm Events Database, applying 
data quality checks, standardization rules, timezone conversions,  inflation adjustments, and more.

Note that the current implementation is only designed to create databases within the time period of 1950 to 2024.
###########################################################################

# External input files - The example input files are configured to create the dataset up until 2024.
# For later years, users will have to download updated input files.

Access the most recent csv file for the NCEI Storm Database via HTTP or FTP. Use the download function to automatically extract the files to a defined directory.
- Requires 'details' files (i.e., StormEvents_details-ftp_v1.0), not the 'locations' or 'fatalities' files
- http://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/
- ftp://ftp.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/

Access the most recent txt file for the conversion between NWS-Forecast-Zone and CB-County-FIPS. Define the filepath when running the main function.
- https://www.weather.gov/gis/ZoneCounty

Access the most recent txt file for BLS CPI (urban consumers) inflation conversion. Define the filepath and target year of inflation when running the main function.
- CUUR0000SA0 - All items in U.S. city average, all urban consumers, not seasonally adjusted
- The input file must contain annual CPI averages, and must be formatted in the same manner as the example txt file.
- https://data.bls.gov/timeseries/CUUR0000SA0
- https://download.bls.gov/pub/time.series/cu/cu.data.1.AllItems
- https://download.bls.gov/pub/time.series/cu/cu.txt
"""
###########################################################################

from datetime import datetime
import glob
import os
import re
import tempfile
import numpy as np
import pandas as pd
import geopandas as gpd
import pytz
from ftplib import FTP, all_errors as ftp_errors
import urllib.request
import urllib.error
from urllib.parse import urlparse
from pathlib import Path
import pyarrow.parquet as pq


pd.set_option('display.max_columns', None)


# ============================================================================
# TIMEZONE AND MAPPING CONFIGURATIONS
# ============================================================================

TIMEZONE_SUBSTITUTIONS = {
    "CDT": "CST",
    "CSC": "CST",
    "EDT": "EST",
    "GMT": "CST",
    "GST": "CHST",
    "MDT": "MST",
    "PDT": "PST",
    "SCT": "CST",
}

STATE_TIMEZONE_MAP = {
    "GUAM": "CHST",
    "ALASKA": "AKST",
    "ATLANTIC": "EST",
    "HAWAII": "HST",
    "PUERTO RICO": "AST",
    "VIRGIN ISLANDS": "AST",
}

UNKNOWN_TIMEZONE_FALLBACK = {
    "HAWAII": "HST",
    "OKLAHOMA": "CST",
    "MASSACHUSETTS": "EST",
    "GEORGIA": "EST",
    "ILLINOIS": "CST",
}

ABBREV_TO_IANA = {
    'EST': 'America/New_York',
    'CST': 'America/Chicago',
    'MST': 'America/Denver',
    'PST': 'America/Los_Angeles',
    'HST': 'Pacific/Honolulu',
    'CHST': 'Pacific/Guam',
    'SST': 'Pacific/Samoa',
    'AKST': 'America/Anchorage',
    'AST': 'America/Puerto_Rico',
}

SOURCE_ACRONYMS = ["Asos", "Awos", "Awss", "Nws", "C-Man", "Raws", "Shave", "Snotel", "Wlon"]

SOURCE_STANDARDIZATION = {
    "Arpt Equip(AWOS,ASOS)": "AWOS,ASOS,Mesonet,Etc",
    "Coastal Observing Station": "Coast Guard",
    "Cocorahs": "CoCoRaHS",
    "Coop Observer": "Cooperative Network Observer",
    "Coop Station": "Cooperative Network Observer",
    "Dept Of Highways": "Department Of Highways",
    "Fire Dept/Rescue Squad": "Fire Department/Rescue",
    "General Public": "Public",
    "Govt Official": "State Official",
    "Manual Input": "Unknown",
    "Meteorologist(Non NWS)": "Public",
    "NWS Employee(Off Duty)": "NWS Employee",
    "Npop": "Unknown",
    "Official NWS Obs.": "Official NWS Observations",
}

EVENT_TYPE_STANDARDIZATION = {
    r"^HAIL.*": "Hail",
    r"^High Snow$": "Heavy Snow",
    r"^Hurricane$": "Hurricane",
    r"^OTHER$": "Dust Devil",
    r"^THUNDERSTORM WIND.*": "Thunderstorm Wind",
    r"^TORNADO.*": "Tornado",
    r"^Volcanic Ashfall.*": "Volcanic Ash",
    "Hurricane (Typhoon)": "Hurricane/Typhoon",
    "TropicalDepression": "Tropical Depression"
}

HAZARD_ACRONYM_MAP = {
    "Avalanche": "av",
    "Blizzard": "bz",
    "Coastal Flood": "cfl",
    "Lakeshore Flood": "cfl",
    "Cold/Wind Chill": "cw",
    "Extreme Cold/Wind Chill": "cw",
    "Dust Devil": "tn",
    "Debris Flow": "df",
    "Drought": "dr",
    "Dust Storm": "ds",
    "High Wind": "ew",
    "Strong Wind": "ew",
    "Heavy Wind": "ew",
    "Funnel Cloud": "fc",
    "Frost/Freeze": "ff",
    "Freezing Fog": "fg",
    "Dense Fog": "fg",
    "Flood": "fl",
    "Hail": "hl",
    "High Surf": "hs",
    "Hurricane/Typhoon": "tc",
    "Hurricane": "tc",
    "Heat": "hw",
    "Excessive Heat": "hw",
    "Ice Storm": "is",
    "Lake-Effect Snow": "sn",
    "Astronomical Low Tide": "lt",
    "Lightning": "ltn",
    "Marine High Wind": "mew",
    "Marine Strong Wind": "mew",
    "Marine Dense Fog": "mfg",
    "Marine Hail": "mhl",
    "Marine Hurricane/Typhoon": "mtc",
    "Marine Lightning": "mltn",
    "Marine Tropical Storm": "mtc",
    "Marine Tropical Depression": "mtc",
    "Marine Thunderstorm Wind": "mtw",
    "Northern Lights": "nl",
    "Heavy Rain": "rn",
    "Flash Flood": "pfl",
    "Rip Current": "rc",
    "Seiche": "se",
    "Sleet": "sl",
    "Dense Smoke": "sm",
    "Heavy Snow": "sn",
    "Storm Surge/Tide": "sst",
    "Sneakerwave": "swv",
    "Tropical Storm": "tc",
    "Tropical Depression": "tc",
    "Tornado": "tn",
    "Tsunami": "ts",
    "Thunderstorm Wind": "tw",
    "Volcanic Ash": "vo",
    "Wildfire": "wf",
    "Waterspout": "wp",
    "Winter Storm": "ws",
    "Winter Weather": "ww",
}

HAZARD_NAME_MAP = {
    "av": "Avalanche",
    "bz": "Blizzard",
    "cfl": "Coastal Flood",
    "cw": "Cold/Wind Chill",
    "df": "Debris Flow",
    "dr": "Drought",
    "ds": "Dust Storm",
    "ew": "Extreme Wind",
    "fc": "Funnel Cloud",
    "ff": "Frost/Freeze",
    "fg": "Fog",
    "fl": "Flood",
    "hl": "Hail",
    "hs": "High Surf",
    "hw": "Heat",
    "is": "Ice Storm",
    "lt": "Astronomical Low Tide",
    "ltn": "Lightning",
    "mew": "Marine Extreme Wind",
    "mfg": "Marine Fog",
    "mhl": "Marine Hail",
    "mtc": "Marine Tropical Cyclone",
    "mltn": "Marine Lightning",
    "mtw": "Marine Thunderstorm Wind",
    "nl": "Northern Lights",
    "rn": "Rain",
    "pfl": "Flash Flood",
    "rc": "Rip Current",
    "se": "Seiche",
    "sl": "Sleet",
    "sm": "Smoke",
    "sn": "Snow",
    "sst": "Storm Surge/Tide",
    "swv": "Sneakerwave",
    "tc": "Tropical Cyclone",
    "tn": "Tornado",
    "ts": "Tsunami",
    "tw": "Thunderstorm Wind",
    "vo": "Volcanic Ash",
    "wf": "Wildfire",
    "wp": "Waterspout",
    "ws": "Winter Storm",
    "ww": "Winter Weather",
}

OUTPUT_COLUMNS = [
    "EPISODE_ID", "EVENT_ID", "GEOID", "STATE", "STATE_FIPS", "EVENT_TYPE",
    "ORIG_EVENT_TYPE", "HAZARD", "CZ_TYPE", "CZ_FIPS", "CZ_NAME",
    "BEGIN_DATETIME_UTC", "END_DATETIME_UTC", "BEGIN_DATETIME", "END_DATETIME",
    "start_year", "end_year", "WFO", "CZ_TIMEZONE", "INJURIES_DIRECT",
    "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT", "DAMAGE_PROPERTY",
    "DAMAGE_CROPS", "ADJ_DAMAGE_PROPERTY", "ADJ_DAMAGE_CROPS", "TOTAL_INJURIES",
    "TOTAL_DEATHS", "TOTAL_ADJ_DAMAGE", "SOURCE", "MAGNITUDE", "MAGNITUDE_TYPE",
    "FLOOD_CAUSE", "CATEGORY", "TOR_F_SCALE", "TOR_LENGTH", "TOR_WIDTH",
    "TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS", "TOR_OTHER_CZ_NAME",
    "BEGIN_RANGE", "BEGIN_AZIMUTH", "BEGIN_LOCATION", "END_RANGE", "END_AZIMUTH",
    "END_LOCATION", "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "DATA_SOURCE",
    "EPISODE_NARRATIVE", "EVENT_NARRATIVE",
]


# ============================================================================
# DOWNLOAD FUNCTIONS
# ============================================================================

def download_from_http(url, output_dir, pattern="StormEvents_details-ftp_v1.0*.csv.gz"):
    """
    Download files matching pattern from HTTP URL using directory listing.
    
    Parameters
    ----------
    url : str
        Base HTTP URL to the directory (e.g., 'http://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/')
    output_dir : str
        Local directory to save downloaded files
    pattern : str
        Regex pattern to match filenames (e.g., 'StormEvents_details-ftp_v1.0*.csv.gz')
    
    Returns
    -------
    int
        Number of files downloaded
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert glob pattern to regex
    regex_pattern = pattern.replace("*", ".*")
    regex = re.compile(regex_pattern)
    
    try:
        print(f"Fetching directory listing from {url}")
        with urllib.request.urlopen(url) as response:
            html = response.read().decode('utf-8')
        
        # Extract filenames from HTML links
        filenames = re.findall(r'href=["\']([^"\']+\.csv\.gz)["\']', html)
        matching_files = [f for f in filenames if regex.match(f)]
        
        if not matching_files:
            print(f"No files matching pattern '{pattern}' found at {url}")
            return 0
        
        print(f"Found {len(matching_files)} files matching pattern")
        
        downloaded_count = 0
        for filename in matching_files:
            file_url = url.rstrip('/') + '/' + filename
            output_path = os.path.join(output_dir, filename)
            
            # Skip if already exists
            if os.path.exists(output_path):
                print(f"  ✓ {filename} (already exists)")
                downloaded_count += 1
                continue
            
            try:
                print(f"  ⬇ Downloading {filename}...")
                urllib.request.urlretrieve(file_url, output_path)
                print(f"  ✓ {filename} downloaded successfully")
                downloaded_count += 1
            except urllib.error.URLError as e:
                print(f"  ✗ Failed to download {filename}: {str(e)}")
        
        return downloaded_count
    
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to connect to {url}: {str(e)}")
    except Exception as e:
        raise Exception(f"Error downloading from HTTP: {str(e)}")


def download_from_ftp(server, output_dir, pattern="StormEvents_details-ftp_v1.0*.csv.gz"):
    """
    Download files matching pattern from FTP server.
    
    Parameters
    ----------
    server : str
        FTP server address (e.g., 'ftp.ncei.noaa.gov')
    output_dir : str
        Local directory to save downloaded files
    pattern : str
        Glob pattern to match filenames (e.g., 'StormEvents_details-ftp_v1.0*.csv.gz')
    
    Returns
    -------
    int
        Number of files downloaded
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert glob pattern to regex
    regex_pattern = pattern.replace("*", ".*")
    regex = re.compile(regex_pattern)
    
    try:
        print(f"Connecting to FTP server {server}...")
        ftp = FTP(server)
        ftp.login()  # Anonymous login
        ftp.cwd('pub/data/swdi/stormevents/csvfiles/')
        
        # List all files in directory
        filenames = ftp.nlst()
        matching_files = [f for f in filenames if regex.match(f) and f.endswith('.gz')]
        
        if not matching_files:
            print(f"No files matching pattern '{pattern}' found on FTP server")
            ftp.quit()
            return 0
        
        print(f"Found {len(matching_files)} files matching pattern")
        
        downloaded_count = 0
        for filename in matching_files:
            output_path = os.path.join(output_dir, filename)
            
            # Skip if already exists
            if os.path.exists(output_path):
                print(f"  ✓ {filename} (already exists)")
                downloaded_count += 1
                continue
            
            try:
                print(f"  ⬇ Downloading {filename}...")
                with open(output_path, 'wb') as f:
                    ftp.retrbinary(f'RETR {filename}', f.write)
                print(f"  ✓ {filename} downloaded successfully")
                downloaded_count += 1
            except ftp_errors as e:
                print(f"  ✗ Failed to download {filename}: {str(e)}")
        
        ftp.quit()
        return downloaded_count
    
    except ftp_errors as e:
        raise ConnectionError(f"Failed to connect to FTP server {server}: {str(e)}")
    except Exception as e:
        raise Exception(f"Error downloading from FTP: {str(e)}")


def download_ncei_storm_data(output_dir, method='http', skip_existing=True):
    """
    Download NCEI Storm Events Database CSV files.
    
    Parameters
    ----------
    output_dir : str
        Local directory to save downloaded files. Created if it doesn't exist.
    method : str, optional
        Download method: 'http' or 'ftp' (default: 'http')
    skip_existing : bool, optional
        Skip files that already exist in output directory (default: True)
    
    Returns
    -------
    int
        Number of files downloaded (or found if skip_existing=True)
    
    Examples
    --------
    >>> download_ncei_storm_data('C:/data/storm_events', method='http')
    >>> download_ncei_storm_data('/home/data/storm_events', method='ftp')
    """
    
    print(f"\n{'='*70}")
    print(f"NCEI Storm Events Database Downloader")
    print(f"{'='*70}")
    print(f"Output directory: {output_dir}")
    print(f"Download method: {method}")
    print(f"Skip existing files: {skip_existing}")
    print(f"{'='*70}\n")
    
    pattern = "StormEvents_details-ftp_v1.0*.csv.gz"
    
    try:
        if method.lower() == 'http':
            url = 'http://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/'
            count = download_from_http(url, output_dir, pattern)
        elif method.lower() == 'ftp':
            server = 'ftp.ncei.noaa.gov'
            count = download_from_ftp(server, output_dir, pattern)
        else:
            raise ValueError(f"Invalid method '{method}'. Use 'http' or 'ftp'.")
        
        print(f"\n{'='*70}")
        print(f"Download complete: {count} files")
        print(f"{'='*70}\n")
        
        return count
    
    except Exception as e:
        print(f"\nDownload failed: {str(e)}")
        raise


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_storm_data(input_dir, pattern="*details*.csv.gz"):
    """Load and concatenate compressed CSV files from input directory."""
    csv_files = glob.glob(os.path.join(input_dir, pattern))
    if not csv_files:
        raise FileNotFoundError(f"No files matching pattern '{pattern}' found in {input_dir}")
    dataframes = [pd.read_csv(f, low_memory=False, compression='gzip') for f in csv_files]
    return pd.concat(dataframes, ignore_index=True)


def read_file(path, delimiter):
    lower = path.lower()
    if lower.endswith(('.parquet', '.pq')):
        geo = b'geo' in (pq.read_schema(path).metadata or {})
        return gpd.read_parquet(path) if geo else pd.read_parquet(path)
    if lower.endswith('.zip'):
        return gpd.read_file(f"zip://{path}")
    if lower.endswith(('.shp', '.geojson', '.json', '.gpkg')):
        return gpd.read_file(path)
    return pd.read_csv(path, delimiter=delimiter)


def load_lookup_data(source, delimiter=','):
    """Load a Parquet, shapefile/GeoJSON/GeoPackage, or delimited text file from a path or URL."""
    is_url = source.startswith(('http://', 'https://', 'ftp://'))
    path = urlparse(source).path.lower() if is_url else source.lower()

    try:
        if not is_url and not os.path.exists(source):
            raise FileNotFoundError(f"Lookup file not found: {source}")
        if is_url and path.endswith('.shp'):
            raise ValueError("Remote shapefiles must be a .zip archive, not a bare .shp URL")

        if is_url and path.endswith(('.zip', '.parquet', '.pq')):
            with tempfile.TemporaryDirectory() as tmp_dir:
                local = os.path.join(tmp_dir, os.path.basename(path))
                urllib.request.urlretrieve(source, local)
                data = read_file(local, delimiter)
                return data

        data = read_file(local, delimiter)
        return data

    except Exception as e:
        raise ValueError(f"Failed to load data from {source}: {str(e)}")

def prepare_county_shapefiles(shapefile_path):
    """Load and prepare US county shapefile."""
    us_county_polygons = load_lookup_data(shapefile_path)
    us_county_polygons = us_county_polygons.dissolve(by='GEOID')
    us_county_polygons = us_county_polygons.reset_index(drop=False)
    us_county_polygons['GEOID'] = us_county_polygons['GEOID'].astype(str).str.zfill(5)
    print(f'US County Polygon CRS: {us_county_polygons.geometry.crs}')
    return us_county_polygons

def filter_required_fields(df):
    """Remove records with missing critical fields."""
    initial_count = len(df)
    
    df = df[df["EVENT_ID"].notna()]
    df["EVENT_ID"] = df["EVENT_ID"].astype(int)
    df = df[df["STATE"].notna()]
    df = df[df["STATE_FIPS"].notna()]
    df["STATE_FIPS"] = df["STATE_FIPS"].astype(int)
    df = df[df["EVENT_TYPE"].notna()]
    df = df[df["CZ_FIPS"].notna()]
    
    removed = initial_count - len(df)
    print(f"Filtered required fields: removed {removed} records")
    return df
    
def standardize_location_fields(
    df,
    nws_to_fips_df,
    county_gdf,
    remove_unconverted=True,
):
    """Standardize county identifiers, convert zone rows, and report failed zones."""
    def clean_text(series):
        return (
            series.astype(str)
            .str.strip()
            .str.upper()
            .str.replace(r"\s+", " ", regex=True)
        )

    def clean_code(series, width):
        return (
            series.astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(width)
        )

    def canonical_name(value):
        """Remove county-type suffixes and generic COUNTY words from names."""
        if pd.isna(value):
            return None

        name = str(value).strip().upper()
        name = re.sub(r"\s*\([A-Z]\)$", "", name)
        name = re.sub(r"\bCOUNTY\b", "", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name or None

    def compile_name_pattern(value):
        """Compile a flexible regex from the significant name tokens."""
        name = canonical_name(value)
        if name is None:
            return None

        tokens = re.findall(r"[A-Z0-9]+", name)
        if not tokens:
            return None

        pattern = (
            r"(?<![A-Z0-9])"
            + r"[^A-Z0-9]*".join(re.escape(token) for token in tokens)
            + r"(?![A-Z0-9])"
        )
        return re.compile(pattern)

    def names_match(event_name, event_pattern, reference_name, reference_pattern):
        if event_pattern is None or reference_pattern is None:
            return False

        normalized_event = canonical_name(event_name)
        normalized_reference = canonical_name(reference_name)
        if normalized_event is None or normalized_reference is None:
            return False

        return (
            event_pattern.search(normalized_reference) is not None
            or reference_pattern.search(normalized_event) is not None
        )

    df = df.copy().reset_index(drop=True)
    original_df = df.copy()

    # Normalize event fields.
    df["STATE"] = clean_text(df["STATE"])
    df["STATE_FIPS"] = clean_code(df["STATE_FIPS"], 2)
    df["CZ_NAME"] = clean_text(df["CZ_NAME"])
    df["CZ_FIPS"] = clean_code(df["CZ_FIPS"], 3)

    # Prepare county GeoDataFrame candidates, preserving row order.
    required_gdf = {"STATEFP", "NAME"}
    missing_gdf = required_gdf - set(county_gdf.columns)
    if missing_gdf:
        raise ValueError(
            f"County GeoDataFrame is missing required columns: {sorted(missing_gdf)}"
        )

    gdf = county_gdf.copy()
    gdf["STATEFP"] = clean_code(gdf["STATEFP"], 2)
    gdf["NAME"] = clean_text(gdf["NAME"])

    if "GEOID" in gdf.columns:
        gdf["COUNTY_GEOID"] = clean_code(gdf["GEOID"], 5)
    elif "COUNTYFP" in gdf.columns:
        gdf["COUNTYFP"] = clean_code(gdf["COUNTYFP"], 3)
        gdf["COUNTY_GEOID"] = gdf["STATEFP"] + gdf["COUNTYFP"]
    else:
        raise ValueError(
            "County GeoDataFrame must contain either 'GEOID' or 'COUNTYFP'"
        )

    valid_gdf = gdf.loc[
        gdf["STATEFP"].str.fullmatch(r"\d{2}", na=False)
        & gdf["NAME"].notna()
        & gdf["NAME"].ne("")
        & gdf["COUNTY_GEOID"].str.fullmatch(r"\d{5}", na=False)
        & gdf["COUNTY_GEOID"].str[:2].eq(gdf["STATEFP"])
    ]

    gdf_candidates = {}
    for state_fips, county_name, geoid in valid_gdf[
        ["STATEFP", "NAME", "COUNTY_GEOID"]
    ].itertuples(index=False, name=None):
        name_pattern = compile_name_pattern(county_name)
        if name_pattern is not None:
            gdf_candidates.setdefault(state_fips, []).append(
                (county_name, geoid, name_pattern)
            )

    # County-event candidates are retained as a fallback for zone conversion.
    county_rows = df.loc[
        df["CZ_TYPE"].eq("C"),
        ["STATE", "STATE_FIPS", "CZ_NAME", "CZ_FIPS"],
    ].copy()

    county_rows = county_rows.loc[
        county_rows["CZ_FIPS"].str.fullmatch(r"\d{3}", na=False)
        & county_rows["CZ_NAME"].notna()
        & county_rows["CZ_NAME"].ne("")
    ]

    county_candidates = {}
    for state, state_fips, county_name, county_fips in county_rows.itertuples(
        index=False, name=None
    ):
        name_pattern = compile_name_pattern(county_name)
        if name_pattern is not None:
            county_candidates.setdefault((state, state_fips), []).append(
                (county_name, county_fips, name_pattern)
            )

    # Prepare the NWS lookup on a copy; do not modify the source lookup.
    required_lookup = {"STATE", "NAME", "COUNTY", "FIPS"}
    missing_lookup = required_lookup - set(nws_to_fips_df.columns)
    if missing_lookup:
        raise ValueError(
            f"NWS lookup is missing required columns: {sorted(missing_lookup)}"
        )

    lookup = nws_to_fips_df.copy()
    lookup["STATE"] = clean_text(lookup["STATE"])
    lookup["NAME"] = clean_text(lookup["NAME"])
    lookup["COUNTY"] = clean_text(lookup["COUNTY"])
    lookup["FIPS"] = clean_code(lookup["FIPS"], 5)

    valid_lookup = lookup.loc[
        lookup["STATE"].notna()
        & lookup["NAME"].notna()
        & lookup["COUNTY"].notna()
        & lookup["COUNTY"].ne("")
        & lookup["FIPS"].str.fullmatch(r"\d{5}", na=False)
    ]

    lookup_candidates = {}
    for state, zone_name, county_name, fips in valid_lookup[
        ["STATE", "NAME", "COUNTY", "FIPS"]
    ].itertuples(index=False, name=None):
        zone_pattern = compile_name_pattern(zone_name)
        county_pattern = compile_name_pattern(county_name)

        if zone_pattern is not None and county_pattern is not None:
            lookup_candidates.setdefault(state, []).append(
                (zone_name, county_name, fips, zone_pattern, county_pattern)
            )

    failed_positions = []
    resolution_cache = {}

    # Process zone rows against the county GeoDataFrame.
    for idx, row in df.loc[df["CZ_TYPE"].isin(["Z"])].iterrows():
        state = row["STATE"]
        state_fips = row["STATE_FIPS"]
        event_name = row["CZ_NAME"]
        cz_type = row["CZ_TYPE"]

        if pd.isna(state_fips) or pd.isna(event_name):
            if cz_type == "Z":
                failed_positions.append(idx)
            continue

        cache_key = (cz_type, state, state_fips, event_name)

        if cache_key not in resolution_cache:
            event_pattern = compile_name_pattern(event_name)
            match = None

            # First, try matching the event name to county_gdf NAME.
            for county_name, geoid, reference_pattern in gdf_candidates.get(
                state_fips, ()
            ):
                if names_match(
                    event_name, event_pattern, county_name, reference_pattern
                ):
                    match = (county_name, geoid[-3:])
                    break

            # For zone rows only, fall back to county event rows and NWS lookup.
            if match is None and cz_type == "Z" and event_pattern is not None:
                for county_name, county_fips, reference_pattern in (
                    county_candidates.get((state, state_fips), ())
                ):
                    if names_match(
                        event_name, event_pattern, county_name, reference_pattern
                    ):
                        match = (county_name, county_fips)
                        break

            if match is None and cz_type == "Z" and event_pattern is not None:
                for (
                    zone_name,
                    county_name,
                    fips,
                    zone_pattern,
                    county_pattern,
                ) in lookup_candidates.get(state, ()):
                    if fips[:2] != state_fips:
                        continue

                    if (
                        names_match(event_name, event_pattern, zone_name, zone_pattern)
                        or names_match(
                            event_name, event_pattern, county_name, county_pattern
                        )
                    ):
                        match = (county_name, fips[-3:])
                        break

            resolution_cache[cache_key] = match

        match = resolution_cache[cache_key]

        if match is None:
            # Keep unmatched county rows as-is; report failed zone conversions.
            if cz_type == "Z":
                failed_positions.append(idx)
            continue

        county_name, county_fips = match
        df.at[idx, "CZ_NAME"] = county_name
        df.at[idx, "CZ_FIPS"] = county_fips

    failed_df = original_df.iloc[failed_positions].copy()

    # Format identifiers and create GEOID.
    df["CZ_FIPS"] = df["CZ_FIPS"].astype("string").str.zfill(3)
    df["STATE_FIPS"] = df["STATE_FIPS"].astype("string").str.zfill(2)
    df["GEOID"] = df["STATE_FIPS"] + df["CZ_FIPS"]

    # A failed zone mapping must not yield a GEOID made from the zone number.
    # if failed_positions:
    #     df.loc[failed_positions, "GEOID"] = pd.NA

    if remove_unconverted:
        df = df.drop(index=failed_positions).copy()

    if failed_positions:
        action = "removed" if remove_unconverted else "retained"
        print(
            f"{len(failed_df)} zone events failed location mapping and were {action}"
        )

    return df, failed_df
    
# def standardize_location_fields(df, nws_to_fips_df):
#     """Convert NWS zone events to counties and return unmatched events separately."""
#     def clean_text(series):
#         return (series.astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True))

#     def clean_code(series, width):
#         return (series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(width))

#     # Keep the original rows for the returned unmatched-events DataFrame.
#     original_df = df.copy()
#     df = df.copy().reset_index(drop=True)

#     # Normalize event fields.
#     df["STATE"] = clean_text(df["STATE"])
#     df["CZ_NAME"] = clean_text(df["CZ_NAME"])
#     df["STATE_FIPS"] = clean_code(df["STATE_FIPS"], 2)
#     df["CZ_FIPS"] = clean_code(df["CZ_FIPS"], 3)

#     # Work with a copy so the conversion table itself is not changed.
#     lookup = nws_to_fips_df.copy()
#     required = {"STATE", "ZONE", "NAME", "COUNTY", "FIPS"}
#     missing = required - set(lookup.columns)
#     if missing:
#         raise ValueError(f"NWS lookup is missing required columns: {sorted(missing)}")

#     lookup["STATE"] = clean_text(lookup["STATE"])
#     lookup["NAME"] = clean_text(lookup["NAME"])
#     lookup["COUNTY"] = clean_text(lookup["COUNTY"])
#     lookup["ZONE"] = clean_code(lookup["ZONE"], 3)
#     lookup["FIPS"] = clean_code(lookup["FIPS"], 5)
#     lookup["STATE_FIPS"] = lookup["FIPS"].str[:2]

#     valid_lookup = lookup.loc[
#         lookup["STATE"].notna()
#         & lookup["ZONE"].notna()
#         & lookup["NAME"].notna()
#         & lookup["COUNTY"].notna()
#         & lookup["COUNTY"].ne("")
#         & lookup["FIPS"].str.fullmatch(r"\d{5}", na=False)
#     ].copy()

#     # Match event STATE, STATE_FIPS, zone number, and input zone name (NAME).
#     # COUNTY and FIPS are the county values assigned to a matched event.
#     key_cols = ["STATE", "STATE_FIPS", "ZONE", "NAME"]
#     valid_lookup = valid_lookup.drop_duplicates(
#         subset=key_cols + ["COUNTY", "FIPS"]
#     )

#     # Accept only keys that identify one unique county/FIPS pair.
#     mapping = {}
#     for key, group in valid_lookup.groupby(key_cols, sort=False):
#         county_fips = group[["COUNTY", "FIPS"]].drop_duplicates()
#         if len(county_fips) == 1:
#             mapping[key] = county_fips.iloc[0].to_dict()

#     zone_mask = df["CZ_TYPE"].eq("Z")
#     unmatched_positions = []

#     for idx, row in df.loc[zone_mask].iterrows():
#         values = (row["STATE"],row["STATE_FIPS"],row["CZ_FIPS"],row["CZ_NAME"])

#         if any(pd.isna(value) for value in values):
#             unmatched_positions.append(idx)
#             continue

#         match = mapping.get(values)

#         # Confirm lookup FIPS belongs to the event's state.
#         if match is None or match["FIPS"][:2] != row["STATE_FIPS"]:
#             unmatched_positions.append(idx)
#             continue

#         df.at[idx, "CZ_NAME"] = match["COUNTY"]
#         df.at[idx, "CZ_FIPS"] = match["FIPS"][-3:]

#     # Return the unmatched original event rows separately, and remove them
#     # from the retained hazard-event set.
#     removed_df = original_df.iloc[unmatched_positions].copy()
#     df = df.drop(index=unmatched_positions).copy()

#     df["CZ_FIPS"] = df["CZ_FIPS"].astype("string").str.zfill(3)
#     df["STATE_FIPS"] = df["STATE_FIPS"].astype("string").str.zfill(2)
#     df["GEOID"] = df["STATE_FIPS"] + df["CZ_FIPS"]

#     print(f"Dropped {len(removed_df)} zone events without a valid county conversion")
#     return df, removed_df

# def standardize_location_fields(df):
#     """Clean and standardize county zone identifiers."""
#     df['CZ_NAME'] = df['CZ_NAME'].astype(str).str.strip().str.upper()
#     df["CZ_FIPS"] = df["CZ_FIPS"].astype(str).str.strip()
    
#     # Convert NWS zones (CZ_TYPE='Z') to county FIPS codes
#     cz_type_c = df[df["CZ_TYPE"] == "C"]
#     mapping = cz_type_c.set_index(["STATE_FIPS", "STATE", "CZ_NAME"])["CZ_FIPS"].to_dict()
    
#     def map_cz_fips(row):
#         if row["CZ_TYPE"] == "Z":
#             key = (row["STATE_FIPS"], row["STATE"], row["CZ_NAME"])
#             return mapping.get(key, row["CZ_FIPS"])
#         return row["CZ_FIPS"]
    
#     df["CZ_FIPS"] = df.apply(map_cz_fips, axis=1)
#     df["CZ_FIPS"] = df["CZ_FIPS"].astype(str).str.zfill(3)
#     df["STATE_FIPS"] = df["STATE_FIPS"].astype(str).str.zfill(2)
#     df["GEOID"] = df["STATE_FIPS"] + df["CZ_FIPS"]
    
#     return df


def standardize_source_field(df):
    """Standardize event source reporting names and acronyms."""
    df.SOURCE = df.SOURCE.str.title()
    
    for acronym in SOURCE_ACRONYMS:
        pattern = f"\\b{acronym}\\b"
        replacement = acronym.upper()
        df.SOURCE = df.SOURCE.str.strip().replace(pattern, replacement, regex=True)
    
    for original, replacement in SOURCE_STANDARDIZATION.items():
        df.SOURCE = df.SOURCE.str.replace(original, replacement, regex=False)
    
    return df


def standardize_event_types(df):
    """Standardize and abbreviate hazard event type names."""
    for original, replacement in EVENT_TYPE_STANDARDIZATION.items():
        df.EVENT_TYPE = df.EVENT_TYPE.str.strip().replace(original, replacement, regex=True)
    
    df["ORIG_EVENT_TYPE"] = df["EVENT_TYPE"].copy()
    df["HAZARD"] = df["EVENT_TYPE"].map(HAZARD_ACRONYM_MAP)
    df["EVENT_TYPE"] = df["HAZARD"].map(HAZARD_NAME_MAP)
    
    return df


def standardize_timezones(df):
    """Standardize timezone abbreviations and assign state-based defaults."""
    def assign_state_tz(state):
        s = (state or "").strip().upper()
        for key, tz in STATE_TIMEZONE_MAP.items():
            if key in s:
                return tz
        return None
    
    picks = df["STATE"].apply(assign_state_tz)
    df.loc[picks.notna(), "CZ_TIMEZONE"] = picks[picks.notna()]
    
    df.CZ_TIMEZONE = df.CZ_TIMEZONE.str.strip().replace(r"-*\d*$", "", regex=True).str.upper()
    
    for original, replacement in TIMEZONE_SUBSTITUTIONS.items():
        df.CZ_TIMEZONE = df.CZ_TIMEZONE.str.replace(original, replacement, regex=False)
    
    for idx, row in df.query('CZ_TIMEZONE=="UNK"').iterrows():
        df.at[idx, "CZ_TIMEZONE"] = UNKNOWN_TIMEZONE_FALLBACK.get(row.STATE, "UNK")
    
    return df


def create_datetime_from_components(df, prefix):
    """Reconstruct datetime from YEARMONTH, DAY, and TIME fields."""
    dt_components = pd.to_datetime({
        "year": df[f"{prefix}YEARMONTH"] // 100,
        "month": df[f"{prefix}YEARMONTH"] % 100,
        "day": df[f"{prefix}DAY"],
        "hour": df[f"{prefix}TIME"] // 100,
        "minute": df[f"{prefix}TIME"] % 100,
    })
    return pd.to_datetime(dt_components)


def convert_to_utc(df, dt_col, tz_col):
    """Convert local datetime to UTC using timezone abbreviation."""
    def row_to_utc(row):
        dt = row[dt_col]
        tzabbr = row.get(tz_col)
        
        if pd.isna(dt) or pd.isna(tzabbr):
            return pd.NaT
        
        iana = ABBREV_TO_IANA.get(tzabbr)
        if iana is None:
            return pd.NaT
        
        ts = pd.to_datetime(dt, errors="coerce")
        if pd.isna(ts):
            return pd.NaT
        
        if ts.tzinfo is not None and ts.tzinfo.utcoffset(ts) is not None:
            return ts.tz_convert("UTC")
        
        try:
            return ts.tz_localize(iana, nonexistent="shift_forward", ambiguous=False).tz_convert("UTC")
        except Exception as e:
            ename = type(e).__name__
            if ename in ("NonExistentTimeError", "AmbiguousTimeError"):
                return ts.tz_localize(iana, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC")
            return pd.NaT
    
    return df.apply(row_to_utc, axis=1)


def parse_damage_value(column):
    """Parse and scale damage values (e.g., '100K', '2.5M') to numeric."""
    price = column[column.notna()].astype(str).str.upper()
    valid_price = r"^[\d.]+[KMB]?$"
    price = price[price.str.contains(valid_price, regex=True)]
    
    has_K = price.str.contains("K")
    has_M = price.str.contains("M")
    has_B = price.str.contains("B")
    
    price = price.str.replace(r"[KMB]", "", regex=True).astype(float)
    scale = np.select([has_K, has_M, has_B], [1000, 1_000_000, 1_000_000_000], 1)
    
    return scale * price


def clean_impact_values(df):
    """Standardize impact fields (injuries, deaths, damage) and remove invalid values."""
    impact_cols = ['DEATHS_DIRECT', 'DEATHS_INDIRECT', 'INJURIES_DIRECT', 'INJURIES_INDIRECT']
    damage_cols = ['DAMAGE_CROPS', 'DAMAGE_PROPERTY']
    
    for col in impact_cols + damage_cols:
        df[col] = df[col].fillna(0).astype(int)
        df.loc[df[col] < 0, col] = 0
    
    return df


def apply_inflation_adjustment(df, cpi_lookup, target_year):
    """Adjust historical damage values to target year dollars using CPI."""
    df['INFLATION_YEAR'] = df['start_year']
    inflation_cpi_target = cpi_lookup.get(target_year)
    
    if inflation_cpi_target is None:
        raise ValueError(f"Target year {target_year} not found in CPI lookup")
    
    df['ADJ_DAMAGE_PROPERTY'] = df.apply(
        lambda row: round(row['DAMAGE_PROPERTY'] * (inflation_cpi_target / cpi_lookup[row['INFLATION_YEAR']])),
        axis=1
    )
    df['ADJ_DAMAGE_CROPS'] = df.apply(
        lambda row: round(row['DAMAGE_CROPS'] * (inflation_cpi_target / cpi_lookup[row['INFLATION_YEAR']])),
        axis=1
    )
    
    return df


def compute_aggregate_impacts(df):
    """Calculate total impacts across direct/indirect and property/crop categories."""
    df['TOTAL_ADJ_DAMAGE'] = (df['ADJ_DAMAGE_PROPERTY'] + df['ADJ_DAMAGE_CROPS']).fillna(0)
    df['TOTAL_DEATHS'] = (df['DEATHS_DIRECT'] + df['DEATHS_INDIRECT']).fillna(0)
    df['TOTAL_INJURIES'] = (df['INJURIES_DIRECT'] + df['INJURIES_INDIRECT']).fillna(0)
    
    return df


def compute_location_completeness(df):
    """Calculate data completeness metrics for location information."""
    total_events = len(df)
    
    metrics = {
        'with_coordinates': (df.BEGIN_LAT.notna() & df.BEGIN_LON.notna()).sum(),
        'with_geoid': df.GEOID.notna().sum(),
        'with_cz_name': df.CZ_NAME.notna().sum(),
        'with_cz_fips': df.CZ_FIPS.notna().sum(),
        'with_state_fips': df.STATE_FIPS.notna().sum(),
        'with_state_name': df.STATE.notna().sum(),
        'with_all_location': (
            df.CZ_NAME.notna() & df.CZ_FIPS.notna() & df.STATE_FIPS.notna() &
            df.STATE.notna() & df.BEGIN_LAT.notna() & df.BEGIN_LON.notna()
        ).sum(),
    }
    
    print("\n=== Data Quality Report ===")
    print(f"Total events: {total_events}")
    for key, count in metrics.items():
        pct = (count / total_events * 100) if total_events > 0 else 0
        print(f"{key}: {count} ({pct:.1f}%)")
    
    return metrics


# ============================================================================
# MAIN PROCESSING FUNCTION
# ============================================================================

def clean_ncei_storm_database(input_dir, output_dir, cpi_lookup_source, nws_zone_lookup_source,
                              county_shapefile_path, inflation_target_year, remove_unconverted_bol):
    """
    Process and clean NCEI Storm Events Database.
    
    Parameters
    ----------
    input_dir : str
        Directory containing raw compressed storm event CSV files. 
        Created if it doesn't exist.
    output_dir : str
        Directory for saving cleaned parquet output files. 
        Created if it doesn't exist.
    cpi_lookup_source : str
        Path to local CSV file or URL containing annual CPI inflation data.
        Expected columns: 'Year', 'Annual'
        Examples:
        - 'C:/data/US_BLS_CPI_Inflation_1950-2024.txt'
        - 'https://raw.githubusercontent.com/.../US_BLS_CPI_Inflation_1950-2024.txt'
    nws_zone_lookup_source : str
        Path to local CSV file or URL for NWS zone to county FIPS conversion.
        Examples:
        - 'C:/data/NWS_Zone_to_County_FIPS.csv'
        - 'https://raw.githubusercontent.com/.../NWS_Zone_to_County_FIPS.csv'
    county_shapefile_path : str
        Path to local SHP file or URL for US Census Bureau county location standardization.
        - 'C:/data/cb_2024_us_county_500k.csv'
        - 'https://raw.githubusercontent.com/.../cb_2024_us_county_500k.csv'
    inflation_target_year : int, optional
        Year to normalize damage values to (default: 2024)
    
    Returns
    -------
    tuple of pd.DataFrame
        (df_full, df_subset, removed_unconverted_location_df)
        where df_full is 1950-2024 data, df_subset is 1996-2024 data, 
        and removed_unconverted_location_df is removed entries with poor location information
    
    Examples
    --------
    >>> # Using local files
    >>> df_full, df_1996, removed_unconverted_location_df = clean_ncei_storm_database(
    ...     input_dir='C:/data/input',
    ...     output_dir='C:/data/output',
    ...     cpi_lookup_source='C:/data/US_BLS_CPI_Inflation_1950-2024.txt',
    ...     nws_zone_lookup_source='C:/data/NWS_Zone_to_County_FIPS.csv',
    ...     county_shapefile_path='C:/data/cb_2024_us_county_500k.shp',
    ...     inflation_target_year=2024
    ...     remove_unconverted_bol=True,
    ... )
    
    >>> # Using remote URLs
    >>> df_full, df_1996, removed_unconverted_location_df = clean_ncei_storm_database(
    ...     input_dir='C:/data/input',
    ...     output_dir='C:/data/output',
    ...     cpi_lookup_source='https://raw.githubusercontent.com/jagreen1/NCEI_Storm_Multihazard_Eventset/main/US_BLS_CPI_Inflation_1950-2024.txt',
    ...     nws_zone_lookup_source='https://raw.githubusercontent.com/jagreen1/NCEI_Storm_Multihazard_Eventset/main/NWS_Zone_to_County_FIPS.csv',
    ...     county_shapefile_path=r'https://raw.githubusercontent.com/jagreen1/MultiHazard_NCEI_Storm_Eventset_Tools/refs/heads/main/CONUS_cb_2018_us_county_500k_WGS84.zip',
    ...     inflation_target_year=2024,
    ...     remove_unconverted_bol=True,
    ... )
    """
    
    print(f"Starting NCEI Storm Database cleaning pipeline at {datetime.now()}")
    
    # Create directories if needed
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load lookup reference data from file or URL
    print("Loading lookup tables...")
    print(f"  Loading CPI inflation data from: {cpi_lookup_source}")
    cpi_df = load_lookup_data(cpi_lookup_source, delimiter='\t')
    cpi_lookup = cpi_df.set_index('Year')['Annual'].to_dict()
    
    print(f"  Loading NWS zone to county FIPS mapping from: {nws_zone_lookup_source}")
    nws_to_fips_df = load_lookup_data(nws_zone_lookup_source, delimiter=',')

    # Load county geometry reference data from file or URL
    print(f" Load county geometry shapefile reference data from: {county_shapefile_path}")
    county_gdf = prepare_county_shapefiles(county_shapefile_path)

    # Load and process main dataset
    print("Loading storm event data...")
    df = load_storm_data(input_dir)
    print(f"Loaded {len(df)} initial records")
    
    # Data cleaning pipeline
    print("Filtering required fields...")
    df = filter_required_fields(df)

    print("Standardizing location fields...")
    df,removed_unconverted_location_df = standardize_location_fields(df,nws_to_fips_df,county_gdf,remove_unconverted=remove_unconverted_bol)                                
    df = df.drop_duplicates()
    
    print("Standardizing source field...")
    df = standardize_source_field(df)
    
    print("Standardizing event types...")
    df = standardize_event_types(df)
    
    print("Standardizing timezones...")
    df = standardize_timezones(df)
    
    # Filter events with unknown timezone
    unknown_tz = df[df["CZ_TIMEZONE"] == "UNK"].copy()
    df = df[df["CZ_TIMEZONE"] != "UNK"]
    print(f"Excluded {len(unknown_tz)} events with unknown timezone")
    
    # Create and convert datetime fields
    print("Processing datetime fields...")
    legacy_cols = ["BEGIN_YEARMONTH", "BEGIN_DAY", "BEGIN_TIME", "BEGIN_DATE_TIME",
                   "END_YEARMONTH", "END_DAY", "END_TIME", "END_DATE_TIME", "MONTH_NAME", "YEAR"]
    
    df["BEGIN_DATETIME"] = create_datetime_from_components(df, "BEGIN_")
    df["END_DATETIME"] = create_datetime_from_components(df, "END_")
    df = df.drop(columns=legacy_cols, errors='ignore')
    
    df["start_year"] = df["BEGIN_DATETIME"].dt.year
    df["end_year"] = df["END_DATETIME"].dt.year
    
    df['BEGIN_DATETIME_UTC'] = convert_to_utc(df, 'BEGIN_DATETIME', 'CZ_TIMEZONE')
    df['END_DATETIME_UTC'] = convert_to_utc(df, 'END_DATETIME', 'CZ_TIMEZONE')
    
    # Process damage values
    print("Processing damage values...")
    df.DAMAGE_PROPERTY = parse_damage_value(df.DAMAGE_PROPERTY)
    df.DAMAGE_CROPS = parse_damage_value(df.DAMAGE_CROPS)
    
    print("Cleaning impact fields...")
    df = clean_impact_values(df)
    
    # Apply inflation adjustment
    print(f"Adjusting damages to {inflation_target_year} dollars...")
    df = apply_inflation_adjustment(df, cpi_lookup, inflation_target_year)
    
    # Compute aggregate fields
    df = compute_aggregate_impacts(df)
    
    # Compute and display data quality metrics
    compute_location_completeness(df)
    
    # Finalize dataset
    df = df.reindex(columns=OUTPUT_COLUMNS)
    df = df.sort_values(["BEGIN_DATETIME_UTC", "CZ_FIPS"], ascending=[True, True])
    df = df.drop_duplicates()

    
    # Save removed dataset
    print(f"\nSaving removed dataset (1950-2024)...")
    output_full = os.path.join(output_dir, "NCEI_Storm_Database_Cleaned_Details_1950-2024_v3_removed_events.parquet")
    removed_unconverted_location_df.to_parquet(output_full, compression="gzip")
    print(f"Saved to {output_full}")
    
    # Save full dataset (1950-2024)
    print(f"\nSaving full dataset (1950-2024)...")
    output_full = os.path.join(output_dir, "NCEI_Storm_Database_Cleaned_Details_1950-2024_v3.parquet")
    df.to_parquet(output_full, compression="gzip")
    print(f"Saved to {output_full}")
    
    # Save subset (1996-2024)
    print("Saving subset dataset (1996-2024)...")
    df_subset = df[df["BEGIN_DATETIME_UTC"] >= pd.Timestamp("1996-01-01 00:00:00", tz="UTC")]
    df_subset = df_subset.sort_values(["BEGIN_DATETIME_UTC", "CZ_FIPS"], ascending=[True, True])
    df_subset = df_subset.drop_duplicates()
    
    output_subset = os.path.join(output_dir, "NCEI_Storm_Database_Cleaned_Details_1996-2024_v3.parquet")
    df_subset.to_parquet(output_subset, compression="gzip")
    print(f"Saved to {output_subset}")
    
    print(f"\nSuccessfully completed NCEI Storm Database cleaning at {datetime.now()}")
    return df, df_subset,removed_unconverted_location_df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # User-defined directories and data sources
    INPUT_DIR = r'C:\path_to_input_dir'  # Replace with actual path
    OUTPUT_DIR = r'C:\path_to_output_dir'  # Replace with actual path

    # Lookup table sources (filepath or URL) - REQUIRED
    CPI_LOOKUP_SOURCE = r'C:\path_to_US_BLS_CPI_Inflation_1950-2024.txt'  # Replace with actual path or URL
    NWS_ZONE_LOOKUP_SOURCE = r'C:\path_to_NWS_Zone_to_County_FIPS.csv'  # Replace with actual path or URL
    
    CPI_LOOKUP_SOURCE = r'https://raw.githubusercontent.com/jagreen1/MultiHazard_NCEI_Storm_Eventset_Tools/refs/heads/main/US_BLS_CPI_Inflation_1950-2024.txt'  # Replace with actual path or URL
    NWS_ZONE_LOOKUP_SOURCE = r'https://raw.githubusercontent.com/jagreen1/MultiHazard_NCEI_Storm_Eventset_Tools/refs/heads/main/NWS_Zone_to_County_FIPS_bp18mr25.dbx.txt.csv'  # Replace with actual path or URL
    US_COUNTY_SHAPEFILE_PATH = r'https://raw.githubusercontent.com/jagreen1/MultiHazard_NCEI_Storm_Eventset_Tools/refs/heads/main/cb_2024_us_county_500k.zip'  # Replace with actual path or URL

    # Year for infilation lookup table. Will require the user to download new US BLS inflation data if interested in years 2025+.    
    INFLATION_YEAR = 2024
    
    
    #STEP 1 (Optional): Download NCEI storm data
    #Uncomment one of the following lines to download data before processing
    #download_ncei_storm_data(INPUT_DIR, method='ftp')   # Download via FTP
    #download_ncei_storm_data(INPUT_DIR, method='http')  # Download via HTTP
    
    #STEP 2: Clean and process the data
    df_full, df_1996, removed_unconverted_location_df = clean_ncei_storm_database(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        cpi_lookup_source=CPI_LOOKUP_SOURCE,
        nws_zone_lookup_source=NWS_ZONE_LOOKUP_SOURCE,
        county_shapefile_path=US_COUNTY_SHAPEFILE_PATH,
        inflation_target_year=INFLATION_YEAR,
        remove_unconverted_bol=False,
    )
