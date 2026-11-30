import io
import os
import re
import glob
import time
import traceback
import gc
import threading
import base64
import requests
from datetime import datetime, timedelta, timezone

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.cm
from matplotlib.figure import Figure
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
import cartopy.io.shapereader as shpreader
from shapely.geometry import box as shapely_box
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
import scipy.ndimage as ndimage
from scipy.spatial import cKDTree

# --- PAGE CONFIG ---
st.set_page_config(page_title="SPC Mesoanalysis", page_icon="🌪️", layout="wide")
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("🌪️ SPC Mesoanalysis Dashboard")

# --- COLOR GRADIENTS ---
_lr_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lr_grad', ['orange', 'darkred'])(np.linspace(0, 1, 10))]
_lcl_green_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lcl_green', ['darkgreen', 'lightgreen'])(np.linspace(0, 1, 4))]
_ship_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'ship_grad', ['red', '#b19cd9'])(np.linspace(0, 1, 9))]
_lhp_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lhp_grad', ['#ffdd00', '#ff0000'])(np.linspace(0, 1, 8))]
_sars_base_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'sars_base', ['#7b68ee', '#ff00ff'])(np.linspace(0, 1, 6))]
_ehi_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'ehi_grad', ['#00cc00', '#995511', '#e60000'])(np.linspace(0, 1, 10))]

PROJECTION = ccrs.LambertConformal(
    central_longitude=-95.0,
    central_latitude=25.0,
    standard_parallels=(25.0, 25.0)
)


# Sharper maps on high-DPI (Retina / 4K) screens; the browser scales them down to fit.
# Lower to 115 if pages load slowly on poor connections.
RENDER_DPI = 150
LOG_TIMINGS = True   # per-map timing lines in the app log (Manage app > logs)

# Map line styling (SPC look). Tweak here to change every map at once.
STATE_LINE_COLOR = '#a4a2a4'   # SPC's state-line gray
STATE_LINE_WIDTH = 0.9
CWA_LINE_COLOR = '#fc0204'     # SPC's red CWA outlines
CWA_LINE_WIDTH = 0.45
ISOBAR_WIDTH = 1.4             # MSLP isobars on every map (was 1.8-2.0)
HEIGHT_LINE_WIDTH = 0.9        # upper-air height lines (was 1.5, then 1.2)
BARB_LENGTH = 5.0              # wind barb size on CWA views
BARB_LENGTH_CONUS = 4.0        # smaller barbs on Full CONUS
CONTOUR_LABEL_SIZE = 5.5       # numbers on contour lines, every map (was 7.5-9)
ISOBAR_LABEL_SIZE = 6.0        # isobar and height-line numbers, a step larger (was 9)

# Layering, top to bottom: isobars/heights > everything plotted > red CWA outlines > gray state lines.
# (Swap the two base-map numbers to put state lines over the CWA outlines instead.)
ISOBAR_ZORDER = 5.0
CWA_ZORDER = 1.3
STATE_ZORDER = 1.2
COUNTY_ZORDER = 1.1
COUNTY_LINE_COLOR = '#cccacc'  # a shade lighter than the state gray
COUNTY_LINE_WIDTH = 0.25       # thinner than the CWA outlines
OCEAN_COLOR = 'white'          # SPC leaves water white


# --- NOMADS: ONE SHARED RUN LIST + ONE-TIME FILE DOWNLOADS ---
# SPEEDUP: previously every slider position scraped NOMADS separately (its own 5-minute cache per
# offset) and then downloaded its file while you waited. Now one cached directory listing serves
# every offset, each file is downloaded exactly once, and older hours are prefetched in the
# background so the slider is ready before you touch it.
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/spc_post/prod"
MAX_PAST_HOURS = 3   # [STREAMLIT-LIMIT] was 6; fewer files on disk and in memory

# --- [STREAMLIT-LIMIT] Community Cloud workarounds for the HRRR forecast builder (see HOSTING_NOTES.md) ---
# Sustained CPU use gets the app throttled, so background work is kept slow and polite.
FC_PREBUILD_EFF_CONUS = False   # True on a real host: pre-compute CONUS effective-layer fields each run
FC_DECODE_THREADS = 3           # 6-8 on a real host
FC_PREBUILD_PAUSE_S = 45        # pause between background builds; 0 on a real host
BACKGROUND_NICE = 19            # background threads at lowest CPU priority, so user maps go first


def _lower_thread_priority():
    """Linux: lower this thread's CPU priority (threads it starts inherit it)."""
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), BACKGROUND_NICE)
    except Exception:
        pass


def _nomads_session():
    s = requests.Session()
    s.headers.update({
        'User-Agent': 'Python/MesoViewer-Web',
        'Cache-Control': 'no-cache, no-store, must-revalidate',
        'Pragma': 'no-cache'
    })
    return s


@st.cache_resource(show_spinner=False)
def _shared_state():
    """Process-wide state that survives Streamlit reruns (module globals do not)."""
    return {'lock': threading.Lock(), 'file_locks': {}, 'prefetched': set(),
            'compute_lock': threading.Lock(),
            'render_slots': threading.BoundedSemaphore(MAX_CONCURRENT_RENDERS),
            'user_renders': 0,
            'fc_build_lock': threading.Lock(),   # one HRRR forecast build at a time, app-wide
            'grib_lock': threading.Lock()}       # one GRIB decode at a time (downloads stay parallel)


@st.cache_data(ttl=300, show_spinner=False)
def list_available_runs():
    """Newest-first list of (date_str, filename, cycle_hour, ana_type) for the last 2 UTC days.
    Prefers 'final' over earlier analyses for the same hour."""
    now = datetime.now(timezone.utc)
    checked_epoch_ms = int(now.timestamp() * 1000)
    checked_utc_str = now.strftime("%H:%M:%S UTC")
    session = _nomads_session()
    runs = []
    for day_offset in range(2):
        date_str = (now - timedelta(days=day_offset)).strftime("%Y%m%d")
        try:
            resp = session.get(f"{NOMADS_BASE}/spc_post.{date_str}/sfcoa-hrrr/?cb={time.time_ns()}", timeout=10)
            if resp.status_code != 200:
                continue
            # 'firstguess' per the SPC_POST v3 notice; 'prel' kept in case it is still used
            matches = re.findall(
                r'href="(spc_post\.t(\d{2})z\.sfcoa_hrrr\.(final|prel|firstguess)\.nc)"', resp.text)
            by_hour = {}
            for fname, cyc, atype in matches:
                prio = 1 if atype == 'final' else 0
                if cyc not in by_hour or prio > by_hour[cyc][0]:
                    by_hour[cyc] = (prio, fname, atype)
            for cyc, (prio, fname, atype) in by_hour.items():
                runs.append(((int(date_str), int(cyc)), date_str, fname, cyc, atype))
        except Exception:
            continue
    if not runs:
        raise RuntimeError("No SFCOA-HRRR NetCDF files found on NOMADS.")
    runs.sort(key=lambda r: r[0], reverse=True)
    return [r[1:] for r in runs], checked_epoch_ms, checked_utc_str


def fetch_run_file(date_str, fname):
    """Download one run exactly once. Writes to a .part file and renames when complete, so a
    half-downloaded file is never opened (important now that downloads also happen in the background)."""
    local_path = f"{date_str}_{fname}"
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(local_path, threading.Lock())
    with flock:
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            return local_path
        tmp_path = local_path + ".part"
        with _nomads_session().get(f"{NOMADS_BASE}/spc_post.{date_str}/sfcoa-hrrr/{fname}", stream=True, timeout=60) as dl:
            dl.raise_for_status()
            with open(tmp_path, 'wb') as f:
                for chunk in dl.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, local_path)

        # Keep the newest 7 runs on disk: latest + 3 past hours, plus 2 more so the 2-hr pressure
        # change can be drawn for the oldest slider hour
        cached = sorted(glob.glob("*_spc_post.t*z.sfcoa_hrrr.*.nc"), key=os.path.getmtime, reverse=True)
        for old_f in cached[7:]:   # [STREAMLIT-LIMIT] disk: keep 7 SFCOA files
            try:
                os.remove(old_f)
            except OSError:
                pass
    return local_path


def download_sfcoa(hour_offset=0):
    """Same return values as before: (local_path, note, checked_epoch_ms, checked_utc_str).
    hour_offset 0 = latest, -1..-6 = previous hourly analyses."""
    runs, checked_epoch_ms, checked_utc_str = list_available_runs()
    note = None
    idx = min(abs(min(hour_offset, 0)), len(runs) - 1)
    if abs(hour_offset) > idx:
        note = f"Requested {hour_offset:+d}h; showing the oldest cycle available on NOMADS."
    date_str, fname, _, _ = runs[idx]
    return fetch_run_file(date_str, fname), note, checked_epoch_ms, checked_utc_str


def file_hours_before(file_path, hours):
    """Local path of the analysis `hours` before file_path's hour (downloads it if needed), else None."""
    try:
        runs, _, _ = list_available_runs()
    except Exception:
        return None
    base = os.path.basename(file_path)
    when = {}
    for date_str, fname, cyc, _ in runs:
        when[f"{date_str}_{fname}"] = (datetime.strptime(date_str + cyc, "%Y%m%d%H"), date_str, fname)
    if base not in when:
        return None
    target = when[base][0] - timedelta(hours=hours)
    for t, date_str, fname in when.values():
        if t == target:
            try:
                return fetch_run_file(date_str, fname)
            except Exception:
                return None
    return None


# =====================================================================================
# HRRR FORECAST HOURS (+1..+3h) - PILOT
# SFCOA has no forecast files, so forward hours use the raw HRRR forecast. Only the fields the pilot
# maps need are downloaded (byte ranges from the GRIB .idx file), converted once into a small NetCDF
# with the same variable names as the SFCOA files, and then drawn by the normal map code.
# =====================================================================================
MAX_FWD_HOURS = 3
HRRR_URLS = [   # AWS first (no rate limits), NOMADS as backup
    "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t{h:02d}z.wrf{kind}f{f:02d}.grib2",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/hrrr.{d}/conus/hrrr.t{h:02d}z.wrf{kind}f{f:02d}.grib2",
]
# All maps work on forecast hours; these get a note in the title
FORECAST_NOTES = {
    '100mb Mixed-Layer CAPE & CIN': ' [HRRR 90mb mixed layer]',
}
FORECAST_PARAMS = None   # None = every map
# SFCOA variable name -> HRRR "VAR:level" in the sfc file
HRRR_SFC_FIELDS = {
    'tmpk_2m': 'TMP:2 m above ground', 'dwpk_2m': 'DPT:2 m above ground',
    'uwin_10m': 'UGRD:10 m above ground', 'vwin_10m': 'VGRD:10 m above ground',
    'pres_msl': 'MSLMA:mean sea level', 'pres_sfc': 'PRES:surface', 'hght_sfc': 'HGT:surface',
    'sb_cape': 'CAPE:surface', 'sb_cinh': 'CIN:surface',
    'ml_cape': 'CAPE:90-0 mb above ground', 'ml_cinh': 'CIN:90-0 mb above ground',
    'mu_cape': 'CAPE:255-0 mb above ground', 'mu_cinh': 'CIN:255-0 mb above ground',
    'srh_0_1km': 'HLCY:1000-0 m above ground', 'srh_0_3km': 'HLCY:3000-0 m above ground',
    'shear_0_1km_u': 'VUCSH:0-1000 m above ground', 'shear_0_1km_v': 'VVCSH:0-1000 m above ground',
    'shear_0_6km_u': 'VUCSH:0-6000 m above ground', 'shear_0_6km_v': 'VVCSH:0-6000 m above ground',
    'supercell_right_mover_u': 'USTM:0-6000 m above ground', 'supercell_right_mover_v': 'VSTM:0-6000 m above ground',
    'pwat': 'PWAT:entire atmosphere (considered as a single layer)',
}
HRRR_PRS_LEVELS = list(range(1000, 499, -25)) + [450, 400, 350, 300, 250, 200, 150, 100]
HRRR_PRS_FIELDS = {'hght': 'HGT', 'tmpk': 'TMP', 'uwin': 'UGRD', 'vwin': 'VGRD', 'mixr': 'SPFH'}
# 3D fields are stored as 16-bit integers (scale, offset): ~4x smaller on disk, plenty of precision
_PACK = {'tmpk': (0.01, 250.0), 'hght': (0.5, 8000.0), 'uwin': (0.01, 0.0), 'vwin': (0.01, 0.0),
         'mixr': (1e-6, 0.0325)}
_UNITS = {'tmpk': 'K', 'hght': 'm', 'uwin': 'm/s', 'vwin': 'm/s', 'mixr': 'kg/kg'}
# (u, v) pairs to turn from HRRR grid-relative into earth-relative
HRRR_UV_PAIRS = [('uwin_10m', 'vwin_10m'), ('shear_0_1km_u', 'shear_0_1km_v'), ('shear_0_6km_u', 'shear_0_6km_v'),
                 ('supercell_right_mover_u', 'supercell_right_mover_v')]
FC_CHEAP_NAMES = ['shear_0_3km_u', 'shear_0_3km_v', 'shear_0_8km_u', 'shear_0_8km_v', 'lapse_rate_0_3km',
                  'lapse_rate_700_500hPa', 'supercell_left_mover_u', 'supercell_left_mover_v', 'srh_0_500m',
                  'ml_lcl_hght_agl', 'sb_lcl_hght_agl']
FC_EFF_NAMES = ['eil_bottom_hght_agl', 'eil_top_hght_agl', 'srh_eff', 'srh_eff_left',
                'effective_shear_u', 'effective_shear_v']


# ---- HRRR forecast: derived sounding fields (pure numpy; columns along axis 1) ----
_RD, _CPD, _LV, _EPS, _G0 = 287.058, 1005.7, 2.501e6, 0.62198, 9.80665
_KAPPA = _RD / _CPD


def _es_hpa(t_k):
    return 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def _td_from_q(p_hpa, q):
    e = np.maximum(p_hpa * q / (_EPS + q), 1e-5)
    ln_e = np.log(e / 6.112)
    return 243.5 * ln_e / (17.67 - ln_e) + 273.15


def _lcl_t(t_k, td_k):
    """Bolton (1980) LCL temperature."""
    return 1.0 / (1.0 / np.maximum(td_k - 56.0, 1.0) + np.log(np.maximum(t_k / td_k, 1.0)) / 800.0) + 56.0


class _Column:
    """Sounding columns (bottom-up pressure levels plus the surface) with interpolation helpers."""

    def __init__(self, p_1d, T, q, Z, U, V, psfc, T2, q2, zsfc, u10, v10):
        order = np.argsort(-p_1d)
        self.p = p_1d[order]
        self.T, self.q, self.Z, self.U, self.V = T[order], q[order], Z[order], U[order], V[order]
        self.psfc, self.T2, self.q2, self.zsfc, self.u10, self.v10 = psfc, T2, q2, zsfc, u10, v10
        self.above = (self.p[:, None] < psfc[None, :] - 0.5) & (self.Z > zsfc[None, :] + 1.0)
        self.zagl = self.Z - zsfc[None, :]
        self.Tv = self.T * (1.0 + 0.608 * self.q)
        self.Tv2 = T2 * (1.0 + 0.608 * q2)
        self.n = psfc.shape[0]

    def at_height(self, h, fields_lev, fields_sfc):
        """Linear-in-height values at h m AGL (h: scalar or per-column). Below the lowest point -> surface."""
        h = np.broadcast_to(np.asarray(h, dtype=np.float64), (self.n,))
        out = [np.full(self.n, np.nan) for _ in fields_lev]
        z_prev = np.zeros(self.n)
        prev = [np.asarray(s, dtype=np.float64).copy() for s in fields_sfc]
        done = h <= 0.0
        for k, o in enumerate(out):
            o[done] = prev[k][done]
        for lev in range(self.p.shape[0]):
            ok = self.above[lev]
            z_k = self.zagl[lev]
            hit = ok & ~done & (h <= z_k)
            if hit.any():
                w = np.clip((h - z_prev) / np.maximum(z_k - z_prev, 1e-3), 0.0, 1.0)
                for k, f in enumerate(fields_lev):
                    out[k] = np.where(hit, prev[k] + w * (f[lev] - prev[k]), out[k])
                done |= hit
            z_prev = np.where(ok, z_k, z_prev)
            for k, f in enumerate(fields_lev):
                prev[k] = np.where(ok, f[lev], prev[k])
        for k in range(len(out)):   # above the top: top value
            out[k] = np.where(done, out[k], prev[k])
        return out

    def wind_at(self, h):
        return self.at_height(h, [self.U, self.V], [self.u10, self.v10])

    def srh(self, zb, zt, cx, cy):
        """Storm-relative helicity between zb and zt m AGL (per-column arrays allowed)."""
        zb = np.broadcast_to(np.asarray(zb, dtype=np.float64), (self.n,))
        zt = np.broadcast_to(np.asarray(zt, dtype=np.float64), (self.n,))
        ub, vb = self.wind_at(zb)
        ut, vt = self.wind_at(zt)
        total = np.zeros(self.n)
        pu, pv = ub, vb
        for lev in range(self.p.shape[0]):
            inside = self.above[lev] & (self.zagl[lev] > zb) & (self.zagl[lev] < zt)
            if not inside.any():
                continue
            u, v = self.U[lev], self.V[lev]
            term = (u - cx) * (pv - cy) - (pu - cx) * (v - cy)
            total += np.where(inside, term, 0.0)
            pu, pv = np.where(inside, u, pu), np.where(inside, v, pv)
        total += (ut - cx) * (pv - cy) - (pu - cx) * (vt - cy)
        return total

    def env_at_p(self, p_m, levs, sfc):
        """Values interpolated in ln(p) at pressures p_m (per column)."""
        p = self.p
        i_hi = np.clip(np.searchsorted(-p, -p_m), 0, p.shape[0] - 1)
        i_lo = np.maximum(i_hi - 1, 0)
        cols = np.arange(self.n)
        use_sfc = (i_hi == 0) | (p[i_lo] >= self.psfc)
        p_lo = np.where(use_sfc, self.psfc, p[i_lo])
        p_hi = p[i_hi]
        w = np.clip((np.log(p_m) - np.log(p_lo)) / np.minimum(np.log(p_hi) - np.log(p_lo), -1e-6), 0.0, 1.0)
        out = []
        for f, s in zip(levs, sfc):
            lo = np.where(use_sfc, s, f[i_lo, cols])
            out.append(lo + w * (f[i_hi, cols] - lo))
        return out

    def parcel(self, p0, T0, q0, active, p_top=150.0, n_steps=40, return_lfc=False):
        """CAPE, CIN (<=0) and EL height AGL (and LFC height AGL if return_lfc) for parcels from
        (p0, T0, q0); only 'active' columns."""
        idx = np.nonzero(active)[0]
        cape = np.zeros(self.n); cin = np.zeros(self.n); el = np.full(self.n, np.nan)
        lfc = np.full(self.n, np.nan)
        if idx.size == 0:
            return (cape, cin, el, lfc) if return_lfc else (cape, cin, el)
        sub = _Column.__new__(_Column)
        sub.p = self.p
        for a in ('T', 'q', 'Z', 'U', 'V', 'Tv', 'above', 'zagl'):
            setattr(sub, a, getattr(self, a)[:, idx])
        for a in ('psfc', 'T2', 'q2', 'zsfc', 'u10', 'v10', 'Tv2'):
            setattr(sub, a, getattr(self, a)[idx])
        sub.n = idx.size
        p0, T0, q0 = p0[idx], T0[idx], q0[idx]
        theta0 = T0 * (1000.0 / p0) ** _KAPPA
        t_lcl = _lcl_t(T0, np.minimum(_td_from_q(p0, q0), T0))
        p_lcl = p0 * (t_lcl / T0) ** (1.0 / _KAPPA)
        lnp0, lnpt = np.log(p0), np.log(np.minimum(p_top, p0 - 1.0))
        dl = (lnpt - lnp0) / n_steps

        def moist_step(t, p, dlnp):
            def gam(tt, pp):
                qs = _EPS * _es_hpa(tt) / np.maximum(pp - _es_hpa(tt), 1.0)
                return (_RD * tt + _LV * qs) / (_CPD + (_LV ** 2 * qs * _EPS) / (_RD * tt ** 2))
            g1 = gam(t, p)
            t_mid = t + 0.5 * g1 * dlnp
            return t + gam(t_mid, p * np.exp(0.5 * dlnp)) * dlnp

        tp_a = T0.copy()
        found = np.zeros(sub.n, bool)
        c_cape = np.zeros(sub.n); c_cin = np.zeros(sub.n); c_el = np.full(sub.n, np.nan)
        c_lfc = np.full(sub.n, np.nan)
        zero = np.zeros(sub.n)
        for s in range(n_steps):
            lpa, lpb = lnp0 + s * dl, lnp0 + (s + 1) * dl
            pa, pb = np.exp(lpa), np.exp(lpb)
            dry_b = theta0 * (pb / 1000.0) ** _KAPPA
            cross = (pa > p_lcl) & (pb <= p_lcl)
            p_start = np.where(cross, p_lcl, pa)
            t_start = np.where(cross, t_lcl, tp_a)
            moist_b = moist_step(t_start, p_start, lpb - np.log(p_start))
            tp_b = np.where(pb > p_lcl, dry_b, moist_b)
            p_m = np.exp(0.5 * (lpa + lpb))
            tp_m = 0.5 * (tp_a + tp_b)
            sat = p_m <= p_lcl
            qp = np.where(sat, _EPS * _es_hpa(tp_m) / np.maximum(p_m - _es_hpa(tp_m), 1.0), q0)
            tvp = tp_m * (1.0 + 0.608 * qp)
            tve, z_m = sub.env_at_p(p_m, [sub.Tv, sub.zagl], [sub.Tv2, zero])
            de = _RD * (tvp - tve) * (-dl)            # J/kg for this step
            new_lfc = (~found) & (de > 0) & sat
            c_lfc = np.where(new_lfc, z_m, c_lfc)
            found |= new_lfc
            c_cin += np.where(~found, np.minimum(de, 0.0), 0.0)
            c_cape += np.where(found, np.maximum(de, 0.0), 0.0)
            c_el = np.where(found & (de > 0), z_m, c_el)
            tp_a = tp_b
        c_cin = np.where(found, c_cin, -9999.0)
        cape[idx], cin[idx], el[idx], lfc[idx] = c_cape, c_cin, c_el, c_lfc
        return (cape, cin, el, lfc) if return_lfc else (cape, cin, el)


def fc_derived_core(p_1d, T, q, Z, U, V, psfc, T2, Td2, zsfc, u10, v10, ustm, vstm, mucape, mucin,
                    parts='all', left_mover=None):
    """2D fields HRRR does not output. parts: 'cheap' (shear, lapse rates, LCLs, left mover, 0-500m SRH),
    'eff' (effective inflow layer, effective SRH and shear; the expensive part), or 'all'."""
    q2 = _EPS * _es_hpa(Td2) / np.maximum(psfc - _es_hpa(Td2), 1.0)
    col = _Column(p_1d, T, q, Z, U, V, psfc, T2, q2, zsfc, u10, v10)
    out = {}
    if parts == 'eff':
        lmu, lmv = left_mover
        return _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, lmu, lmv, mucape, mucin)
    # shear and lapse rates
    for name, h in (('0_3km', 3000.0), ('0_8km', 8000.0)):
        u, v = col.wind_at(h)
        out[f'shear_{name}_u'], out[f'shear_{name}_v'] = u - u10, v - v10
    (t3,) = col.at_height(3000.0, [col.T], [T2])
    out['lapse_rate_0_3km'] = (T2 - t3) / 3.0
    k7, k5 = int(np.argmin(np.abs(col.p - 700))), int(np.argmin(np.abs(col.p - 500)))
    out['lapse_rate_700_500hPa'] = (col.T[k7] - col.T[k5]) / np.maximum((col.Z[k5] - col.Z[k7]) / 1000.0, 0.1)
    # Bunkers left mover from the 0-6 km mean wind (left = 2 x mean - right)
    us, vs = zip(*[col.wind_at(h) for h in np.arange(0.0, 6001.0, 500.0)])
    um, vm = np.mean(us, axis=0), np.mean(vs, axis=0)
    out['supercell_left_mover_u'], out['supercell_left_mover_v'] = 2 * um - ustm, 2 * vm - vstm
    out['srh_0_500m'] = col.srh(0.0, 500.0, ustm, vstm)
    # 100 mb mixed-layer LCL height
    th2 = T2 * (1000.0 / psfc) ** _KAPPA
    in_ml = col.above & (col.p[:, None] >= psfc[None, :] - 100.0)
    cnt = in_ml.sum(axis=0) + 1.0
    th_ml = (th2 + np.where(in_ml, col.T * (1000.0 / col.p[:, None]) ** _KAPPA, 0).sum(axis=0)) / cnt
    q_ml = (q2 + np.where(in_ml, col.q, 0).sum(axis=0)) / cnt
    t_ml = th_ml * (psfc / 1000.0) ** _KAPPA
    out['ml_lcl_hght_agl'] = (_CPD / _G0) * (t_ml - _lcl_t(t_ml, np.minimum(_td_from_q(psfc, q_ml), t_ml)))
    out['sb_lcl_hght_agl'] = (_CPD / _G0) * (T2 - _lcl_t(T2, np.minimum(Td2, T2)))
    if parts == 'cheap':
        return out
    return _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, out['supercell_left_mover_u'],
                        out['supercell_left_mover_v'], mucape, mucin)


def _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, lmu, lmv, mucape, mucin):
    # effective inflow layer (Thompson et al. 2007): lowest contiguous parcels with CAPE>=100, CIN>=-250
    active = (mucape >= 100.0) & (mucin >= -250.0)
    base = np.full(col.n, np.nan); top = np.full(col.n, np.nan)
    ended = np.zeros(col.n, bool)
    cands = [(psfc, T2, q2, np.zeros(col.n), np.ones(col.n, bool))]
    for lev in range(col.p.shape[0]):
        ok = col.above[lev] & (col.p[lev] >= psfc - 300.0)
        if ok.any():
            cands.append((np.full(col.n, col.p[lev]), col.T[lev], col.q[lev], col.zagl[lev], ok))
    for p0, T0, q0, z0, ok in cands:
        run = active & ok & ~ended          # columns whose layer already ended stop here
        if not run.any():
            continue
        # only the CAPE>=100 / CIN>=-250 test matters here, so lift to 300 hPa (stopping early can only undercount CAPE)
        cape, cin, _ = col.parcel(np.where(run, p0, 1000.0), T0, q0, run, p_top=300.0, n_steps=24)
        passed = run & (cape >= 100.0) & (cin >= -250.0)
        new = passed & np.isnan(base)
        base = np.where(new, z0, base)
        top = np.where(passed, z0, top)
        ended |= run & ~passed & ~np.isnan(base)
    # most-unstable parcel = highest theta-e in the lowest 300 hPa; lifted once for its EL height
    def _thetae(p0, T0, q0):
        tl = _lcl_t(T0, np.minimum(_td_from_q(p0, q0), T0))
        return T0 * (1000.0 / p0) ** (0.2854 * (1 - 0.28 * q0)) * np.exp(q0 * (1 + 0.81 * q0) * (3376.0 / tl - 2.54))
    best = np.full(col.n, -1.0); mp, mt, mq = psfc.copy(), T2.copy(), q2.copy()
    for p0, T0, q0, z0, ok in cands:
        te = np.where(ok, _thetae(p0, T0, q0), -1.0)
        better = te > best
        best = np.where(better, te, best)
        mp, mt, mq = np.where(better, p0, mp), np.where(better, T0, mt), np.where(better, q0, mq)
    has_layer = ~np.isnan(base)
    _, _, mu_el, mu_lfc = col.parcel(mp, mt, mq, active & has_layer, return_lfc=True)
    out['mu_el_hght_agl'], out['mu_lfc_hght_agl'] = mu_el, mu_lfc
    has = ~np.isnan(base)
    out['eil_bottom_hght_agl'] = base
    out['eil_top_hght_agl'] = top
    srh_r = col.srh(np.where(has, base, 0.0), np.where(has, top, 1.0), ustm, vstm)
    srh_l = col.srh(np.where(has, base, 0.0), np.where(has, top, 1.0), lmu, lmv)
    out['srh_eff'] = np.where(has, srh_r, 0.0)
    out['srh_eff_left'] = np.where(has, srh_l, 0.0)
    ub, vb = col.wind_at(np.where(has, base, 0.0))
    h_top = np.where(has & np.isfinite(mu_el), np.maximum(0.5 * mu_el, np.where(has, base, 0.0)), 0.0)
    ut, vt = col.wind_at(h_top)
    out['effective_shear_u'] = np.where(has, ut - ub, 0.0)
    out['effective_shear_v'] = np.where(has, vt - vb, 0.0)
    return out


def _fc_strip_inputs(ds, z_dim):
    p = ds[z_dim].values.astype(np.float64)
    p = p / 100.0 if p.max() > 2000 else p
    sp = [d for d in ds['tmpk'].dims if d != z_dim]

    def g3(n):
        a = ds[n].transpose(z_dim, *sp).values.astype(np.float64)
        return a.reshape(a.shape[0], -1)

    def g2(n):
        return ds[n].values.astype(np.float64).ravel()
    args = (p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), g2('pres_sfc') / 100.0,
            g2('tmpk_2m'), g2('dwpk_2m'), g2('hght_sfc'), g2('uwin_10m'), g2('vwin_10m'),
            g2('supercell_right_mover_u'), g2('supercell_right_mover_v'), g2('mu_cape'), g2('mu_cinh'))
    return args, g2, ds['tmpk_2m'].shape


def _fc_cheap_strip(ds, z_dim):
    """_in_strips worker: the inexpensive derived fields (built with the forecast file)."""
    args, _, shape = _fc_strip_inputs(ds, z_dim)
    out = fc_derived_core(*args, parts='cheap')
    return tuple(out[n].reshape(shape).astype(np.float32) for n in FC_CHEAP_NAMES)


def _fc_eff_strip(ds, z_dim):
    """_in_strips worker: effective inflow layer, effective SRH and shear (parcel lifting)."""
    args, g2, shape = _fc_strip_inputs(ds, z_dim)
    out = fc_derived_core(*args, parts='eff',
                          left_mover=(g2('supercell_left_mover_u'), g2('supercell_left_mover_v')))
    return tuple(out[n].reshape(shape).astype(np.float32) for n in FC_EFF_NAMES)


def _parse_idx(idx_text):
    """GRIB .idx -> list of (start_byte, end_byte_or_None, 'VAR:level', time_text)."""
    rows = []
    for line in idx_text.strip().splitlines():
        parts = line.split(':')
        if len(parts) < 6:
            continue
        try:
            rows.append([int(parts[1]), None, f"{parts[3]}:{parts[4]}", parts[5]])
        except ValueError:
            continue
    for i in range(len(rows) - 1):
        rows[i][1] = rows[i + 1][0] - 1
    return [tuple(r) for r in rows]


def _pick_ranges(rows, wanted):
    """For each wanted 'VAR:level', the byte range of the instantaneous field (skips max/min/ave/acc)."""
    out = {}
    for start, end, key, ttxt in rows:
        if key not in wanted:
            continue
        instant = not any(w in ttxt for w in ('max', 'min', 'ave', 'acc'))
        if key not in out or (instant and not out[key][2]):
            out[key] = (start, end, instant)
    return {k: (s, e) for k, (s, e, _) in out.items()}


@st.cache_data(ttl=300, show_spinner=False)
def _hrrr_idx(url):
    try:
        r = requests.get(url + '.idx', timeout=15)
        return r.text if r.status_code == 200 and ':' in r.text else None
    except Exception:
        return None


def _analysis_time():
    runs, _, _ = list_available_runs()
    date_str, _, cyc, _ = runs[0]
    return datetime.strptime(date_str + cyc, "%Y%m%d%H")


def find_hrrr_run(hour_offset):
    """Newest HRRR run with a forecast valid at (latest analysis + hour_offset).
    Returns (valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx) or None."""
    valid = _analysis_time() + timedelta(hours=hour_offset)
    for back in range(0, 4):
        run = _analysis_time() - timedelta(hours=back)
        fhr = int((valid - run).total_seconds() // 3600)
        if fhr < 1 or fhr > 18:
            continue
        for tmpl in HRRR_URLS:
            kw = dict(d=run.strftime('%Y%m%d'), h=run.hour, f=fhr)
            sfc_url, prs_url = tmpl.format(kind='sfc', **kw), tmpl.format(kind='prs', **kw)
            sfc_idx = _hrrr_idx(sfc_url)
            prs_idx = _hrrr_idx(prs_url) if sfc_idx else None
            if sfc_idx and prs_idx:
                return valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx
    return None


def _rotate_to_earth(u, v, lons, lov, latin1):
    """HRRR winds are relative to the Lambert grid; turn them to true east/north components."""
    n = np.sin(np.deg2rad(latin1))
    ang = np.deg2rad(n * (((lons - lov + 180.0) % 360.0) - 180.0))
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    return c * u + s * v, -s * u + c * v


def _decode_grib(msg, want_latlon=False):
    with _shared_state()['grib_lock']:
        return _decode_grib_unlocked(msg, want_latlon)


def _decode_grib_unlocked(msg, want_latlon=False):
    import eccodes   # imported here so the rest of the app still runs if it is missing
    gid = eccodes.codes_new_from_message(msg)
    try:
        ni, nj = eccodes.codes_get(gid, 'Ni'), eccodes.codes_get(gid, 'Nj')
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
        try:
            if eccodes.codes_get(gid, 'bitmapPresent'):
                vals[vals == np.float32(eccodes.codes_get(gid, 'missingValue'))] = np.nan
        except Exception:
            pass
        meta = {}
        for k in ('uvRelativeToGrid', 'LoVInDegrees', 'Latin1InDegrees'):
            try:
                meta[k] = eccodes.codes_get(gid, k)
            except Exception:
                pass
        if want_latlon:
            meta['lats'] = np.asarray(eccodes.codes_get_array(gid, 'latitudes')).reshape(nj, ni)
            lo = np.asarray(eccodes.codes_get_array(gid, 'longitudes')).reshape(nj, ni)
            meta['lons'] = np.where(lo > 180.0, lo - 360.0, lo)
        return vals.reshape(nj, ni), meta
    finally:
        eccodes.codes_release(gid)


def _ranges_for(idx_text, wanted, url):
    ranges = _pick_ranges(_parse_idx(idx_text), set(wanted))
    missing = [w for w in wanted if w not in ranges]
    if missing:
        print(f"[hrrr] not in {os.path.basename(url)}: {missing}", flush=True)
    return ranges


def _group_ranges(ranges, max_gap=300_000):
    """Merge byte ranges that sit next to each other in the file into one request each."""
    items = sorted(((s, e, k) for k, (s, e) in ranges.items()), key=lambda t: t[0])
    groups = []
    for s, e, k in items:
        if groups and groups[-1][1] is not None and s - groups[-1][1] - 1 <= max_gap:
            g = groups[-1]
            groups[-1] = (g[0], e, g[2] + [(k, s, e)])
        else:
            groups.append((s, e, [(k, s, e)]))
    return groups


def _fetch_group(session, url, group, want_latlon=False):
    """Download one merged range and decode every message in it (eccodes releases the GIL,
    so several of these run in parallel threads)."""
    g0, g1, members = group
    r = session.get(url, headers={'Range': f"bytes={g0}-{'' if g1 is None else g1}"}, timeout=120)
    r.raise_for_status()
    blob = r.content
    out = []
    for i, (k, s, e) in enumerate(members):
        msg = blob[s - g0: None if e is None else e - g0 + 1]
        arr, meta = _decode_grib(msg, want_latlon=want_latlon and i == 0)
        out.append((k, arr, meta))
    return out


def _pack16(arr, sf, off):
    x = np.round((np.nan_to_num(arr, nan=off) - off) / sf)
    return np.clip(x, -32767, 32767).astype(np.int16)


FC_PREFIX = 'hrrrfc3_'
_CH2 = (265, 300)


def _fc_paths(valid, run, fhr):
    base = f"{FC_PREFIX}v{valid:%Y%m%d%H}_r{run:%Y%m%d%H}_f{fhr:02d}"
    return base + ".nc", base + "_eff.nc"


def _h5_put2d(f, name, arr):
    v = f.create_variable(name, ('y', 'x'), 'f4', data=np.asarray(arr, dtype=np.float32), chunks=_CH2,
                          compression='gzip', compression_opts=1)
    v.attrs['coordinates'] = 'latitude longitude valid_time'


def forecast_file_if_ready(hour_offset):
    """(path if already built else None, label, expected path); quick, never builds anything."""
    found = find_hrrr_run(hour_offset)
    if found is None:
        return None, None, None
    valid, run, fhr = found[:3]
    path, _ = _fc_paths(valid, run, fhr)
    label = f"HRRR {run:%H}Z run, F{fhr:02d}"
    ready = path if (os.path.exists(path) and os.path.getsize(path) > 0) else None
    return ready, label, path


class _DiskLock:
    """Lock held on a file on disk. Unlike an in-memory lock it is shared by every copy of this code,
    including the old copy still running for a while after Streamlit hot-reloads a new app.py.
    [STREAMLIT-LIMIT] mostly needed because of in-place hot reloads; harmless elsewhere."""

    def __init__(self, name):
        self.path = f".{name}.lock"
        self.f = None

    def __enter__(self):
        self.f = open(self.path, 'a')
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:      # Windows (local runs): the in-memory lock is enough there
            pass
        return self

    def __exit__(self, *exc):
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.f.close()


def _remove_stale_parts(max_age_s=1800):
    """Temp files left behind when the app restarted mid-build."""
    for fp in glob.glob("hrrrfc*.part"):
        try:
            if time.time() - os.path.getmtime(fp) > max_age_s:
                os.remove(fp)
        except OSError:
            pass


def download_hrrr_forecast(hour_offset):
    """(local_path, label). Returns at once if the file exists; otherwise builds it, but only one
    build runs at a time across the whole app (several at once crashed the app: memory + GRIB reader)."""
    ready, label, _ = forecast_file_if_ready(hour_offset)
    if ready:
        return ready, label
    with _shared_state()['fc_build_lock'], _DiskLock('hrrr_build'):
        ready, label, _ = forecast_file_if_ready(hour_offset)   # another builder may have just finished it
        if ready:
            return ready, label
        _remove_stale_parts()
        return _build_hrrr_forecast(hour_offset)


def request_forecast_build(hour_offset):
    """Ask a background thread to build this forecast hour (no-op if one is already on it)."""
    state = _shared_state()
    key = (hour_offset, _analysis_time())
    with state['lock']:
        reqs = state.setdefault('fc_requests', {})
        th = reqs.get(key)
        if th is not None and th.is_alive():
            return key
        state.setdefault('fc_errors', {}).pop(key, None)

        def _w():
            try:
                download_hrrr_forecast(hour_offset)
            except Exception as e:
                with state['lock']:
                    state['fc_errors'][key] = str(e)
                print(f"[hrrr] requested build {hour_offset:+d}h failed: {e}", flush=True)

        th = threading.Thread(target=_w, daemon=True, name='prefetch-hrrr-request')
        reqs[key] = th
        th.start()
    return key


def _build_hrrr_forecast(hour_offset):
    """(local_path, label). Builds the forecast NetCDF once per valid time / run / forecast hour:
    only the needed GRIB fields, merged into as few requests as possible and decoded in parallel,
    written one at a time (low memory), plus the inexpensive derived fields. The effective-layer
    fields go in a separate companion file (see build_fc_eff_file / _fc_with_eff)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import h5netcdf
    found = find_hrrr_run(hour_offset)
    if found is None:
        raise RuntimeError(f"No HRRR forecast found yet for {hour_offset:+d}h (checked the last 4 runs on AWS and NOMADS).")
    valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx = found
    local_path, _ = _fc_paths(valid, run, fhr)
    label = f"HRRR {run:%H}Z run, F{fhr:02d}"
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(local_path, threading.Lock())
    with flock:
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            return local_path, label
        t0 = time.perf_counter()
        session = _nomads_session()
        tmp_path = f"{local_path}.{os.getpid()}.{threading.get_ident()}.part"   # unique: builds never share a temp file
        sfc_r = _ranges_for(sfc_idx, list(HRRR_SFC_FIELDS.values()), sfc_url)
        prs_want = [f"{g}:{lev} mb" for lev in HRRR_PRS_LEVELS for g in HRRR_PRS_FIELDS.values()]
        prs_r = _ranges_for(prs_idx, prs_want, prs_url)
        # surface pressure 2 h earlier: same run F(fhr-2), or for F01 the previous run's F00
        target = valid - timedelta(hours=2)
        p_run, p_f = (run, fhr - 2) if target >= run else (target, 0)
        prev_url = next((t.format(kind='sfc', d=p_run.strftime('%Y%m%d'), h=p_run.hour, f=p_f)
                         for t in HRRR_URLS if t.split('/')[2] in sfc_url), None)
        prev_idx = _hrrr_idx(prev_url) if prev_url else None
        prev_r = _ranges_for(prev_idx, ['PRES:surface'], prev_url) if prev_idx else {}

        groups = ([('sfc', sfc_url, g) for g in _group_ranges(sfc_r)] +
                  [('prs', prs_url, g) for g in _group_ranges(prs_r)] +
                  [('prev', prev_url, g) for g in _group_ranges(prev_r)])
        if not groups:
            raise RuntimeError("HRRR index had none of the needed fields.")
        sfc_key_to_name = {v: k for k, v in HRRR_SFC_FIELDS.items()}
        prs_key = {f"{g}:{lev} mb": (name, i) for i, lev in enumerate(HRRR_PRS_LEVELS)
                   for name, g in HRRR_PRS_FIELDS.items()}
        ok3 = {n: np.zeros(len(HRRR_PRS_LEVELS), bool) for n in HRRR_PRS_FIELDS}
        n_fields = sum(len(g[2]) for _, _, g in groups)
        try:
            with h5netcdf.File(tmp_path, 'w') as f:
                # the first group also carries the grid (lat/lon) and is done before the others
                first = _fetch_group(session, groups[0][1], groups[0][2], want_latlon=True)
                meta = first[0][2]
                lats, lons = meta['lats'], meta['lons']
                ny, nx = lats.shape
                f.dimensions = {'isobaric': len(HRRR_PRS_LEVELS), 'y': ny, 'x': nx}
                f.create_variable('isobaric', ('isobaric',), 'f8',
                                  data=np.array(HRRR_PRS_LEVELS, dtype=np.float64)).attrs['units'] = 'hPa'
                f.create_variable('latitude', ('y', 'x'), 'f8', data=lats, chunks=_CH2,
                                  compression='gzip', compression_opts=1)
                f.create_variable('longitude', ('y', 'x'), 'f8', data=lons, chunks=_CH2,
                                  compression='gzip', compression_opts=1)
                vt = f.create_variable('valid_time', (), 'i8',
                                       data=np.int64((valid - datetime(1970, 1, 1)).total_seconds() // 3600))
                vt.attrs['units'] = 'hours since 1970-01-01 00:00:00'
                vt.attrs['calendar'] = 'standard'
                for name in HRRR_PRS_FIELDS:
                    v = f.create_variable(name, ('isobaric', 'y', 'x'), 'i2', chunks=(1,) + _CH2,
                                          compression='gzip', compression_opts=1)
                    v.attrs['scale_factor'] = np.float32(_PACK[name][0])
                    v.attrs['add_offset'] = np.float32(_PACK[name][1])
                    v.attrs['units'] = _UNITS[name]
                    v.attrs['coordinates'] = 'latitude longitude valid_time'
                f.attrs['hrrr_label'] = label
                lov, lat1 = meta.get('LoVInDegrees', 262.5), meta.get('Latin1InDegrees', 38.5)

                def _rot(u, v):
                    # HRRR winds are always relative to its Lambert grid (NCEP), so always rotate
                    return _rotate_to_earth(u, v, lons, lov, lat1)

                sfc_pending, uv_pending = {}, {}

                def _handle(kind, results):
                    for key, arr, _m in results:
                        if kind == 'prev':
                            _h5_put2d(f, 'pres_sfc_2h_ago', arr)
                        elif kind == 'sfc':
                            sfc_pending[sfc_key_to_name[key]] = arr
                        else:
                            name, i = prs_key[key]
                            if name in ('uwin', 'vwin'):
                                uv_pending.setdefault(i, {})[name] = arr
                                if len(uv_pending[i]) == 2:
                                    u, v = _rot(uv_pending[i]['uwin'], uv_pending[i]['vwin'])
                                    f.variables['uwin'][i, :, :] = _pack16(u, *_PACK['uwin'])
                                    f.variables['vwin'][i, :, :] = _pack16(v, *_PACK['vwin'])
                                    ok3['uwin'][i] = ok3['vwin'][i] = True
                                    del uv_pending[i]
                            else:
                                if name == 'mixr':
                                    arr = arr / np.maximum(1.0 - arr, 1e-6)   # specific humidity -> mixing ratio
                                f.variables[name][i, :, :] = _pack16(arr, *_PACK[name])
                                ok3[name][i] = True
                    for uk, vk in HRRR_UV_PAIRS:
                        if uk in sfc_pending and vk in sfc_pending:
                            u, v = _rot(sfc_pending.pop(uk), sfc_pending.pop(vk))
                            _h5_put2d(f, uk, u)
                            _h5_put2d(f, vk, v)
                    for name in [n for n in sfc_pending if not any(n in pr for pr in HRRR_UV_PAIRS)]:
                        _h5_put2d(f, name, sfc_pending.pop(name))

                _handle(groups[0][0], first)
                del first
                with ThreadPoolExecutor(max_workers=FC_DECODE_THREADS) as pool:
                    futs = {pool.submit(_fetch_group, session, url, g): kind for kind, url, g in groups[1:]}
                    for fut in as_completed(futs):
                        _yield_to_users()
                        _handle(futs[fut], fut.result())
                for n, got in ok3.items():
                    if not got.all():
                        print(f"[hrrr] {n}: {int((~got).sum())} levels missing", flush=True)
                # DCAPE is computed from the soundings on demand when this is all zeros
                _h5_put2d(f, 'dcape', np.zeros((ny, nx), np.float32))
            print(f"[hrrr] downloaded {n_fields} fields in {len(groups)} requests for {label} "
                  f"in {time.perf_counter() - t0:.0f}s", flush=True)

            t1 = time.perf_counter()
            with xr.open_dataset(tmp_path, engine='h5netcdf', cache=False) as dsr:
                cheap = _in_strips(_fc_cheap_strip, dsr, 'isobaric')
            with h5netcdf.File(tmp_path, 'a') as f:
                for name, arr in zip(FC_CHEAP_NAMES, cheap):
                    _h5_put2d(f, name, arr)
            del cheap
            print(f"[hrrr] derived fields for {label} in {time.perf_counter() - t1:.0f}s", flush=True)
            os.replace(tmp_path, local_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            _release_freed_memory()
        _cleanup_forecast_files()
    return local_path, label


def _cleanup_forecast_files(keep=4):   # [STREAMLIT-LIMIT] disk: keep 4 forecast files
    bases = sorted([fp for fp in glob.glob("hrrrfc*.nc") if not fp.endswith('_eff.nc')],
                   key=os.path.getmtime, reverse=True)
    for fp in bases[keep:]:
        for x in (fp, fp[:-3] + '_eff.nc'):
            try:
                os.remove(x)
            except OSError:
                pass


def build_fc_eff_file(local_path):
    """Effective-layer fields for the whole grid, saved next to the forecast file (background job)."""
    import h5netcdf
    eff_path = local_path[:-3] + '_eff.nc'
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(eff_path, threading.Lock())
    with flock:
        if os.path.exists(eff_path) or not os.path.exists(local_path):
            return eff_path
        t0 = time.perf_counter()
        with xr.open_dataset(local_path, engine='h5netcdf', cache=False) as dsr:
            eff = _in_strips(_fc_eff_strip, dsr, 'isobaric')
        tmp = f"{eff_path}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            with h5netcdf.File(tmp, 'w') as f:
                f.dimensions = {'y': eff[0].shape[0], 'x': eff[0].shape[1]}
                for name, arr in zip(FC_EFF_NAMES, eff):
                    f.create_variable(name, ('y', 'x'), 'f4', data=arr, chunks=_CH2,
                                      compression='gzip', compression_opts=1)
            os.replace(tmp, eff_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            del eff
            _release_freed_memory()
        print(f"[hrrr] effective-layer fields (CONUS) for {os.path.basename(local_path)} "
              f"in {time.perf_counter() - t0:.0f}s", flush=True)
    return eff_path


@st.cache_resource(max_entries=8, show_spinner=False)
def _fc_with_eff(file_path, wfo):
    """The domain dataset plus the effective-layer fields: read from the companion file when the
    background job has made it, otherwise computed now for just this domain (seconds for a WFO)."""
    ds, lons, lats, x_proj, y_proj = get_domain_dataset_and_grid(file_path, wfo)
    eff_path = file_path[:-3] + '_eff.nc'
    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    _, full_lons, full_lats, _, _ = get_cached_dataset_and_grid(file_path)
    sl = _domain_slices(full_lons, full_lats, wfo)
    if sl is None and not os.path.exists(eff_path):
        build_fc_eff_file(file_path)   # whole grid anyway: make (or wait for) the companion file
    if os.path.exists(eff_path):
        with xr.open_dataset(eff_path, engine='h5netcdf') as de:
            arrs = [de[n].values for n in FC_EFF_NAMES]
        if sl is not None:
            r0, r1, c0, c1 = sl
            arrs = [a[r0:r1, c0:c1] for a in arrs]
    else:
        t0 = time.perf_counter()
        arrs = list(_in_strips(_fc_eff_strip, ds, 'isobaric'))
        print(f"[hrrr] effective-layer fields for {wfo} computed on demand in {time.perf_counter() - t0:.0f}s",
              flush=True)
    ds = ds.assign({n: ((y_dim, x_dim), a) for n, a in zip(FC_EFF_NAMES, arrs)})
    return ds, lons, lats, x_proj, y_proj


def _fc_needs_eff(parameter):
    cfg = PARAMETERS.get(parameter, {})
    return (cfg.get('plot_type') == 'composite_index' or parameter == 'Effective Bulk Shear (kt)'
            or (cfg.get('plot_type') == 'esrh_composite'
                and (cfg.get('var_srh') == 'srh_eff' or cfg.get('plot_eil', True))))


def start_forecast_prebuild():
    """Build +1..+3h as soon as a new HRRR run is posted (not when someone first asks), then the
    effective-layer companion files. One at a time, in the background."""
    try:
        found = find_hrrr_run(1)
    except Exception:
        return
    if found is None:
        return
    key = (found[1], found[0])   # (run, valid time of +1h)
    state = _shared_state()
    with state['lock']:
        done = state.setdefault('fc_prebuilt', set())
        if key in done:
            return
        done.add(key)

    def _worker():
        _lower_thread_priority()
        paths = []
        for i, off in enumerate(range(1, MAX_FWD_HOURS + 1)):
            if i and FC_PREBUILD_PAUSE_S:
                time.sleep(FC_PREBUILD_PAUSE_S)   # [STREAMLIT-LIMIT] spread the CPU load out
            try:
                paths.append(download_hrrr_forecast(off)[0])
            except Exception as e:
                print(f"[hrrr] prebuild +{off}h failed: {e}", flush=True)
        if not FC_PREBUILD_EFF_CONUS:   # [STREAMLIT-LIMIT] effective layer is computed on demand instead
            return
        for pth in paths:
            try:
                build_fc_eff_file(pth)
            except Exception as e:
                print(f"[hrrr] effective-layer prebuild failed for {pth}: {e}", flush=True)

    threading.Thread(target=_worker, daemon=True, name='prefetch-hrrr').start()

def start_background_prefetch(parameter, wfo, show_cwa=True):
    """After the current map is on screen: download the previous 6 hours (once per file) and
    pre-render the current parameter/sector for each, so moving the slider is instant."""
    try:
        runs, _, _ = list_available_runs()
    except Exception:
        return
    job_key = (runs[0][1], parameter, wfo, show_cwa)  # newest file + what the user is looking at
    state = _shared_state()
    with state['lock']:
        if job_key in state['prefetched']:
            return
        state['prefetched'].add(job_key)

    def _worker():
        _lower_thread_priority()
        for date_str, fname, _, _ in runs[1:MAX_PAST_HOURS + 1]:
            try:
                path = fetch_run_file(date_str, fname)
                # [STREAMLIT-LIMIT] memory: pre-draw only sector views; a Full CONUS map is drawn when someone asks
                if wfo != 'Full CONUS':
                    render_map_png(path, parameter, wfo, show_cwa)  # warms the shared map cache
            except Exception:
                continue

    threading.Thread(target=_worker, daemon=True, name='prefetch').start()


# --- CACHING GEOMETRIES & PRE-PROJECTED COORDINATES ---
# --- Regional sectors: whole states only, so no state is ever cut off. Edit the state lists freely. ---
REGIONS = {
    'Northwest':             ['WA', 'OR', 'ID', 'MT', 'WY'],
    'Southwest':             ['CA', 'NV', 'UT', 'AZ', 'CO', 'NM'],
    'Northern Plains':       ['ND', 'SD', 'NE', 'MN', 'IA'],
    'Southern Plains':       ['KS', 'OK', 'TX'],
    'Great Lakes / Midwest': ['WI', 'MI', 'IL', 'IN', 'OH', 'MO', 'KY'],
    'Southeast':             ['AR', 'LA', 'MS', 'AL', 'TN', 'GA', 'FL', 'SC', 'NC'],
    'Northeast':             ['PA', 'NY', 'NJ', 'DE', 'MD', 'VA', 'WV', 'CT', 'RI', 'MA', 'VT', 'NH', 'ME'],
}
# Lon/lat bounds of each state (whole state incl. islands near shore); a region's map covers all its states + 1 deg
STATE_BOUNDS = {
    'WA': (-124.8, -116.9, 45.5, 49.0), 'OR': (-124.6, -116.4, 41.9, 46.3), 'ID': (-117.3, -111.0, 41.9, 49.0),
    'MT': (-116.1, -104.0, 44.3, 49.0), 'WY': (-111.1, -104.0, 40.9, 45.0), 'CA': (-124.5, -114.1, 32.5, 42.0),
    'NV': (-120.0, -114.0, 35.0, 42.0), 'UT': (-114.1, -109.0, 36.9, 42.0), 'AZ': (-114.9, -109.0, 31.3, 37.0),
    'CO': (-109.1, -102.0, 36.9, 41.0), 'NM': (-109.1, -103.0, 31.3, 37.0), 'ND': (-104.1, -96.5, 45.9, 49.0),
    'SD': (-104.1, -96.4, 42.5, 45.9), 'NE': (-104.1, -95.3, 40.0, 43.0), 'MN': (-97.3, -89.5, 43.5, 49.4),
    'IA': (-96.7, -90.1, 40.4, 43.5), 'KS': (-102.1, -94.6, 36.9, 40.0), 'OK': (-103.0, -94.4, 33.6, 37.0),
    'TX': (-106.7, -93.5, 25.8, 36.5), 'WI': (-92.9, -86.2, 42.5, 47.1), 'MI': (-90.4, -82.4, 41.7, 48.3),
    'IL': (-91.5, -87.0, 36.9, 42.5), 'IN': (-88.1, -84.8, 37.8, 41.8), 'OH': (-84.8, -80.5, 38.4, 42.0),
    'MO': (-95.8, -89.1, 36.0, 40.6), 'KY': (-89.6, -81.9, 36.5, 39.2), 'AR': (-94.6, -89.6, 33.0, 36.5),
    'LA': (-94.1, -88.8, 28.9, 33.0), 'MS': (-91.7, -88.1, 30.1, 35.0), 'AL': (-88.5, -84.9, 30.1, 35.0),
    'TN': (-90.3, -81.6, 35.0, 36.7), 'GA': (-85.6, -80.8, 30.4, 35.0), 'FL': (-87.7, -80.0, 24.5, 31.0),
    'SC': (-83.4, -78.5, 32.0, 35.2), 'NC': (-84.4, -75.4, 33.8, 36.6), 'PA': (-80.6, -74.7, 39.7, 42.3),
    'NY': (-79.8, -71.8, 40.5, 45.0), 'NJ': (-75.6, -73.9, 38.9, 41.4), 'DE': (-75.8, -75.0, 38.4, 39.9),
    'MD': (-79.5, -75.0, 37.9, 39.7), 'VA': (-83.7, -75.2, 36.5, 39.5), 'WV': (-82.7, -77.7, 37.2, 40.6),
    'CT': (-73.7, -71.8, 40.9, 42.1), 'RI': (-71.9, -71.1, 41.1, 42.0), 'MA': (-73.5, -69.9, 41.2, 42.9),
    'VT': (-73.5, -71.5, 42.7, 45.0), 'NH': (-72.6, -70.6, 42.7, 45.3), 'ME': (-71.1, -66.9, 43.0, 47.5),
}
REGION_PAD_DEG = 1.0


def region_label(name):
    return f"Region: {name} ({' '.join(REGIONS[name])})"


def region_extent(name):
    b = [STATE_BOUNDS[s] for s in REGIONS[name]]
    return [min(x[0] for x in b) - REGION_PAD_DEG, max(x[1] for x in b) + REGION_PAD_DEG,
            min(x[2] for x in b) - REGION_PAD_DEG, max(x[3] for x in b) + REGION_PAD_DEG]


def is_region(wfo):
    return isinstance(wfo, str) and wfo.startswith('Region: ')


REGION_OF_STATE = {}
for _rname, _states in REGIONS.items():
    for _s in _states:
        REGION_OF_STATE.setdefault(_s, _rname)


def _state_from_attrs(attrs):
    """2-letter state of an office from the CWA shapefile record (field names vary between versions)."""
    for k in ('ST', 'STATE', 'State'):
        v = str(attrs.get(k) or '').strip().upper()
        if len(v) == 2 and v in STATE_BOUNDS:
            return v
    for k in ('CITYSTATE', 'NAME', 'CITY'):
        v = str(attrs.get(k) or '')
        if ',' in v:
            st = v.rsplit(',', 1)[1].strip().upper()[:2]
            if st in STATE_BOUNDS:
                return st
    return None


def region_for_wfo(wfo):
    """Region label to zoom out to from an office view."""
    st = _WFO_STATE.get(wfo)
    if st is None and '(' in wfo and ',' in wfo:
        st = wfo.rsplit(',', 1)[1].strip(' )').upper()[:2]
    if st in REGION_OF_STATE:
        return region_label(REGION_OF_STATE[st])
    # fallback: the state containing the middle of the office's area
    box = WFO_DOMAINS.get(wfo)
    if not box:
        return None
    try:
        geoms = _CWA_BY_DOMAIN.get(wfo)
        c = geoms[0].centroid
        cx, cy = c.x, c.y
    except Exception:
        cx, cy = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
    # among state boxes containing the point, pick the one it sits deepest inside (boxes overlap at borders)
    hits = [(min(cx - b[0], b[1] - cx, cy - b[2], b[3] - cy), s) for s, b in STATE_BOUNDS.items()
            if b[0] <= cx <= b[1] and b[2] <= cy <= b[3]]
    if not hits:
        return None
    return region_label(REGION_OF_STATE[max(hits)[1]])


@st.cache_resource
def load_geometries():
    domains = {'Full CONUS': [-126.0, -66.0, 23.0, 50.0]}
    for _rname in REGIONS:
        domains[region_label(_rname)] = region_extent(_rname)
    cwa_geoms = None
    by_domain = {}   # dropdown name -> that office's own outline(s)
    wfo_state = {}   # dropdown name -> office's 2-letter state
    try:
        cwa_shapefile = "https://www.weather.gov/source/gis/Shapefiles/WSOM/w_18mr25.zip"
        reader = Reader(cwa_shapefile)
        records = list(reader.records())
        cwa_geoms = [rec.geometry for rec in records]
        parsed = {}
        for rec in records:
            wfo_id = rec.attributes.get('WFO', '').strip()
            if wfo_id:
                _key = f"{wfo_id} ({rec.attributes.get('NAME', 'WFO')})"
                by_domain.setdefault(_key, []).append(rec.geometry)
                _st = _state_from_attrs(rec.attributes)
                if _st:
                    wfo_state.setdefault(_key, _st)
                bounds = rec.geometry.bounds
                if len(bounds) == 4:
                    parsed[f"{wfo_id} ({rec.attributes.get('NAME', 'WFO')})"] = [
                        bounds[0] - 0.5, bounds[2] + 0.5,
                        bounds[1] - 0.5, bounds[3] + 0.5
                    ]
        domains.update(dict(sorted(parsed.items())))
    except Exception:
        domains.update({
            'SLC (Salt Lake City, UT)': [-116.5, -108.5, 36.5, 42.5],
            'GJT (Grand Junction, CO)': [-111.0, -105.0, 36.0, 41.5],
            'BOI (Boise, ID)': [-120.5, -114.0, 41.5, 46.0],
            'PIH (Pocatello, ID)': [-116.5, -110.5, 41.5, 45.5],
            'LKN (Elko, NV)': [-120.0, -113.5, 38.0, 42.5],
            'VEG (Las Vegas, NV)': [-119.0, -112.5, 34.0, 39.0]
        })
    return domains, cwa_geoms, by_domain, wfo_state


WFO_DOMAINS, _CWA_GEOMETRY_CACHE, _CWA_BY_DOMAIN, _WFO_STATE = load_geometries()

# --- Extra base-map layers: U.S. counties (Census cartographic boundaries) and two lakes ---
_NON_CONUS_STATEFP = {'02', '15', '60', '66', '69', '72', '78'}   # AK, HI, territories


@st.cache_resource(show_spinner=False)
def load_county_geometries(scale):
    """Census county outlines. scale '20m' (light, for Full CONUS) or '5m' (more detail, for CWA views)."""
    for year in (2024, 2023):
        url = f"https://www2.census.gov/geo/tiger/GENZ{year}/shp/cb_{year}_us_county_{scale}.zip"
        try:
            return [rec.geometry for rec in Reader(url).records()
                    if str(rec.attributes.get('STATEFP', '')) not in _NON_CONUS_STATEFP]
        except Exception:
            continue
    return []


@st.cache_resource(show_spinner=False)
def load_extra_lakes():
    """Great Salt Lake and Lake Okeechobee outlines (Natural Earth 10m lakes; only these two are kept)."""
    try:
        path = shpreader.natural_earth(resolution='10m', category='physical', name='lakes')
        keep = []
        for rec in shpreader.Reader(path).records():
            name = str(rec.attributes.get('name') or rec.attributes.get('NAME') or '').lower()
            if 'great salt' in name or 'okeechobee' in name:
                keep.append(rec.geometry)
        return keep
    except Exception:
        return []


def _near(geoms, lon_min, lon_max, lat_min, lat_max, pad=1.0):
    w, e, s, n = lon_min - pad, lon_max + pad, lat_min - pad, lat_max + pad
    return [g for g in geoms if g.bounds[0] < e and g.bounds[2] > w and g.bounds[1] < n and g.bounds[3] > s]



@st.cache_resource(show_spinner=False)
def _projected_grid_store():
    return {}


# SPEEDUP: room for the latest run + 6 past hours (was 4, so moving the slider evicted files and
# re-opened them), and the HRRR grid is projected once and reused for every file instead of per file.
@st.cache_resource(max_entries=4, show_spinner=False)   # [STREAMLIT-LIMIT] memory: open files
def get_cached_dataset_and_grid(file_path):
    """Opens the NetCDF once and pre-projects (lon, lat) -> native Lambert Conformal (x, y) meters."""
    # MEMORY: cache=False stops xarray from keeping every full-CONUS variable it has read in RAM
    ds = xr.open_dataset(file_path, engine='h5netcdf', cache=False).squeeze()
    lons = ds.coords['longitude'].values
    lats = ds.coords['latitude'].values
    grid_key = (lons.shape, float(lons[0, 0]), float(lats[0, 0]), float(lons[-1, -1]), float(lats[-1, -1]))
    store = _projected_grid_store()
    if grid_key not in store:
        pts = PROJECTION.transform_points(ccrs.PlateCarree(), lons, lats)
        store[grid_key] = (pts[..., 0], pts[..., 1])
    x_proj, y_proj = store[grid_key]
    return ds, lons, lats, x_proj, y_proj


# SPEEDUP: crop the dataset itself to the sector BEFORE any calculation.
# Previously every derived field (metpy, divergence, smoothing, and the 3D DCAPE / 0-3km MLCAPE /
# P-type / SNSQ / DGZ fallbacks) ran on all ~1.9M CONUS points and was only cropped afterward
# for plotting. The crop is lazy, so only the sector's slice of each variable is read from disk.
DOMAIN_PAD_DEG = 3.0  # > the 1.5 deg plot pad + room for sigma=15 smoothing, so no edge artifacts in view

def _domain_slices(lons, lats, wfo):
    """(r0, r1, c0, c1) of the padded sector crop, or None for the whole grid."""
    if wfo == 'Full CONUS' or wfo not in WFO_DOMAINS:
        return None
    lon_min, lon_max, lat_min, lat_max = WFO_DOMAINS[wfo]
    p = DOMAIN_PAD_DEG
    mask = (lons >= lon_min - p) & (lons <= lon_max + p) & (lats >= lat_min - p) & (lats <= lat_max + p)
    if not np.any(mask):
        return None
    rows, cols = np.where(mask)
    return rows.min(), rows.max() + 1, cols.min(), cols.max() + 1


@st.cache_resource(max_entries=16, show_spinner=False)
def get_domain_dataset_and_grid(file_path, wfo):
    ds, lons, lats, x_proj, y_proj = get_cached_dataset_and_grid(file_path)
    sl = _domain_slices(lons, lats, wfo)
    if sl is None:
        return ds, lons, lats, x_proj, y_proj
    r0, r1, c0, c1 = sl

    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    ds_c = ds.isel({y_dim: slice(r0, r1), x_dim: slice(c0, c1)})
    return (ds_c, lons[r0:r1, c0:c1], lats[r0:r1, c0:c1],
            x_proj[r0:r1, c0:c1], y_proj[r0:r1, c0:c1])


# --- PARAMETERS DICTIONARY ---
PARAMETERS = {
    'Mean Sea Level Pressure (hPa)': {
        'var_name': 'pres_msl',
        'scale': 0.01,
        'color': 'gray',
        'contour_range': (950, 1060, 2),
        'title': 'Mean Sea Level Pressure (hPa)',
        'plot_type': 'contour'
    },
    'Surface Temp, Dewpoint, and PMSL': {
        'title': 'Surface Temp (°F), Dewpoint (°F), PMSL (hPa) & Wind',
        'plot_type': 'sfc_composite',
        # --- Matched to SPC's "Surface temp, dewpoint, and pmsl" map ---
        'ocean_color': 'none',                       # SPC leaves water white; keeps the hatching readable
        'mslp_levels': np.arange(900, 1080, 4),      # black solid, every 4 hPa
        'temp_levels': np.arange(-40, 125, 5),       # solid, every 5 F
        'temp_cold_max': 30, 'temp_mild_max': 55,    # <=30 purple | 35-55 goldenrod | >=60 red
        'temp_colors': ('#8c6acc', '#cc8604', '#fc0204'),
        'freeze_color': '#942eec',                   # bold 32 F line
        'dwpt_levels': np.arange(-40, 92, 4),        # blue dashed, every 4 F
        'dwpt_color': '#1c92fc',
        'dwpt_fill_levels': [56, 60, 64, 68, 72, 200],                         # hatched shading >= 56 F
        'dwpt_fill_colors': ['#04eeec', '#048a04', '#04ce04', '#7cfe04', '#fcd604'],
        'barb_color': '#8c4624',
        'smooth_sigma_km': 12.0,                     # light smoothing of 3-km HRRR noise for readability
    },
    'Mixing Ratio / Theta': {
        'title': 'Theta (K, Red) & Mixing Ratio (g/kg, Filled)',
        'plot_type': 'composite',
        'mr_levels': [7, 9, 11, 13, 15, 17, 20, 22],
        'mr_colors': ['#FCECE7', 'cyan', 'forestgreen', 'limegreen', 'greenyellow', 'gold', 'lightpink']
    },
    '10m Wind Speed (kt)': {
        'scale': 1.94384,
        'cmap': 'Purples',
        'contour_range': (0, 60, 5),
        'title': '10m Wind Speed (kt) & Barbs',
        'plot_type': 'filled'
    },
    '850mb Wind Speed (kt)': {
        'level': 850,
        'scale': 1.94384,
        'cmap': 'YlOrRd',
        'contour_range': (25, 80, 5),
        'title': '850mb Wind Speed (kt), Barbs, Temp (°C) & Heights (dam)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(120, 165, 3),
        'temp_levels': np.arange(-20, 35, 2),
        'temp_dynamic_color': True
    },
    '700mb Wind Speed (kt)': {
        'level': 700,
        'scale': 1.94384,
        'cmap': 'Greens',
        'contour_range': (70, 101, 10),
        'title': '700mb Wind Barbs, Temp (°C), Heights (dam) & 700-500mb Mean RH >= 70%',
        'plot_type': 'upper_air',
        'height_levels': np.arange(270, 330, 3),
        'temp_levels': np.arange(-30, 20, 2),
        'temp_dynamic_color': True,
        'plot_rh': True
    },
    '500mb Wind Speed (kt)': {
        'level': 500,
        'scale': 1.94384,
        'cmap': 'YlOrRd',
        'contour_range': (40, 120, 5),
        'title': '500mb Wind Speed (kt), Barbs, Temp (°C) & Heights (dam)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(500, 610, 6),
        'temp_levels': np.arange(-40, 10, 2),
        'temp_dynamic_color': False
    },
    '300mb Wind Speed (kt)': {
        'level': 300,
        'scale': 1.94384,
        'cmap': 'cool',
        'contour_range': (60, 150, 5),
        'title': '300mb Wind Speed (kt), Barbs, Heights (dam) & Divergence (1e-5/s)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(804, 1150, 12),
        'plot_divergence': True,
        'div_levels': np.arange(2, 12, 2)
    },
    'MSLP, Theta-E, & Wind': {
        'title': 'MSLP (hPa), Theta-E (K) & 10m Wind',
        'plot_type': 'theta_e_composite',
        # --- Matched to SPC's "MSLP, Theta-E, Sfc Wind" map ---
        'ocean_color': 'none',
        'mslp_levels': np.arange(900, 1080, 2),      # black solid, every 2 hPa
        'te_levels': np.arange(230, 392, 2),         # dashed, every 2 K (old range stopped at 340 K)
        # color by value: <=322 blue | 324-334 green | 336-346 orange | >=348 red
        'te_color_breaks': [(322, '#1c92fc'), (334, '#04ce04'), (346, '#fc7e04'), (9999, '#cc0204')],
        'barb_color': '#cc8604',
        'smooth_sigma_km': 12.0,
    },
    'Moisture Convergence & Mixing Ratio': {
        'title': 'Moisture Convergence, Mixing Ratio (g/kg) & 10m Wind',
        'plot_type': 'moisture_convergence',
        'mr_levels': [7, 9, 11, 13, 15, 17, 20, 22],
        'mr_colors': ['#FCECE7', 'cyan', 'forestgreen', 'limegreen', 'greenyellow', 'gold', 'lightpink'],
        'mconv_levels': np.arange(5, 35, 5)
    },
    'Surface-Based CAPE & CIN': {
        'title': 'Surface-Based CAPE (J/kg) & CIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'sb_cape',
        'var_name_cin': 'sb_cinh',
        'cape_levels': [100] + list(np.arange(250, 7250, 250)),
        'cape_colors': 'red',
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    '100mb Mixed-Layer CAPE & CIN': {
        'title': '100mb Mixed-Layer CAPE (J/kg) & CIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'ml_cape',
        'var_name_cin': 'ml_cinh',
        'cape_levels': [100] + list(np.arange(250, 7250, 250)),
        'cape_colors': 'red',
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    'Downdraft CAPE & DCIN': {
        'title': 'Downdraft CAPE (J/kg) & DCIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'dcape',
        'var_name_cin': 'dcinh',
        'cape_levels': list(np.arange(200, 4000, 200)),
        'cape_dynamic_colors': True,
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    'Mid-Level Lapse Rate (700-500mb)': {
        'title': '700-500mb Lapse Rate (°C/km)',
        'plot_type': 'custom_contour',
        'var_name': 'lapse_rate_700_500hPa',
        'scale': 1.0,
        'levels': list(np.arange(5.5, 12.0, 0.5)),
        'colors': ['blue', 'green', 'green'] + _lr_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'label_fmt': '%g',
        'smoothing': 2.0
    },
    'Low-Level Lapse Rate (0-3km)': {
        'title': '0-3km Lapse Rate (°C/km)',
        'plot_type': 'custom_contour',
        'var_name': 'lapse_rate_0_3km',
        'scale': 1.0,
        'levels': list(np.arange(5.5, 12.0, 0.5)),
        'colors': ['blue', 'green', 'green'] + _lr_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'label_fmt': '%g',
        'smoothing': 2.0
    },
    '100mb Mixed-Layer LCL Height (m)': {
        'title': '100mb Mixed-Layer LCL Height (m AGL)',
        'plot_type': 'custom_contour',
        'var_name': 'ml_lcl_hght_agl',
        'scale': 1.0,
        'levels': [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000],
        'colors': _lcl_green_grad + ['black'] * 7,
        'linestyles': 'solid',
        'label_fmt': '%d',
        'smoothing': 2.0
    },
    'Effective Bulk Shear (kt)': {
        'title': 'Effective Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'effective_shear_u',
        'var_v': 'effective_shear_v',
        'scale': 1.94384,
        'levels': list(np.arange(20, 105, 5)),
        'colors': ['#004c99'] * 17,
        'linestyles': ['dotted'] + ['solid'] * 16,
        'linewidths': [0.8] + [0.9] * 3 + [1.8] * 13,
        'smoothing': 1.0
    },
    'Surface - 1km Shear (kt)': {
        'title': '0-1km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_1km_u',
        'var_v': 'shear_0_1km_v',
        'scale': 1.94384,
        'levels': list(np.arange(10, 55, 5)),
        'colors': ['#0099ff'] * 2 + ['#004488'] * 7,
        'linestyles': 'solid',
        'linewidths': [0.9] * 2 + [1.8] * 7,
        'smoothing': 2.0
    },
    'Surface - 3km Shear (kt)': {
        'title': '0-3km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_3km_u',
        'var_v': 'shear_0_3km_v',
        'scale': 1.94384,
        'levels': list(np.arange(20, 75, 5)),
        'colors': ['#0099ff'] * 2 + ['#004488'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9] * 2 + [1.8] * 9,
        'smoothing': 2.0
    },
    'Surface - 6km Shear (kt)': {
        'title': '0-6km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_6km_u',
        'var_v': 'shear_0_6km_v',
        'scale': 1.94384,
        'levels': [25, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['#0099ff'] + ['#0077ee'] * 2 + ['#004488'] * 5,
        'linestyles': ['dashed'] + ['solid'] * 7,
        'linewidths': [0.9] + [1.2] * 2 + [1.8] * 5,
        'smoothing': 2.0
    },
    'Surface - 8km Shear (kt)': {
        'title': '0-8km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_8km_u',
        'var_v': 'shear_0_8km_v',
        'scale': 1.94384,
        'levels': list(np.arange(40, 130, 10)),
        'colors': ['#0088ff'] * 2 + ['#004488'] * 7,
        'linestyles': 'solid',
        'linewidths': [1.0] * 2 + [1.8] * 7,
        'smoothing': 2.0
    },
    'Effective SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), ESRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'var_srh': 'srh_eff',
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff', '#0077ee'] + ['#004488'] * 9,
        'srh_linestyles': ['dotted'] + ['solid'] * 11,
        'srh_linewidths': [0.9, 0.9, 1.1] + [1.9] * 9,
        'eil_levels': [10, 250, 1000, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'smoothing': 1.5
    },
    'Sfc-500m SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), 0-500m SRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': True,
        'var_srh': ['srh_0_500m', 'esrh_0_500m'],
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff'] + ['#004488'] * 10,
        'srh_linestyles': ['dotted'] + ['solid'] * 11,
        'srh_linewidths': [0.9, 0.9] + [1.9] * 10,
        'eil_levels': [10, 25, 100, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'eil_ticks': [25, 100],
        'eil_ticklabels': ['25', '100'],
        'smoothing': 1.5
    },
    'Sfc-1km SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), 0-1km SRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': True,
        'var_srh': 'srh_0_1km',
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff', '#0066dd'] + ['#0055cc'] * 9,
        'srh_linestyles': 'solid',
        'srh_linewidths': [0.9, 0.9, 1.4] + [1.9] * 9,
        'eil_levels': [10, 250, 1000, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'smoothing': 1.5
    },
    'Sfc-3km SRH': {
        'title': '0-3km SRH (m²/s²) & Bunkers Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': False,
        'var_srh': 'srh_0_3km',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': list(np.arange(100, 1250, 50)),
        'srh_colors': ['#0088ff', '#0088ff', '#0066dd', '#0066dd'] + ['#004488'] * 19,
        'srh_linestyles': 'solid',
        'srh_linewidths': [0.9, 0.9, 1.4, 1.4] + [1.9] * 19,
        'smoothing': 1.5
    },
    'Surface - 2km SR Winds': {
        'title': '0-2km Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_0_2km_u', 'sr_wind_0_2km_u', 'storm_rel_wind_0_2km_u', 'srw_0_2_u'],
        'var_v': ['srw_0_2km_v', 'sr_wind_0_2km_v', 'storm_rel_wind_0_2km_v', 'srw_0_2_v'],
        'srw_layer_m': (0, 2000),
        'scale': 1.94384,
        'levels': list(np.arange(15, 105, 5)),
        'colors': ['#0099ff'] + ['#004488'] * 17,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.7] * 17,
        'smoothing': 2.0
    },
    '4 - 6km SR Winds': {
        'title': '4-6km (Mid-Level) Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_4_6km_u', 'sr_wind_4_6km_u', 'storm_rel_wind_4_6km_u', 'srw_4_6_u'],
        'var_v': ['srw_4_6km_v', 'sr_wind_4_6km_v', 'storm_rel_wind_4_6km_v', 'srw_4_6_v'],
        'srw_layer_m': (4000, 6000),
        'scale': 1.94384,
        'levels': list(np.arange(15, 105, 5)),
        'colors': ['#0099ff'] + ['#004488'] * 17,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.7] * 17,
        'smoothing': 2.0
    },
    '9 - 11km SR Winds': {
        'title': '9-11km (Upper-Level) Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_9_11km_u', 'sr_wind_9_11km_u', 'storm_rel_wind_9_11km_u', 'srw_9_11_u'],
        'var_v': ['srw_9_11km_v', 'sr_wind_9_11km_v', 'storm_rel_wind_9_11km_v', 'srw_9_11_v'],
        'srw_layer_m': (9000, 11000),
        'scale': 1.94384,
        'levels': [15, 20] + list(np.arange(30, 150, 10)),
        'colors': ['#0099ff'] + ['#0077ee'] * 3 + ['#004488'] * 10,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.3] * 3 + [1.7] * 10,
        'smoothing': 2.0
    },
    'Supercell Composite (Right-Moving)': {
        'title': 'Supercell Composite Parameter (Eff. Layer w/ muCIN) & Bunkers Storm Motion (kt)',
        'plot_type': 'composite_index',
        'var_index': ['scp_eff', 'scp', 'supercell_composite_eff', 'supercell_composite'],
        'fallback_type': 'scp_right',
        'levels': [0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50],
        'colors': ['#0099ff', '#0088ff'] + ['#0066dd'] * 3 + ['#004488'] * 13,
        'linestyles': ['dashed'] + ['solid'] * 17,
        'linewidths': [0.9, 1.0] + [1.4] * 3 + [1.9] * 13,
        'cin_var': ['mu_cinh', 'mucin'],
        'cin_levels': [40, 80, 120, 160, 5000],
        'cin_colors': ['#f9c6c6', '#f08080', '#d63030', '#800000'],
        'cin_ticks': [40, 80, 120, 160],
        'cin_ticklabels': ['40', '80', '120', '160'],
        'cin_label': 'MUCIN (J/kg)',
        'wind_u': 'supercell_right_mover_u',
        'wind_v': 'supercell_right_mover_v',
        'smoothing': 1.5
    },
    'Supercell Composite (Left-Moving)': {
        'title': 'Left-Moving Supercell Composite (Eff. Layer w/ muCIN) & Bunkers Left Motion (kt)',
        'plot_type': 'composite_index',
        'var_index': ['scp_eff_left', 'scp_left', 'supercell_composite_left', 'left_scp'],
        'fallback_type': 'scp_left',
        'force_negative': True,
        'levels': [-50, -45, -40, -35, -30, -25, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1, -0.5],
        'colors': ['#004488'] * 13 + ['#0066dd'] * 3 + ['#0088ff', '#0099ff'],
        'linestyles': ['solid'] * 17 + ['dashed'],
        'linewidths': [1.9] * 13 + [1.4] * 3 + [1.0, 0.9],
        'cin_var': ['mu_cinh', 'mucin'],
        'cin_levels': [40, 80, 120, 160, 5000],
        'cin_colors': ['#f9c6c6', '#f08080', '#d63030', '#800000'],
        'cin_ticks': [40, 80, 120, 160],
        'cin_ticklabels': ['40', '80', '120', '160'],
        'cin_label': 'MUCIN (J/kg)',
        'wind_u': 'supercell_left_mover_u',
        'wind_v': 'supercell_left_mover_v',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (Fixed Layer)': {
        'title': 'Significant Tornado Parameter (Fixed Layer) & SBCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_fixed', 'stp_fix', 'sig_tor_fixed', 'stp'],
        'fallback_type': 'stp_fixed',
        'levels': [0.5] + list(range(1, 17)) + list(range(18, 32, 2)),
        'colors': ['#ff8c00', '#ff8c00'] + ['#e60000'] * 3 + ['#990033'] * 19,
        'linestyles': ['dashed'] + ['solid'] * 23,
        'linewidths': [1.1, 1.4] + [1.7] * 3 + [2.0] * 19,
        'cin_var': ['sb_cinh', 'sbcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'SBCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (Effective Layer)': {
        'title': 'Significant Tornado Parameter (Effective Layer) & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_eff', 'sig_tor_eff', 'stp_effective'],
        'fallback_type': 'stp_eff',
        'levels': [0.5] + list(range(1, 17)) + list(range(18, 32, 2)),
        'colors': ['#ff8c00', '#ff8c00'] + ['#e60000'] * 3 + ['#990033'] * 19,
        'linestyles': ['dashed'] + ['solid'] * 23,
        'linewidths': [1.1, 1.4] + [1.7] * 3 + [2.0] * 19,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (0-500m SRH)': {
        'title': 'Significant Tornado Parameter (0-500m SRH, Eff. Layer) & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_0_500m', 'stp_500m', 'stp_eff_500m', 'stp_0_500'],
        'fallback_type': 'stp_500m',
        'levels': [0.25, 0.5] + list(range(1, 13)),
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 3 + ['#990033'] * 8,
        'linestyles': ['dashed', 'dashed'] + ['solid'] * 12,
        'linewidths': [1.1, 1.1, 1.4] + [1.7] * 3 + [2.0] * 8,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Conditional SigTor Prob. (Eqn. 1)': {
        'title': 'Conditional Probability of Significant Tornado (Eqn 1 - mlcape;shr6;srh1;mlcin) (%)',
        'plot_type': 'composite_index',
        'var_index': ['cond_prob_sigtor_1', 'cprob_sigtor_1', 'sigtor_prob_1', 'prob_sigtor_1'],
        'fallback_type': 'cprob_1',
        'is_percent': True,
        'levels': [10, 20, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['black'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9, 1.3, 1.9, 1.9, 1.9, 1.0, 1.0, 1.0, 1.0],
        'smoothing': 2.0
    },
    'Conditional SigTor Prob. (Eqn. 2)': {
        'title': 'Conditional Probability of Significant Tornado (Eqn 2 - mlcape;shr6;srh1;mlcin) (%)',
        'plot_type': 'composite_index',
        'var_index': ['cond_prob_sigtor_2', 'cprob_sigtor_2', 'sigtor_prob_2', 'prob_sigtor_2'],
        'fallback_type': 'cprob_2',
        'is_percent': True,
        'levels': [10, 20, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['black'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9, 1.3, 1.9, 1.9, 1.9, 1.0, 1.0, 1.0, 1.0],
        'smoothing': 2.0
    },
    'Non-Supercell Tornado Parameter': {
        'title': 'Non-Supercell Tornado Parameter',
        'plot_type': 'composite_index',
        'var_index': ['nstp', 'nst', 'nonsupercell_tor', 'non_supercell_tor'],
        'fallback_type': 'nstp',
        'levels': [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10],
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 7,
        'linestyles': 'solid',
        'linewidths': [1.2] * 3 + [1.6] * 7,
        'smoothing': 1.5
    },
    'Violent Tornado Parameter': {
        'title': 'Violent Tornado Parameter & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['vtp', 'violent_tor', 'violent_tornado'],
        'fallback_type': 'vtp',
        'levels': [0.25, 0.5, 1, 2, 3] + list(range(4, 16)),
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 3 + ['#990033'] * 11,
        'linestyles': ['dashed', 'dashed'] + ['solid'] * 15,
        'linewidths': [1.1, 1.1, 1.4] + [1.7] * 3 + [2.0] * 11,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Hail Parameter': {
        'title': 'Significant Hail Parameter (SHIP)',
        'plot_type': 'composite_index',
        'var_index': ['ship', 'sig_hail', 'significant_hail'],
        'fallback_type': 'ship',
        'levels': [0.5, 1, 1.5] + list(range(2, 11)),
        'colors': ['#8b4513', '#e68a00', '#e69900'] + _ship_grad,
        'linestyles': ['dashed'] + ['solid'] * 11,
        'linewidths': [0.9, 1.1, 1.2] + [1.6] * 9,
        'smoothing': 1.5
    },
    'SARS Hail Size (in)': {
        'title': 'SARS Hail Size (in)',
        'plot_type': 'composite_index',
        'var_index': ['sars_hail_size', 'sars_size', 'hail_size_sars'],
        'fallback_type': 'sars_size',
        'no_contours': True,
        'fill_self': True,
        'cin_levels': [0.75, 1.00, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00, 10.0],
        'cin_colors': ['#ffffff00', '#ffff00', '#ff0000', '#0000e6', '#1e90ff', '#00bfff', '#00ffff', '#fce4ec'],
        'cin_alpha': 0.85,
        'cin_ticks': [0.75, 1.00, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00],
        'cin_ticklabels': ['0.75', '1.00', '1.75', '2.00', '2.50', '2.75', '3.00', '4.00'],
        'cin_label': 'SARS Hail Size (in)',
        'smoothing': 1.0
    },
    'SARS Sig. Hail Percentage': {
        'title': 'SARS Base Hail % (Contours) & Sig. Hail % (Fill)',
        'plot_type': 'composite_index',
        'var_index': ['sars_hail_prob', 'sars_prob_hail', 'sars_base_hail'],
        'fallback_type': 'sars_base_pct',
        'is_percent': True,
        'levels': [5, 20, 55, 65, 75, 85, 95, 100],
        'colors': ['#800000', '#fa8072'] + _sars_base_grad,
        'linestyles': 'solid',
        'linewidths': [1.2, 1.3] + [1.7] * 6,
        'cin_var': ['sars_sig_hail_prob', 'sars_prob_sig_hail', 'sars_sig_hail'],
        'fallback_cin': 'sars_sig_pct',
        'cin_is_percent': True,
        'cin_levels': [50, 60, 70, 80, 90, 105],
        'cin_colors': ['#008000', '#66ff00', '#ccff00', '#ffcc00', '#cc0000'],
        'cin_alpha': 0.85,
        'cin_ticks': [50, 60, 70, 80, 90, 100],
        'cin_ticklabels': ['50', '60', '70', '80', '90', '100'],
        'cin_label': 'SARS Sig. Hail Probability (%)',
        'smoothing': 1.5
    },
    'Large Hail Parameter': {
        'title': 'Large Hail Parameter (LHP)',
        'plot_type': 'composite_index',
        'var_index': ['lhp', 'large_hail', 'large_hail_param'],
        'fallback_type': 'lhp',
        'levels': list(range(2, 28, 2)),
        'colors': ['#b8860b', '#cc7a00', '#e69900', '#ffcc00', '#ffe600'] + _lhp_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'linewidths': [0.9, 1.1, 1.2, 1.3, 1.4] + [1.7] * 8,
        'smoothing': 1.5
    },
    'Derecho Composite': {
        'title': 'Derecho Composite Parameter (DCP)',
        'plot_type': 'composite_index',
        'var_index': ['dcp', 'derecho_composite', 'derecho'],
        'fallback_type': 'dcp',
        'levels': list(range(1, 21)),
        'colors': ['#ff8c00'] + ['#e63900'] * 19,
        'linestyles': 'solid',
        'linewidths': [1.0] + [1.8] * 19,
        'smoothing': 1.5
    },
    'Craven Brooks Significant Severe': {
        'title': 'Craven-Brooks Significant Severe (x1000 m³/s³)',
        'plot_type': 'composite_index',
        'var_index': ['craven_sigsig', 'cbsigsvr', 'craven_brooks', 'sigsig'],
        'fallback_type': 'craven_sigsig',
        'scale_thousands': True,
        'levels': [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
        'colors': ['#0033ff'] * 3 + ['#ff00ff'] * 2 + ['#ff0000'] * 8,
        'linestyles': 'solid',
        'linewidths': [0.9] * 3 + [1.1] * 2 + [1.8] * 8,
        'fill_self': True,
        'cin_levels': [30, 1000],
        'cin_colors': ['#d2b48c'],
        'cin_alpha': 0.32,
        'cin_ticks': [30],
        'cin_ticklabels': ['> 30'],
        'cin_label': 'Craven-Brooks SigSvr (> 30k m³/s³)',
        'smoothing': 1.5
    },
    'Bulk Richardson Number': {
        'title': 'Bulk Richardson Number (BRN, based on MLCAPE)',
        'plot_type': 'composite_index',
        'var_index': ['brn', 'bulk_rich', 'bulk_richardson'],
        'fallback_type': 'brn',
        'levels': [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 120, 140],
        'colors': ['#b8860b', '#ff0000'] + ['#ff00ff'] * 5 + ['#ff0000'] * 3 + ['#b8860b'] * 3,
        'linestyles': ['dashed'] + ['solid'] * 9 + ['dashed'] * 3,
        'linewidths': [1.1, 1.4] + [1.2] * 5 + [1.4] * 3 + [1.1] * 3,
        'fill_self': True,
        'cin_levels': [10, 50],
        'cin_colors': ['#ff99cc'],
        'cin_alpha': 0.45,
        'cin_ticks': [10, 50],
        'cin_ticklabels': ['10', '50'],
        'cin_label': 'BRN Supercell Regime (10 - 50)',
        'smoothing': 1.5
    },
    'MCS Maintenance': {
        'title': 'MCS Maintenance Parameter',
        'plot_type': 'composite_index',
        'var_index': ['mcsm', 'mcs_maint', 'mcs_maintenance'],
        'fallback_type': 'mcsm',
        'levels': list(range(10, 110, 10)),
        'colors': ['#cc8400'] * 4 + ['#ff0000'] * 6,
        'linestyles': 'solid',
        'linewidths': [1.0] * 4 + [1.7] * 6,
        'smoothing': 2.0
    },
    'Microburst Composite': {
        'title': 'Microburst Composite Parameter',
        'plot_type': 'composite_index',
        'var_index': ['mbcp', 'microburst', 'microburst_composite'],
        'fallback_type': 'mbcp',
        'levels': list(range(1, 11)),
        'colors': ['#8b5a2b'] + ['#e68a00'] * 3 + ['#e60000'] * 6,
        'linestyles': ['dashed'] + ['solid'] * 9,
        'linewidths': [1.0] + [1.1] * 3 + [1.3] * 3 + [2.0] * 3,
        'smoothing': 1.5
    },
    'Enhanced Stretching Potential': {
        'title': 'Enhanced Stretching Potential (ESP)',
        'plot_type': 'composite_index',
        'var_index': ['esp', 'enhanced_stretching'],
        'fallback_type': 'esp',
        'levels': [0.5, 1, 1.5] + list(range(2, 16)),
        'colors': ['#ff8c00', '#ff8c00', '#ff6600'] + ['#e60000'] * 14,
        'linestyles': ['dashed'] + ['solid'] * 16,
        'linewidths': [1.0, 1.1, 1.2] + [1.8] * 14,
        'smoothing': 1.5
    },
    'Sfc - 1km EHI': {
        'title': '0-1km Energy Helicity Index (EHI)',
        'plot_type': 'composite_index',
        'var_index': ['ehi_0_1km', 'ehi1', 'ehi_1km'],
        'fallback_type': 'ehi1',
        'levels': [0.5] + list(range(1, 11)),
        'colors': ['#008000'] + _ehi_grad,
        'linestyles': ['dashed'] + ['solid'] * 10,
        'linewidths': [1.1] + [1.5] * 10,
        'smoothing': 1.5
    },
    'Sfc - 3km EHI': {
        'title': '0-3km Energy Helicity Index (EHI)',
        'plot_type': 'composite_index',
        'var_index': ['ehi_0_3km', 'ehi3', 'ehi_3km'],
        'fallback_type': 'ehi3',
        'levels': [0.5] + list(range(1, 11)),
        'colors': ['#008000'] + _ehi_grad,
        'linestyles': ['dashed'] + ['solid'] * 10,
        'linewidths': [1.1] + [1.5] * 10,
        'smoothing': 1.5
    },
    'Sfc - 3km VGP': {
        'title': '0-3km Vorticity Generation Parameter (VGP) & 0-3km Shear Vectors (kt)',
        'plot_type': 'composite_index',
        'var_index': ['vgp_0_3km', 'vgp3', 'vgp', 'vgp_3km'],
        'fallback_type': 'vgp3',
        'levels': [round(x, 1) for x in np.arange(0.1, 1.1, 0.1)],
        'colors': ['#0077ee'] * 10,
        'linestyles': 'solid',
        'linewidths': [1.4] * 10,
        'wind_u': 'shear_0_3km_u',
        'wind_v': 'shear_0_3km_v',
        'smoothing': 2.0
    },
    'Sfc Vorticity / Sfc - 3km MLCAPE': {
        'title': '0-3km MLCAPE (J/kg, Red), Surface Vorticity (1e-5/s, Blue) & 10m Wind (kt)',
        'plot_type': 'vort_mlcape3',
        'vort_levels': list(range(1, 26)),
        'cape3_levels': list(np.arange(25, 310, 15)),
        'cape3_colors': ['#ff6666'] + ['#e60000'] * 18,
        'cape3_linewidths': [1.0] + [1.6] * 18,
        'vort_smoothing': 4.0,
        'cape_smoothing': 1.5
    },
    'Precipitable Water (in)': {
        'title': 'Precipitable Water (in)',
        'plot_type': 'moisture_field',
        'var_field': ['pwat', 'pwat_400mb', 'precip_water', 'pw'],
        'fallback_type': 'pwat',
        'levels': list(np.round(np.arange(0.1, 3.1, 0.1), 1)),
        'contour_color': 'black',
        'contour_width': 0.95,
        'fill_levels': [1.0, 1.5, 2.0, 5.0],
        'fill_colors': ['#7cfc00', '#00cc00', '#008000'],
        'fill_alpha': 0.55,
        'fill_ticks': [1.0, 1.5, 2.0],
        'fill_ticklabels': ['1.0', '1.5', '2.0'],
        'fill_label': 'Precipitable Water (in)',
        'smoothing': 1.5
    },
    'Precipitable Water & 850mb Moisture Transport': {
        'title': 'Precipitable Water (in) & 850mb Moisture Transport Vectors',
        'plot_type': 'moisture_field',
        'var_field': ['pwat', 'pwat_400mb', 'precip_water', 'pw'],
        'fallback_type': 'pwat',
        'levels': list(np.round(np.arange(0.1, 3.1, 0.1), 1)),
        'contour_color': 'black',
        'contour_width': 0.95,
        'fill_levels': [1.0, 1.5, 2.0, 5.0],
        'fill_colors': ['#7cfc00', '#00cc00', '#008000'],
        'fill_alpha': 0.45,
        'fill_ticks': [1.0, 1.5, 2.0],
        'fill_ticklabels': ['1.0', '1.5', '2.0'],
        'fill_label': 'Precipitable Water (in)',
        'vector_mode': 'quiver_850_mtrans',
        'smoothing': 1.5
    },
    '100mb Mean Mixing Ratio': {
        'title': '100mb Mean Mixing Ratio (g/kg) & Surface Streamlines',
        'plot_type': 'moisture_field',
        'var_field': ['mixr_100mb', 'ml_mixr', 'mean_mixr_100mb', 'mixr_mean_100mb'],
        'fallback_type': 'ml_mixr',
        'levels': [6, 8, 10, 12, 14, 16, 18, 20],
        'contour_color': 'black',
        'contour_width': 1.35,
        'fill_levels': [10, 12, 14, 16, 18, 30],
        'fill_colors': ['#7cfc00', '#00cc00', '#008000', '#ffff00', '#ffcc00'],
        'fill_alpha': 0.65,
        'fill_ticks': [10, 12, 14, 16, 18],
        'fill_ticklabels': ['10', '12', '14', '16', '18'],
        'fill_label': '100mb Mean Mixing Ratio (g/kg)',
        'vector_mode': 'streamlines_sfc',
        'smoothing': 1.5
    },
    'Precipitation Type': {
        'title': 'Precipitation Type (0=RA 1=ZL-/ZR 2=ZR 3=ZR/IP 4=IP- 5=IP 6=IP/SN 7=SN- 8=SN 9=SN+ 10=Uk)',
        'plot_type': 'winter_ptype',
    },
    'Lake Effect Snow 1': {
        'title': 'Boundary-Layer RH (fill, %), Sfc-850mb Temp Diff (°C, Orange) & SBCAPE (J/kg, Red)',
        'plot_type': 'les1',
        'rh_levels': [70, 75, 80, 85, 90, 95],
        'rh_fill_levels': [70, 80, 90, 105],
        'rh_fill_colors': ['#7cfc00', '#00cc00', '#008000'],
        'dt_levels': [10, 12, 14, 16, 18, 20, 22, 24],
        'cape_levels': list(range(50, 1050, 50)),
        'smoothing': 1.5
    },
    'Lake Effect Snow 2': {
        'title': 'Boundary-Layer Wind (kt), Streamlines (Black) & Convergence (1e-5/s, Red)',
        'plot_type': 'les2',
        'conv_levels': list(range(-20, 0, 2)),
        'smoothing': 2.5
    },
    'Snow Squall Parameter': {
        'title': 'Snow Squall Parameter (SNSQ)',
        'plot_type': 'composite_index',
        'var_index': ['snsq', 'snow_squall', 'snow_squall_param'],
        'fallback_type': 'snsq',
        'no_contours': True,
        'fill_self': True,
        'show_max_h': True,
        'cin_levels': [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 20.0],
        'cin_colors': [
            '#084594', '#0077ee', '#00aaff', '#00eeee',
            '#7b68ee', '#9932cc', '#8b008b', '#ff00ff', '#f4a6c0'
        ],
        'cin_alpha': 0.90,
        'cin_ticks': [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        'cin_ticklabels': ['0.1', '0.5', '1.0', '1.5', '2.0', '2.5', '3.0', '4.0', '5.0'],
        'cin_label': 'Snow Squall Parameter',
        'smoothing': 1.5
    },
    'Dendritic Growth Layer Depth & RH': {
        'title': 'Dendritic Layer (-12 to -17°C) Depth (m, Purple) & Mean RH (%, Green/Orange)',
        'plot_type': 'dgz_composite',
        'depth_levels': [600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000],
        'depth_colors': ['#8a2be2'] * 5 + ['#6a0dad'] * 5,
        'depth_linewidths': [0.9, 1.2, 1.2, 1.2, 1.2, 2.1, 2.1, 2.1, 2.1, 2.1],
        'rh_levels': [50, 60, 70, 80, 90],
        'rh_colors': ['#cc7a00', '#cc7a00', '#228b22', '#009900', '#008000'],
        'rh_linewidths': [1.0, 1.0, 1.2, 1.6, 1.8],
        'smoothing': 1.5
    }
}

# =====================================================================================
# SPC STYLE MATCHING (batch 1). Levels and colors read from SPC's own mesoanalysis images
# (archive, 2024-05-21 20Z). Applied on top of PARAMETERS so the originals stay visible above.
# =====================================================================================
SPC_BARB = '#cc8604'   # SPC draws most wind/shear/storm-motion vectors in this goldenrod


def _by_level(levels, breaks):
    """Color for each level from [(upper_bound, color), ...] (first bound the level fits under)."""
    out = []
    for v in levels:
        for upper, col in breaks:
            if v <= upper:
                out.append(col)
                break
    return out


def _spc_set(name, **kw):
    if name in PARAMETERS:
        PARAMETERS[name].update(kw)


# --- CAPE / CIN ---
_cape_lv = [100, 250, 1000, 2000, 3000, 4000, 5000, 6000, 7000]
for _n in ('Surface-Based CAPE & CIN', '100mb Mixed-Layer CAPE & CIN'):
    _spc_set(_n,
             cape_levels=_cape_lv,
             cape_colors=_by_level(_cape_lv, [(250, '#fc6a6c'), (3000, '#ec2e2c'), (5000, '#cc0204'), (1e9, '#8c0204')]),
             cape_linewidths=[0.9 if v < 1000 else 1.7 for v in _cape_lv],
             cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

_dcape_lv = list(range(200, 3100, 100))
_spc_set('Downdraft CAPE & DCIN',
         cape_levels=_dcape_lv,
         cape_colors=_by_level(_dcape_lv, [(700, '#cc8604'), (900, '#ec4204'), (1e9, '#8c0204')]),
         cape_linewidths=[0.9 if v <= 700 else (1.3 if v <= 900 else 1.7) for v in _dcape_lv],
         cape_dynamic_colors=False,
         cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

# --- Lapse rates: blue dashed <=5.5, green 6-6.5, orange 7-7.5, red >=8 with tan hatching ---
_lr_lv = [float(v) for v in np.arange(5.0, 12.5, 0.5)]
for _n, _lw in (('Mid-Level Lapse Rate (700-500mb)', 1.5), ('Low-Level Lapse Rate (0-3km)', 1.0)):
    _spc_set(_n,
             levels=_lr_lv,
             colors=_by_level(_lr_lv, [(5.5, '#04b2ec'), (6.5, '#048a04'), (7.5, '#fc7e04'), (1e9, '#ec2e2c')]),
             linestyles=['dashed' if v <= 5.5 else 'solid' for v in _lr_lv],
             linewidths=_lw,
             hatch_levels=[8.0, 99.0], hatch_colors=['#fca64c'])

# --- LCL: green <=1250 m, black above; hatched 2000/3000/4000 m ---
_lcl_lv = [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000]
_spc_set('100mb Mixed-Layer LCL Height (m)',
         levels=_lcl_lv,
         colors=_by_level(_lcl_lv, [(750, '#048a04'), (1250, '#04ce04'), (1e9, 'black')]),
         linestyles='solid',
         linewidths=[1.7 if v <= 1250 else 0.8 for v in _lcl_lv],
         hatch_levels=[2000, 3000, 4000, 99999], hatch_colors=['#fcd604', '#cc8604', '#8c4624'],
         hatch_legend='LCL Height (m AGL)')

# --- Bulk shear (kt): light blue -> blue -> navy, goldenrod shear vectors ---
def _shear(name, levels, breaks):
    _spc_set(name, levels=levels, colors=_by_level(levels, breaks), linestyles='solid',
             linewidths=[0.9 if c != '#144e8c' else 1.8 for c in _by_level(levels, breaks)], barb_color=SPC_BARB)

_shear('Effective Bulk Shear (kt)', list(range(20, 110, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 1km Shear (kt)', list(range(10, 90, 10)), [(10, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 3km Shear (kt)', list(range(20, 110, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 6km Shear (kt)', list(range(30, 130, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 8km Shear (kt)', list(range(30, 130, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])

# --- Storm-relative winds (kt) ---
_shear('Surface - 2km SR Winds', list(range(15, 105, 5)), [(15, '#1c92fc'), (1e9, '#144e8c')])
_shear('4 - 6km SR Winds', list(range(15, 105, 5)), [(15, '#1c92fc'), (1e9, '#144e8c')])
_shear('9 - 11km SR Winds', [15] + list(range(20, 160, 10)), [(15, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])

# --- SRH ---
_esrh_lv = [50, 100] + list(range(200, 1100, 100))
for _n in ('Effective SRH & Inflow Base', 'Sfc-500m SRH & Inflow Base'):
    _spc_set(_n,
             srh_levels=_esrh_lv, srh_colors=['#144e8c'] * len(_esrh_lv), srh_linestyles='solid',
             srh_linewidths=[1.0] + [1.7] * (len(_esrh_lv) - 1),
             eil_levels=[10, 250, 1000, 6000], eil_colors=['#fcaebc', '#fc6a6c', '#ec2e2c'],
             eil_ticks=[10, 250, 1000], eil_ticklabels=['10', '250', '1000'],
             eil_hatch=True, barb_color='black')
_srh1_lv = [50, 100, 150, 200] + list(range(300, 1100, 100))
_spc_set('Sfc-1km SRH & Inflow Base',
         plot_eil=False,
         srh_levels=_srh1_lv,
         srh_colors=_by_level(_srh1_lv, [(100, '#04b2ec'), (200, '#1c92fc'), (1e9, '#144e8c')]),
         srh_linestyles='solid',
         srh_linewidths=[0.9 if v <= 100 else (1.2 if v <= 200 else 1.8) for v in _srh1_lv],
         barb_color=SPC_BARB)
_srh3_lv = list(range(100, 1300, 100))
_spc_set('Sfc-3km SRH',
         srh_levels=_srh3_lv,
         srh_colors=_by_level(_srh3_lv, [(100, '#04b2ec'), (200, '#1c92fc'), (1e9, '#144e8c')]),
         srh_linestyles='solid',
         srh_linewidths=[0.9 if v <= 100 else (1.2 if v <= 200 else 1.8) for v in _srh3_lv],
         barb_color=SPC_BARB)

# --- Supercell Composite: blue family; muCIN hatched in reds ---
_scp_lv = [1, 2, 4, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50]
_scp_cols = _by_level(_scp_lv, [(1, '#049acc'), (2, '#04b2ec'), (4, '#1c92fc'), (1e9, '#144e8c')])
_scp_lw = [0.8 if v <= 2 else (1.2 if v <= 4 else 1.9) for v in _scp_lv]
_scp_cin = dict(cin_levels=[40, 80, 120, 160, 5000], cin_colors=['#fcaebc', '#fc6a6c', '#ec2e2c', '#8c0204'],
                cin_hatch=True, barb_color=SPC_BARB)
_spc_set('Supercell Composite (Right-Moving)', levels=_scp_lv, colors=_scp_cols, linestyles='solid',
         linewidths=_scp_lw, **_scp_cin)
_spc_set('Supercell Composite (Left-Moving)', levels=[-v for v in reversed(_scp_lv)],
         colors=list(reversed(_scp_cols)), linestyles='solid', linewidths=list(reversed(_scp_lw)), **_scp_cin)

# --- STP (fixed, effective, 0-500m): orange dashed <1, orange 1, red 2-4, dark red 5-9, maroon 10+ ---
_stp_lv = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
for _n in ('Significant Tornado Parameter (Fixed Layer)', 'Significant Tornado Parameter (Effective Layer)',
           'Significant Tornado Parameter (0-500m SRH)'):
    _spc_set(_n, levels=_stp_lv,
             colors=_by_level(_stp_lv, [(1, '#fc7e04'), (4, '#fc0204'), (9, '#cc0204'), (1e9, '#8c0204')]),
             linestyles=['dashed' if v < 1 else 'solid' for v in _stp_lv],
             linewidths=[1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _stp_lv],
             cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_alpha=0.85, barb_color=SPC_BARB)


# --- SPC STYLE MATCHING (batch 2): remaining composite indices ---
# NSTP: orange dashed 0.5, orange 1, red 2+
_nstp_lv = [0.5, 1, 2, 3, 4, 5, 6, 8, 10]
_spc_set('Non-Supercell Tornado Parameter', levels=_nstp_lv,
         colors=_by_level(_nstp_lv, [(1, '#fc7e04'), (1e9, '#fc0204')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _nstp_lv],
         linewidths=[1.0 if v < 1 else (1.3 if v == 1 else 1.8) for v in _nstp_lv])

# VTP: STP-style colors; CIN hatched like SPC's VTP map
_vtp_lv = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]
_spc_set('Violent Tornado Parameter', levels=_vtp_lv,
         colors=_by_level(_vtp_lv, [(1, '#fc7e04'), (4, '#fc0204'), (9, '#cc0204'), (1e9, '#8c0204')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _vtp_lv],
         linewidths=[1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _vtp_lv],
         cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

# SHIP: brown dashed 0.5, goldenrod 1-1.5, yellow 2, red 3-4, magenta 5+
_ship_lv = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]
_spc_set('Significant Hail Parameter', levels=_ship_lv,
         colors=_by_level(_ship_lv, [(0.5, '#8c4624'), (1.5, '#cc8604'), (2, '#fcd604'), (4, '#fc0204'), (1e9, '#fc02fc')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _ship_lv],
         linewidths=[0.9 if v < 2 else 1.7 for v in _ship_lv])

# LHP: goldenrod dashed 4, yellow 8-12, red 16-20, magenta 24+
_lhp_lv = list(range(4, 44, 4))
_spc_set('Large Hail Parameter', levels=_lhp_lv,
         colors=_by_level(_lhp_lv, [(4, '#cc8604'), (12, '#fcd604'), (20, '#fc0204'), (1e9, '#fc02fc')]),
         linestyles=['dashed' if v == 4 else 'solid' for v in _lhp_lv],
         linewidths=[0.9 if v <= 4 else (1.3 if v <= 12 else 1.8) for v in _lhp_lv])

# DCP: thin orange 1, orange-red 2-4, red 6-10, maroon 12+
_dcp_lv = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
_spc_set('Derecho Composite', levels=_dcp_lv,
         colors=_by_level(_dcp_lv, [(1, '#fc7e04'), (4, '#ec4204'), (10, '#cc0204'), (1e9, '#8c0204')]),
         linestyles='solid', linewidths=[0.9 if v == 1 else 1.6 for v in _dcp_lv])

# Craven-Brooks: blue 5-15, magenta 20-25, red 30+ (SPC shows no shading)
_cb = PARAMETERS.get('Craven Brooks Significant Severe', {}).get('levels', [])
_spc_set('Craven Brooks Significant Severe',
         colors=_by_level(_cb, [(15, '#0402fc'), (25, '#fc02fc'), (1e9, '#fc0204')]), fill_self=False)

# BRN: same layout as before, SPC's exact colors and pink shading
_spc_set('Bulk Richardson Number',
         colors=[{'#b8860b': '#cc8604', '#ff0000': '#fc0204', '#ff00ff': '#fc02fc'}.get(c, c)
                 for c in PARAMETERS.get('Bulk Richardson Number', {}).get('colors', [])],
         cin_colors=['#fcaebc'])

# MCS maintenance: goldenrod 10-40, red 50+
_mcs = PARAMETERS.get('MCS Maintenance', {}).get('levels', [])
_spc_set('MCS Maintenance', colors=_by_level(_mcs, [(40, '#cc8604'), (1e9, '#fc0204')]))

# Microburst composite: brown dashed 1, orange 2-4, red 5+
_mb = PARAMETERS.get('Microburst Composite', {}).get('levels', [])
_spc_set('Microburst Composite', colors=_by_level(_mb, [(1, '#8c4624'), (4, '#fc7e04'), (1e9, '#fc0204')]))

# ESP: orange (0.5 dashed) up to 1.5, red 2-4, magenta 5+
_esp = PARAMETERS.get('Enhanced Stretching Potential', {}).get('levels', [])
_spc_set('Enhanced Stretching Potential', colors=_by_level(_esp, [(1.5, '#fc7e04'), (4, '#fc0204'), (1e9, '#fc02fc')]))

# EHI (0-1 and 0-3 km): green dashed 0.5, dark green 1, bright green 2, goldenrod 3+
_ehi_lv = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
for _n in ('Sfc - 1km EHI', 'Sfc - 3km EHI'):
    _spc_set(_n, levels=_ehi_lv,
             colors=_by_level(_ehi_lv, [(0.5, '#04ce04'), (1, '#048a04'), (2, '#04ce04'), (1e9, '#cc8604')]),
             linestyles=['dashed' if v < 1 else 'solid' for v in _ehi_lv],
             linewidths=[0.9 if v <= 1 else 1.8 for v in _ehi_lv])

# VGP: blue contours every 0.1, goldenrod shear vectors
_spc_set('Sfc - 3km VGP', colors=['#1c92fc'] * len(PARAMETERS.get('Sfc - 3km VGP', {}).get('levels', [])),
         barb_color=SPC_BARB)

# 0-3 km MLCAPE (red, every 25 J/kg) + surface vorticity (light blue) + goldenrod winds
_c3 = list(range(25, 325, 25))
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', cape3_levels=_c3, cape3_colors=['#fc0204'] * len(_c3),
         cape3_linewidths=[1.6] * len(_c3), vort_color='#04b2ec', barb_color=SPC_BARB)

# SARS hail size: same bands, SPC's exact colors
_spc_set('SARS Hail Size (in)',
         cin_colors=['#ffffff00', '#fcfe04', '#fc0204', '#0402fc', '#1c92fc', '#04b2ec', '#04eeec', '#fce6dc'])

# SARS sig-hail %: fill in SPC greens/yellow/red; base-% contours dark red / salmon / purple / cyan
_sh = PARAMETERS.get('SARS Sig. Hail Percentage', {}).get('levels', [])
_spc_set('SARS Sig. Hail Percentage',
         colors=_by_level(_sh, [(5, '#8c0204'), (20, '#fc6a6c'), (75, '#8c6acc'), (1e9, '#04eeec')]),
         cin_colors=['#048a04', '#7cfe04', '#ecee04', '#fcd604', '#cc0204'])


# --- SPC STYLE MATCHING (batch 3): surface, upper air, moisture ---
# MSLP: black isobars every 2 hPa with goldenrod 10 m wind barbs
_spc_set('Mean Sea Level Pressure (hPa)', color='black', linewidth=ISOBAR_WIDTH, contour_range=(940, 1072, 2),
         title='MSL Pressure (hPa) & 10m Wind (kt)', sfc_barbs=True, barb_color=SPC_BARB)

# Mixing ratio / theta: hatched MR bands (SPC legend 9/11/13/15/17/20), blue dashed MR lines,
# red theta every 2 K, black surface barbs
_spc_set('Mixing Ratio / Theta',
         mr_levels=[9, 11, 13, 15, 17, 20, 40],
         mr_colors=['#04eeec', '#048a04', '#04ce04', '#7cfe04', '#fcd604', '#fcaebc'],
         mr_hatch=True, mr_contour_levels=list(range(1, 31)), mr_contour_color='#1c92fc',
         theta_color='#fc0204', sfc_barbs=True, barb_color='black',
         title='Theta (K, Red), Mixing Ratio (g/kg) & 10m Wind (kt)')

# Moisture convergence: no fill; black MR every 2 g/kg, red convergence, brown barbs
_spc_set('Moisture Convergence & Mixing Ratio', mr_fill=False, mr_contour_levels=list(range(2, 32, 2)),
         mconv_color='#fc0204', barb_color='#8c4624')

# 850mb: heights black (3 dam), temp dashed red / blue at or below 0, dewpoint green; no isotach shading
_spc_set('850mb Wind Speed (kt)', temp_dynamic_color=True,
         temp_cold_color='#0402fc', temp_warm_color='#fc0204', dwpt_levels=None,
         isotach_levels=[25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 400],
         isotach_colors=['#04eeec', '#1c92fc', '#1c92fc', '#04b2ec', '#04b2ec',
                         '#8c6acc', '#8c6acc', '#942eec', '#942eec', '#8c028c'],
         isotach_outline=None, barb_color=SPC_BARB,
         title='850mb Heights (dam), Temp (°C) & Wind (kt, hatched >= 25 kt)')

# 700mb: same temps; 700-500mb mean RH >= 70% hatched dark green with bright green 70/80/90 lines
_spc_set('700mb Wind Speed (kt)', temp_dynamic_color=True, temp_cold_color='#0402fc', temp_warm_color='#fc0204',
         rh_hatch=True)

# 500mb: temps all red dashed; hatched isotachs 40/60/80/100/120/140 kt
_spc_set('500mb Wind Speed (kt)', temp_dynamic_color=False, temp_warm_color='#fc0204',
         isotach_levels=[40, 60, 80, 100, 120, 140, 400],
         isotach_colors=['#1c92fc', '#04b2ec', '#04eeec', '#8c6acc', '#942eec', '#8c028c'],
         title='500mb Heights (dam), Temp (°C), Isotachs (kt, hatched) & Wind (kt)')

# 300mb: hatched isotachs 60/80/100/120/140/160 kt; magenta divergence
_spc_set('300mb Wind Speed (kt)',
         isotach_levels=[60, 80, 100, 120, 140, 160, 400],
         isotach_colors=['#1c92fc', '#04b2ec', '#04eeec', '#8c6acc', '#942eec', '#8c028c'],
         div_color='#fc02fc',
         title='300mb Heights (dam), Isotachs (kt, hatched), Divergence (1e-5/s) & Wind (kt)')

# Precipitable water: hatched 1.0/1.5/2.0 in. greens; black lines every 0.1 in.
for _n in ('Precipitable Water (in)', 'Precipitable Water & 850mb Moisture Transport'):
    _spc_set(_n, fill_colors=['#7cfe04', '#04ce04', '#048a04'], fill_hatch=True, vector_color='#8c0204')

# 100mb mean mixing ratio: hatched 10-18 g/kg; brown surface streamlines
_spc_set('100mb Mean Mixing Ratio', fill_colors=['#7cfe04', '#04ce04', '#048a04', '#ecee04', '#fcd604'],
         fill_hatch=True, vector_color='#8c4624')


# --- SPC STYLE MATCHING (batch 4): winter (read from SPC archive 2024-01-13 18Z; SNSQ from live) ---
_spc_set('Precipitation Type', ptype_fontsize=8.5, ptype_colors={
    0: '#a4a2a4', 1: '#8c0204', 2: '#ec2e2c', 3: '#ec2e2c', 4: '#942eec', 5: '#942eec',
    6: '#8c6acc', 7: '#04eeec', 8: '#04b2ec', 9: '#04b2ec', 10: '#04b2ec'})
_spc_set('Lake Effect Snow 1', rh_fill_colors=['#7cfe04', '#04ce04', '#048a04'],
         dt_color='#fc7e04', cape_color='#fc0204')
_spc_set('Lake Effect Snow 2', conv_color='#fc0204', barb_color=SPC_BARB)
_spc_set('Snow Squall Parameter', cin_colors=['#144e8c', '#1c92fc', '#04b2ec', '#04eeec',
                                              '#8c6acc', '#942eec', '#8c028c', '#fc02fc', '#fcaebc'])
_dgz_d = PARAMETERS.get('Dendritic Growth Layer Depth & RH', {}).get('depth_levels', [])
_spc_set('Dendritic Growth Layer Depth & RH',
         depth_colors=['#942eec'] * len(_dgz_d), depth_linewidths=[1.1] * len(_dgz_d),
         rh_colors=['#cc8604', '#cc8604', '#04ce04', '#04ce04', '#048a04'],
         rh_fill_hatch=True, rh_fill_color='#048a04')

# --- Readability round 2 ---
_spc_set('Surface Temp, Dewpoint, and PMSL', temp_linewidth=0.55, freeze_linewidth=1.5, dwpt_linewidth=0.9,
         smooth_sigma_km_conus=36.0)
_spc_set('MSLP, Theta-E, & Wind', smooth_sigma_km_conus=36.0)
for _n in ('850mb Wind Speed (kt)', '500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, isotach_outline='#144e8c', isotach_tint=0.35)

# --- Readability round 3: thinner contours, smaller / sparser CONUS barbs ---
for _n in ('500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, conus_barb_thin=1.5)                     # ~1/3 fewer barbs each way on Full CONUS
_spc_set('300mb Wind Speed (kt)', div_linewidth=0.9, div_smoothing=12)
# Nov 29: Composite Indices bundle on the same system; 3CAPE contours on the vorticity/3CAPE map
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', cape3_smooth_km=9.0, cape3_smooth_km_conus=24.0)
# Nov 29: whole Wind Shear bundle on one smoothing system: ~9 km WFO, ~24 km CONUS (halfway on regions)
for _n in ('Effective Bulk Shear (kt)', 'Surface - 1km Shear (kt)', 'Surface - 3km Shear (kt)',
           'Surface - 6km Shear (kt)', 'Surface - 8km Shear (kt)', 'Effective SRH & Inflow Base',
           'Sfc-500m SRH & Inflow Base', 'Sfc-1km SRH & Inflow Base', 'Sfc-3km SRH',
           'Surface - 2km SR Winds', '4 - 6km SR Winds', '9 - 11km SR Winds'):
    _spc_set(_n, smooth_sigma_km=9.0, smooth_sigma_km_conus=24.0)  # 12 grid pts x 3 km = ~36 km (was 6 / ~18 km)
# Nov 29: smooth winds (barbs + isotachs) on the 850/500/300mb maps
for _n in ('850mb Wind Speed (kt)', '500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, wind_smooth_km=9.0, wind_smooth_km_conus=24.0)
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', vort_linewidth=0.7,
         cape3_linewidths=[1.0] * len(PARAMETERS.get('Sfc Vorticity / Sfc - 3km MLCAPE', {}).get('cape3_levels', [])))
_spc_set('Moisture Convergence & Mixing Ratio', mconv_linewidth=0.9)
# Nov 29: SPC colors (navy convergence, green mixing ratio from 10 g/kg, goldenrod barbs), SPC units, smoother
_spc_set('Moisture Convergence & Mixing Ratio',
         title='Surface Moisture Convergence (10^-4 g/kg/s), Mixing Ratio (g/kg) & 10m Wind',
         mconv_color='#144e8c', mconv_linewidth=1.1, mconv_levels=list(range(5, 105, 5)),
         mr_contour_levels=list(range(10, 32, 2)), mr_contour_color='#048a04',
         barb_color=SPC_BARB,
         mconv_input_sigma_pts=5.0,            # ~15 km on wind and moisture before the derivative
         smooth_sigma_km=12.0,                 # final smoothing, WFO views
         smooth_sigma_km_conus=24.0)           # final smoothing, Full CONUS
_spc_set('Mixing Ratio / Theta', theta_linewidth=0.7)
# Nov 29: smoothing like the Theta-E map (raw 3-km theta over terrain is unreadable)
_spc_set('Mixing Ratio / Theta', smooth_sigma_km=12.0, smooth_sigma_km_conus=36.0)
for _n in ('Surface-Based CAPE & CIN', '100mb Mixed-Layer CAPE & CIN'):
    _spc_set(_n, cape_linewidths=[0.6 if v < 1000 else 1.1 for v in PARAMETERS[_n]['cape_levels']])
_spc_set('Mid-Level Lapse Rate (700-500mb)', linewidths=1.0)   # same as low-level lapse rates
_spc_set('100mb Mixed-Layer LCL Height (m)',
         linewidths=[1.1 if v <= 1250 else 0.6 for v in PARAMETERS['100mb Mixed-Layer LCL Height (m)']['levels']])

# Surface vorticity: same smoothing (~12 km), contours from 4 every 2, only near 0-3km CAPE >= 10 J/kg (+15 km buffer)
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', vort_levels=list(range(4, 42, 2)),
         vort_cape_min=10.0, vort_cape_buffer_km=15.0,
         vort_faint_color='#b4b4b4', vort_faint_linewidth=0.4)   # outside the CAPE area: faint gray

PARAMETERS.pop('10m Wind Speed (kt)', None)   # removed from the app

# --- Frontogenesis, temperature advection and 2-hr pressure change (added Nov 2026) ---
# Colors approximate SPC's maps; easy to adjust here.
FGEN_LEVELS = [1, 2, 4, 6, 8, 10, 1000]                      # K/100 km/3 hr
FGEN_COLORS = ['#1c92fc', '#144e8c', '#fc8204', '#048a04', '#7cdc04', '#fcfc04']
TADV_LEVELS = [-1000, -40, -20, -10, -5, 5, 10, 20, 40, 1000]  # 10^-5 C/s
TADV_COLORS = ['#144e8c', '#1c78dc', '#04b2ec', '#04eeec', 'none', '#fcb4b4', '#f47c7c', '#e42c2c', '#b40404']
for _lev, _hrange in ((925, None), (850, None), (700, None)):
    PARAMETERS[f'{_lev}mb Frontogenesis'] = {
        'title': f'{_lev}mb Petterssen Frontogenesis (K/100km/3hr), Heights (m), Temp (°C) & Wind (kt)',
        'plot_type': 'level_diag', 'diag': 'fgen', 'level': _lev,
        'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    }
    PARAMETERS[f'{_lev}mb Temperature Advection'] = {
        'title': f'{_lev}mb Temperature Advection (10^-5 °C/s), Heights (m), Temp (°C) & Wind (kt)',
        'plot_type': 'level_diag', 'diag': 'tadv', 'level': _lev,
        'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    }
PARAMETERS['Surface Frontogenesis'] = {
    'title': 'Surface Petterssen Frontogenesis (K/100km/3hr), Theta (K) & 10m Wind (kt)',
    'plot_type': 'level_diag', 'diag': 'fgen', 'level': 'sfc',
    'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    'theta_color': '#b40404', 'barb_color': SPC_BARB,
}
PARAMETERS['2-hr Surface Pressure Change (mb)'] = {
    'title': '2-hr Surface Pressure Change (mb), MSLP (hPa) & 10m Wind (kt)',
    'plot_type': 'pres_change', 'hours_back': 2,
    'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 18.0,
    'mslp_levels': np.arange(900, 1080, 4), 'barb_color': SPC_BARB,
}

PARAMETERS['Hodographs'] = {
    'title': 'Hodographs (kt), Effective Inflow Layer (fill) & Bunkers Storm Motion',
    'plot_type': 'hodograph',
    'hodo_spacing_km_region': 140.0,   # distance between hodographs on Region views
    'hodo_spacing_km_wfo': 50.0,       # ... and on WFO views
    'hodo_avg_pts_region': 3,          # winds averaged over a (2n+1)^2 box of 3-km points (~21 km)
    'hodo_avg_pts_wfo': 2,             # (~15 km)
    'hodo_min_mucape': 100.0,          # J/kg: SPC plots hodographs only where MUCAPE >= 100
    'hodo_ring_kt': 40.0,              # dashed ring speed
    'hodo_top_m': 9000.0,
    'hodo_show_lfc_line': False,       # SPC's orange dashed "LFC above effective layer" line; off until we know
                                       # exactly what SPC draws (currently RM -> wind at the MU LFC)
    # (top of layer m, color): SPC-style layer colors
    'hodo_layers': [(1000, '#d02fd0'), (3000, '#e00000'), (6000, '#00a800'), (9000, '#e0b800')],
}

SPC_CATEGORIES = {
    'Surface': [
        'Surface Temp, Dewpoint, and PMSL',
        'Mean Sea Level Pressure (hPa)',
        'MSLP, Theta-E, & Wind',
        'Moisture Convergence & Mixing Ratio',
        'Mixing Ratio / Theta',
        '2-hr Surface Pressure Change (mb)',
    ],
    'Upper Air': [
        '850mb Wind Speed (kt)',
        '700mb Wind Speed (kt)',
        '500mb Wind Speed (kt)',
        '300mb Wind Speed (kt)',
        'Surface Frontogenesis',
        '925mb Frontogenesis',
        '850mb Frontogenesis',
        '700mb Frontogenesis',
        '925mb Temperature Advection',
        '850mb Temperature Advection',
        '700mb Temperature Advection',
    ],
    'Thermodynamics': [
        'Surface-Based CAPE & CIN',
        '100mb Mixed-Layer CAPE & CIN',
        'Downdraft CAPE & DCIN',
        'Mid-Level Lapse Rate (700-500mb)',
        'Low-Level Lapse Rate (0-3km)',
        '100mb Mixed-Layer LCL Height (m)',
        '100mb Mean Mixing Ratio',
    ],
    'Wind Shear': [
        'Effective Bulk Shear (kt)',
        'Surface - 1km Shear (kt)',
        'Surface - 3km Shear (kt)',
        'Surface - 6km Shear (kt)',
        'Surface - 8km Shear (kt)',
        'Effective SRH & Inflow Base',
        'Sfc-500m SRH & Inflow Base',
        'Sfc-1km SRH & Inflow Base',
        'Sfc-3km SRH',
        'Surface - 2km SR Winds',
        '4 - 6km SR Winds',
        '9 - 11km SR Winds',
        'Hodographs',
    ],
    'Composite Indices': [
        'Supercell Composite (Right-Moving)',
        'Supercell Composite (Left-Moving)',
        'Significant Tornado Parameter (Fixed Layer)',
        'Significant Tornado Parameter (Effective Layer)',
        'Significant Tornado Parameter (0-500m SRH)',
        'Conditional SigTor Prob. (Eqn. 1)',
        'Conditional SigTor Prob. (Eqn. 2)',
        'Non-Supercell Tornado Parameter',
        'Violent Tornado Parameter',
        'Significant Hail Parameter',
        'SARS Hail Size (in)',
        'SARS Sig. Hail Percentage',
        'Large Hail Parameter',
        'Derecho Composite',
        'Craven Brooks Significant Severe',
        'Bulk Richardson Number',
        'MCS Maintenance',
        'Microburst Composite',
        'Enhanced Stretching Potential',
        'Sfc - 1km EHI',
        'Sfc - 3km EHI',
        'Sfc - 3km VGP',
    ],
    'Multi-Parameter Fields': [
        'Sfc Vorticity / Sfc - 3km MLCAPE',
    ],
    'Heavy Rainfall': [
        'Precipitable Water (in)',
        'Precipitable Water & 850mb Moisture Transport',
    ],
    'Winter Weather': [
        'Precipitation Type',
        'Lake Effect Snow 1',
        'Lake Effect Snow 2',
        'Snow Squall Parameter',
        'Dendritic Growth Layer Depth & RH',
    ]
}


# --- 3D THERMODYNAMIC & WINTER SOLVER HELPERS ---
# --- MEMORY: RUN 3D CALCULATIONS IN STRIPS OF ROWS ---
# On Full CONUS the 3D fallbacks (DCAPE, 0-3km MLCAPE, P-type, SNSQ, DGZ, lake-effect) used to hold
# the whole 3D column (~37 levels x 1.9M points, float64) plus temporaries at once: several GB.
# Each works column-by-column, so running them on strips of rows gives identical results with a
# peak of a few hundred MB. Only one heavy calculation runs at a time.
STRIP_MAX_POINTS = 60_000   # [STREAMLIT-LIMIT] memory: 3D calcs in strips; larger (or whole grid) on a big host


def _mixr_is_g_per_kg(ds_main, z_dim):
    """Decide mixing-ratio units ONCE for the whole domain. The per-function check looks at the
    median of whatever it is handed, which could flip between strips over dry or cold areas."""
    units_attr = str(ds_main['mixr'].attrs.get('units', '')).lower().replace(' ', '')
    if units_attr in ('g/kg', 'gkg-1', 'gkg**-1'):
        return True
    if units_attr in ('kg/kg', 'kgkg-1', 'kgkg**-1'):
        return False
    bottom = int(np.argmax(ds_main[z_dim].values))  # highest pressure = lowest level
    return float(np.nanmedian(ds_main['mixr'].isel({z_dim: bottom}).values)) > 0.1


def _is_background_thread():
    return threading.current_thread().name.startswith('prefetch')


def _yield_to_users(max_wait_s=120.0):
    """Background threads pause here while a user's map is being drawn. Python runs one thread's
    Python code at a time, so a busy background thread slows user maps even at low CPU priority."""
    if not _is_background_thread():
        return
    state, waited = _shared_state(), 0.0
    while state.get('user_renders', 0) > 0 and waited < max_wait_s:
        time.sleep(0.25)
        waited += 0.25


def _in_strips(func, ds_main, z_dim, max_points=STRIP_MAX_POINTS):
    y_dim, x_dim = ds_main['tmpk_2m'].dims[-2:]
    ny, nx = ds_main.sizes[y_dim], ds_main.sizes[x_dim]
    g_per_kg = _mixr_is_g_per_kg(ds_main, z_dim) if 'mixr' in ds_main.data_vars else False

    def _prep(ds_part):
        # Every strip gets kg/kg, so all strips are handled the same way
        return ds_part.assign(mixr=ds_part['mixr'] * 0.001) if g_per_kg else ds_part

    lock = _shared_state()['compute_lock']
    if ny * nx <= max_points:
        _yield_to_users()
        with lock:
            return func(_prep(ds_main), z_dim)
    step = max(1, max_points // nx)
    parts = []
    for r in range(0, ny, step):
        _yield_to_users()        # background work steps aside between strips while someone's map draws
        with lock:               # one strip at a time (memory), so a user's map can get in between strips
            parts.append(func(_prep(ds_main.isel({y_dim: slice(r, r + step)})), z_dim))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate([p[k] for p in parts], axis=0) for k in range(len(parts[0])))
    return np.concatenate(parts, axis=0)


def compute_les1_fields(ds_main, z_dim):
    """Lake Effect Snow 1 fields: BL RH, Sfc-850mb temp difference, SBCAPE (column-by-column)."""
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)

    es_sfc = 6.112 * np.exp(17.67 * (T_sfc - 273.15) / np.maximum(T_sfc - 29.65, 1.0))
    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / np.maximum(Td_sfc - 29.65, 1.0))
    rh_sfc = np.clip((e_sfc / np.maximum(es_sfc, 1e-5)) * 100.0, 0.0, 100.0)

    p_3d = p_1d[:, None, None]
    es_3d = 6.112 * np.exp(17.67 * (T_3d - 273.15) / np.maximum(T_3d - 29.65, 1.0))
    e_3d = (p_3d * q_3d) / (0.62198 + q_3d)
    rh_3d = np.clip((e_3d / np.maximum(es_3d, 1e-5)) * 100.0, 0.0, 100.0)

    in_bl = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
    cnt = np.sum(in_bl, axis=0)
    bl_rh = (rh_sfc + np.sum(np.where(in_bl, rh_3d, 0.0), axis=0)) / (cnt + 1.0)

    target_850 = 850 * 100 if ds_main[z_dim].values[0] > 2000 else 850
    T_850 = ds_main.sel({z_dim: target_850}, method='nearest')['tmpk'].values.astype(np.float64)
    dt_sfc_850 = T_sfc - T_850
    sbcape = np.maximum(ds_main['sb_cape'].values.astype(np.float64), 0.0)
    return bl_rh, dt_sfc_850, sbcape


def compute_bl_wind(ds_main, z_dim):
    """Lowest-100 hPa mean wind (column-by-column)."""
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['uwin'].dims if d != z_dim]
    u_3d = ds_main['uwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    v_3d = ds_main['vwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    u_10m = ds_main['uwin_10m'].values.astype(np.float64)
    v_10m = ds_main['vwin_10m'].values.astype(np.float64)

    p_3d = p_1d[:, None, None]
    in_bl = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
    cnt = np.sum(in_bl, axis=0)
    u_bl = (u_10m + np.sum(np.where(in_bl, u_3d, 0.0), axis=0)) / (cnt + 1.0)
    v_bl = (v_10m + np.sum(np.where(in_bl, v_3d, 0.0), axis=0)) / (cnt + 1.0)
    return u_bl, v_bl


def compute_dcape_3d(ds_main, z_dim):
    Rd, cpd, Lv, eps = 287.058, 1005.7, 2.501e6, 0.62198
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001
    if p_1d[0] < p_1d[-1]:
        p_1d = p_1d[::-1]
        T_3d, q_3d = T_3d[::-1], q_3d[::-1]

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)
    p_3d = p_1d[:, None, None]

    e_3d = np.maximum((p_3d * q_3d) / (eps + q_3d), 1e-5)
    ln_e = np.log(e_3d / 6.112)
    Td_3d = np.minimum((243.5 * ln_e) / (17.67 - ln_e) + 273.15, T_3d)
    TL = 1.0 / (1.0 / np.maximum(Td_3d - 56.0, 1.0) + np.log(np.maximum(T_3d / Td_3d, 1.0)) / 800.0) + 56.0
    theta_e = T_3d * (1000.0 / p_3d) ** (0.2854 * (1.0 - 0.28 * q_3d)) * np.exp(
        q_3d * (1.0 + 0.81 * q_3d) * (3376.0 / TL - 2.54)
    )

    valid_layer = (p_3d <= (p_sfc[None, :, :] - 50.0)) & (p_3d >= (p_sfc[None, :, :] - 450.0))
    min_idx = np.argmin(np.where(valid_layer, theta_e, np.inf), axis=0)
    jj, ii = np.meshgrid(np.arange(T_3d.shape[1]), np.arange(T_3d.shape[2]), indexing='ij')
    p_start = p_1d[min_idx]
    T_start = T_3d[min_idx, jj, ii]
    q_start = q_3d[min_idx, jj, ii]

    Tw = T_start.copy()
    for _ in range(4):
        es_w = 6.112 * np.exp(17.67 * (Tw - 273.15) / (Tw - 29.65))
        qs_w = eps * es_w / np.maximum(p_start - es_w, 1.0)
        des_dT = es_w * (17.67 * 243.5) / ((Tw - 29.65) ** 2)
        dqs_dT = (eps * p_start / (np.maximum(p_start - es_w, 1.0) ** 2)) * des_dT
        Tw = Tw - (cpd * (Tw - T_start) + Lv * (qs_w - q_start)) / (cpd + Lv * dqs_dT)

    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / (Td_sfc - 29.65))
    q_sfc = eps * e_sfc / np.maximum(p_sfc - e_sfc, 1.0)
    Tv_sfc = T_sfc * (1.0 + 0.608 * q_sfc)
    Tv_3d = T_3d * (1.0 + 0.608 * q_3d)

    n_steps = 16
    ln_p_start = np.log(np.minimum(p_start, p_sfc))
    dlnp = (np.log(p_sfc) - ln_p_start) / n_steps
    Tp = Tw.copy()
    dcape = np.zeros_like(p_sfc)

    for step in range(n_steps):
        p_mid = np.exp(ln_p_start + (step + 0.5) * dlnp)
        es_p = 6.112 * np.exp(17.67 * (Tp - 273.15) / (Tp - 29.65))
        qs_p = eps * es_p / np.maximum(p_mid - es_p, 1.0)
        gamma_m = (Rd * Tp + Lv * qs_p) / (cpd + (Lv ** 2 * qs_p * eps) / (Rd * Tp ** 2))
        Tp_mid = Tp + 0.5 * gamma_m * dlnp
        Tp = Tp + gamma_m * dlnp

        es_m = 6.112 * np.exp(17.67 * (Tp_mid - 273.15) / (Tp_mid - 29.65))
        qs_m = eps * es_m / np.maximum(p_mid - es_m, 1.0)
        Tv_parcel = Tp_mid * (1.0 + 0.608 * qs_m)

        idx_hi = np.clip(np.searchsorted(-p_1d, -p_mid), 1, len(p_1d) - 1)
        idx_lo = idx_hi - 1
        p_lo, p_hi = p_1d[idx_lo], p_1d[idx_hi]
        Tv_lo, Tv_hi = Tv_3d[idx_lo, jj, ii], Tv_3d[idx_hi, jj, ii]

        case1 = p_mid > p_lo
        case2 = (~case1) & (p_lo >= p_sfc)
        p_bot = np.where(case1 | case2, p_sfc, p_lo)
        Tv_bot = np.where(case1 | case2, Tv_sfc, Tv_lo)
        p_top = np.where(case1, p_lo, p_hi)
        Tv_top = np.where(case1, Tv_lo, Tv_hi)

        w = np.clip((np.log(p_mid) - np.log(p_bot)) / np.minimum(np.log(p_top) - np.log(p_bot), -1e-6), 0.0, 1.0)
        Tv_env = Tv_bot + w * (Tv_top - Tv_bot)
        dcape += Rd * np.maximum(Tv_env - Tv_parcel, 0.0) * dlnp

    return dcape


def compute_mlcape_0_3km(ds_main, z_dim):
    Rd, cpd, Lv, eps = 287.058, 1005.7, 2.501e6, 0.62198
    kappa = Rd / cpd
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001
    if p_1d[0] < p_1d[-1]:
        p_1d = p_1d[::-1]
        T_3d, q_3d, z_3d = T_3d[::-1], q_3d[::-1], z_3d[::-1]

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)
    sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
    z_sfc = ds_main[sfc_var].values.astype(np.float64) if sfc_var else np.nanmin(z_3d, axis=0)

    p_3d = p_1d[:, None, None]
    theta_3d = T_3d * (1000.0 / p_3d) ** kappa
    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / (Td_sfc - 29.65))
    q_sfc = eps * e_sfc / np.maximum(p_sfc - e_sfc, 1.0)
    theta_sfc = T_sfc * (1000.0 / p_sfc) ** kappa

    in_ml = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
    cnt = np.sum(in_ml, axis=0)
    theta_ml = (theta_sfc + np.sum(np.where(in_ml, theta_3d, 0.0), axis=0)) / (cnt + 1.0)
    q_ml = (q_sfc + np.sum(np.where(in_ml, q_3d, 0.0), axis=0)) / (cnt + 1.0)

    p_start = p_sfc.copy()
    T_start = theta_ml * (p_start / 1000.0) ** kappa
    e_ml = np.maximum((p_start * q_ml) / (eps + q_ml), 1e-5)
    ln_e = np.log(e_ml / 6.112)
    Td_start = np.minimum((243.5 * ln_e) / (17.67 - ln_e) + 273.15, T_start)
    T_lcl = 1.0 / (1.0 / np.maximum(Td_start - 56.0, 1.0) + np.log(np.maximum(T_start / Td_start, 1.0)) / 800.0) + 56.0
    p_lcl = p_start * (T_lcl / T_start) ** (1.0 / kappa)

    z_target = z_sfc + 3000.0
    p_3km = np.full_like(p_sfc, 700.0)
    for k in range(len(p_1d) - 1):
        z_lo, z_hi = z_3d[k], z_3d[k + 1]
        in_bracket = (z_target >= z_lo) & (z_target <= z_hi)
        if np.any(in_bracket):
            frac = (z_target - z_lo) / np.maximum(z_hi - z_lo, 1.0)
            lnp_interp = np.log(p_1d[k]) + frac * (np.log(p_1d[k + 1]) - np.log(p_1d[k]))
            p_3km = np.where(in_bracket, np.exp(lnp_interp), p_3km)
    p_3km = np.minimum(p_3km, p_start - 10.0)

    Tv_sfc = T_sfc * (1.0 + 0.608 * q_sfc)
    Tv_3d = T_3d * (1.0 + 0.608 * q_3d)
    jj, ii = np.meshgrid(np.arange(T_3d.shape[1]), np.arange(T_3d.shape[2]), indexing='ij')

    n_steps = 20
    ln_p_bot = np.log(p_start)
    dlnp = (np.log(p_3km) - ln_p_bot) / n_steps
    Tp = T_start.copy()
    cape_3km = np.zeros_like(p_sfc)

    for step in range(n_steps):
        p_mid = np.exp(ln_p_bot + (step + 0.5) * dlnp)
        saturated = p_mid < p_lcl
        Tp_dry_mid = theta_ml * (p_mid / 1000.0) ** kappa
        Tv_dry = Tp_dry_mid * (1.0 + 0.608 * q_ml)

        Tp_moist_in = np.where(Tp > T_lcl, T_lcl, Tp)
        es_p = 6.112 * np.exp(17.67 * (Tp_moist_in - 273.15) / (Tp_moist_in - 29.65))
        qs_p = eps * es_p / np.maximum(p_mid - es_p, 1.0)
        gamma_m = (Rd * Tp_moist_in + Lv * qs_p) / (cpd + (Lv ** 2 * qs_p * eps) / (Rd * Tp_moist_in ** 2))
        Tp_moist_mid = Tp_moist_in + 0.5 * gamma_m * dlnp
        Tp_moist_next = Tp_moist_in + gamma_m * dlnp

        es_m = 6.112 * np.exp(17.67 * (Tp_moist_mid - 273.15) / (Tp_moist_mid - 29.65))
        qs_m = eps * es_m / np.maximum(p_mid - es_m, 1.0)
        Tv_moist = Tp_moist_mid * (1.0 + 0.608 * qs_m)

        Tp = np.where(saturated, Tp_moist_next, Tp_dry_mid)
        Tv_parcel = np.where(saturated, Tv_moist, Tv_dry)

        idx_hi = np.clip(np.searchsorted(-p_1d, -p_mid), 1, len(p_1d) - 1)
        idx_lo = idx_hi - 1
        p_lo, p_hi = p_1d[idx_lo], p_1d[idx_hi]
        Tv_lo, Tv_hi = Tv_3d[idx_lo, jj, ii], Tv_3d[idx_hi, jj, ii]

        case1 = p_mid > p_lo
        case2 = (~case1) & (p_lo >= p_sfc)
        p_b = np.where(case1 | case2, p_sfc, p_lo)
        Tv_b = np.where(case1 | case2, Tv_sfc, Tv_lo)
        p_t = np.where(case1, p_lo, p_hi)
        Tv_t = np.where(case1, Tv_lo, Tv_hi)

        w = np.clip((np.log(p_mid) - np.log(p_b)) / np.minimum(np.log(p_t) - np.log(p_b), -1e-6), 0.0, 1.0)
        Tv_env = Tv_b + w * (Tv_t - Tv_b)
        cape_3km += Rd * np.maximum(Tv_parcel - Tv_env, 0.0) * (-dlnp)

    return cape_3km


def compute_dgz_depth_and_rh(ds_main, z_dim):
    eps = 0.62198
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001
    if p_1d[0] < p_1d[-1]:
        p_1d = p_1d[::-1]
        T_3d, q_3d, z_3d = T_3d[::-1], q_3d[::-1], z_3d[::-1]

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
    z_sfc = ds_main[sfc_var].values.astype(np.float64) if sfc_var else np.nanmin(z_3d, axis=0)

    p_3d = p_1d[:, None, None]
    T_c = T_3d - 273.15
    es = 6.112 * np.exp(17.67 * T_c / np.maximum(T_3d - 29.65, 1.0))
    e = (p_3d * q_3d) / (eps + q_3d)
    rh_3d = np.clip((e / np.maximum(es, 1e-5)) * 100.0, 0.0, 100.0)

    z_m12 = np.full_like(p_sfc, np.nan)
    z_m17 = np.full_like(p_sfc, np.nan)
    for k in range(len(p_1d) - 1):
        above_sfc = p_1d[k + 1] <= p_sfc
        t0_k, t1_k = T_c[k], T_c[k + 1]
        z0_k, z1_k = z_3d[k], z_3d[k + 1]

        cross12 = above_sfc & np.isnan(z_m12) & (t0_k >= -12.0) & (t1_k <= -12.0)
        if np.any(cross12):
            denom = np.where(np.abs(t1_k - t0_k) > 1e-5, t1_k - t0_k, -1e-5)
            frac = np.clip((-12.0 - t0_k) / denom, 0.0, 1.0)
            z_m12 = np.where(cross12, z0_k + frac * (z1_k - z0_k), z_m12)

        cross17 = above_sfc & np.isnan(z_m17) & (t0_k >= -17.0) & (t1_k <= -17.0)
        if np.any(cross17):
            denom = np.where(np.abs(t1_k - t0_k) > 1e-5, t1_k - t0_k, -1e-5)
            frac = np.clip((-17.0 - t0_k) / denom, 0.0, 1.0)
            z_cand = z0_k + frac * (z1_k - z0_k)
            valid17 = cross17 & (np.isnan(z_m12) | (z_cand >= z_m12))
            z_m17 = np.where(valid17, z_cand, z_m17)

    sfc_below_m12 = np.isnan(z_m12) & (~np.isnan(z_m17)) & (z_m17 > z_sfc)
    z_m12 = np.where(sfc_below_m12, z_sfc, z_m12)
    dgz_depth = np.maximum(z_m17 - z_m12, 0.0)

    in_dgz = (p_3d <= p_sfc[None, :, :]) & (T_c <= -12.0) & (T_c >= -17.0)
    cnt = np.sum(in_dgz, axis=0)
    dgz_rh = np.where(cnt > 0, np.sum(np.where(in_dgz, rh_3d, 0.0), axis=0) / np.maximum(cnt, 1), np.nan)

    if np.any((cnt == 0) & (dgz_depth > 0)):
        z_mid = 0.5 * (z_m12 + z_m17)
        nearest_k = np.argmin(np.abs(z_3d - z_mid[None, :, :]), axis=0)
        jj, ii = np.meshgrid(np.arange(T_3d.shape[1]), np.arange(T_3d.shape[2]), indexing='ij')
        dgz_rh = np.where((cnt == 0) & (dgz_depth > 0), rh_3d[nearest_k, jj, ii], dgz_rh)

    return dgz_depth, dgz_rh


def compute_snsq_3d(ds_main, z_dim):
    Rd, cpd, Lv, eps = 287.058, 1005.7, 2.501e6, 0.62198
    kappa = Rd / cpd
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    u_3d = ds_main['uwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    v_3d = ds_main['vwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001
    if p_1d[0] < p_1d[-1]:
        p_1d = p_1d[::-1]
        T_3d, q_3d, z_3d, u_3d, v_3d = T_3d[::-1], q_3d[::-1], z_3d[::-1], u_3d[::-1], v_3d[::-1]

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)
    u_10m = ds_main['uwin_10m'].values.astype(np.float64)
    v_10m = ds_main['vwin_10m'].values.astype(np.float64)
    sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
    z_sfc = ds_main[sfc_var].values.astype(np.float64) if sfc_var else np.nanmin(z_3d, axis=0)
    z_agl = z_3d - z_sfc[None, :, :]
    p_3d = p_1d[:, None, None]

    es_3d = 6.112 * np.exp(17.67 * (T_3d - 273.15) / np.maximum(T_3d - 29.65, 1.0))
    e_3d = (p_3d * q_3d) / (eps + q_3d)
    rh_3d = np.clip((e_3d / np.maximum(es_3d, 1e-5)) * 100.0, 0.0, 100.0)

    es_sfc = 6.112 * np.exp(17.67 * (T_sfc - 273.15) / np.maximum(T_sfc - 29.65, 1.0))
    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / np.maximum(Td_sfc - 29.65, 1.0))
    rh_sfc = np.clip((e_sfc / np.maximum(es_sfc, 1e-5)) * 100.0, 0.0, 100.0)
    q_sfc = eps * e_sfc / np.maximum(p_sfc - e_sfc, 1.0)
    theta_e_sfc = T_sfc * (1000.0 / p_sfc) ** kappa * np.exp((Lv * q_sfc) / (cpd * T_sfc))

    in_2km = (z_agl > 0.0) & (z_agl <= 2000.0)
    cnt = np.sum(in_2km, axis=0)
    rh_mean_2km = (rh_sfc + np.sum(np.where(in_2km, rh_3d, 0.0), axis=0)) / (cnt + 1.0)
    spd_mean_2km = (np.hypot(u_10m, v_10m) + np.sum(np.where(in_2km, np.hypot(u_3d, v_3d), 0.0), axis=0)) / (cnt + 1.0)

    z_target = z_sfc + 2000.0
    T_2km = np.full_like(p_sfc, np.nan)
    p_2km = np.full_like(p_sfc, np.nan)
    q_2km = np.full_like(p_sfc, np.nan)
    for k in range(len(p_1d) - 1):
        z0, z1 = z_3d[k], z_3d[k + 1]
        in_br = (z_target >= z0) & (z_target <= z1)
        if np.any(in_br):
            f = (z_target - z0) / np.maximum(z1 - z0, 1.0)
            T_2km = np.where(in_br, T_3d[k] + f * (T_3d[k + 1] - T_3d[k]), T_2km)
            q_2km = np.where(in_br, q_3d[k] + f * (q_3d[k + 1] - q_3d[k]), q_2km)
            p_2km = np.where(in_br, np.exp(np.log(p_1d[k]) + f * (np.log(p_1d[k + 1]) - np.log(p_1d[k]))), p_2km)

    theta_e_2km = T_2km * (1000.0 / np.maximum(p_2km, 100.0)) ** kappa * np.exp((Lv * q_2km) / (cpd * np.maximum(T_2km, 150.0)))
    delta_te = theta_e_2km - theta_e_sfc
    snsq = np.maximum((rh_mean_2km - 60.0) / 15.0, 0.0) * np.maximum((4.0 - delta_te) / 4.0, 0.0) * (spd_mean_2km / 9.0)
    return np.where((T_sfc - 273.15) <= 3.0, snsq, 0.0)


def compute_ptype_spc(ds_main, z_dim):
    direct_var = next((v for v in ['ptype', 'wx_type', 'precip_type', 'spc_ptype'] if v in ds_main.data_vars), None)
    if direct_var is not None:
        return np.rint(ds_main[direct_var].values).astype(int)

    mask_keys = {
        'rain': next((v for v in ['crain', 'rain_mask', 'cat_rain'] if v in ds_main.data_vars), None),
        'frzr': next((v for v in ['cfrzr', 'frzr_mask', 'cat_frzr'] if v in ds_main.data_vars), None),
        'icep': next((v for v in ['cicep', 'icep_mask', 'cat_icep'] if v in ds_main.data_vars), None),
        'snow': next((v for v in ['csnow', 'snow_mask', 'cat_snow'] if v in ds_main.data_vars), None),
    }
    if any(mask_keys.values()):
        ny, nx = ds_main['tmpk_2m'].shape
        ptype = np.full((ny, nx), -1, dtype=int)
        r = (ds_main[mask_keys['rain']].values > 0.5) if mask_keys['rain'] else np.zeros((ny, nx), dtype=bool)
        z = (ds_main[mask_keys['frzr']].values > 0.5) if mask_keys['frzr'] else np.zeros((ny, nx), dtype=bool)
        i = (ds_main[mask_keys['icep']].values > 0.5) if mask_keys['icep'] else np.zeros((ny, nx), dtype=bool)
        s = (ds_main[mask_keys['snow']].values > 0.5) if mask_keys['snow'] else np.zeros((ny, nx), dtype=bool)
        ptype = np.where(r, 0, ptype)
        ptype = np.where(s, 7, ptype)
        ptype = np.where(i, 5, ptype)
        ptype = np.where(z, 2, ptype)
        ptype = np.where(z & i, 3, ptype)
        ptype = np.where(i & s, 6, ptype)
        return ptype

    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)

    es_sfc = 6.112 * np.exp(17.67 * (T_sfc - 273.15) / np.maximum(T_sfc - 29.65, 1.0))
    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / np.maximum(Td_sfc - 29.65, 1.0))
    rh_sfc = np.clip((e_sfc / np.maximum(es_sfc, 1e-5)) * 100.0, 0.0, 100.0)
    Tc_sfc = T_sfc - 273.15
    Tw_sfc = (
        Tc_sfc * np.arctan(0.151977 * np.sqrt(rh_sfc + 8.313659))
        + np.arctan(Tc_sfc + rh_sfc) - np.arctan(rh_sfc - 1.676331)
        + 0.00391838 * (rh_sfc ** 1.5) * np.arctan(0.023101 * rh_sfc) - 4.686035
    )

    p_3d = p_1d[:, None, None]
    Tc_3d = T_3d - 273.15
    es_3d = 6.112 * np.exp(17.67 * Tc_3d / np.maximum(T_3d - 29.65, 1.0))
    e_3d = (p_3d * q_3d) / (0.62198 + q_3d)
    rh_3d = np.clip((e_3d / np.maximum(es_3d, 1e-5)) * 100.0, 0.0, 100.0)
    Tw_3d = (
        Tc_3d * np.arctan(0.151977 * np.sqrt(rh_3d + 8.313659))
        + np.arctan(Tc_3d + rh_3d) - np.arctan(rh_3d - 1.676331)
        + 0.00391838 * (rh_3d ** 1.5) * np.arctan(0.023101 * rh_3d) - 4.686035
    )

    above_sfc = p_3d <= p_sfc[None, :, :]
    max_tw_aloft = np.nanmax(np.where(above_sfc, Tw_3d, -99.0), axis=0)
    bl_mask = above_sfc & (p_3d >= (p_sfc[None, :, :] - 150.0))
    bl_n = np.sum(bl_mask & np.isfinite(rh_3d), axis=0)
    bl_rh = np.where(bl_n > 0, np.nansum(np.where(bl_mask, rh_3d, 0.0), axis=0) / np.maximum(bl_n, 1), np.nan)

    ptype = np.full_like(Tw_sfc, -1, dtype=int)
    active = bl_rh >= 70.0
    ptype = np.where(active & (Tw_sfc > 0.5), 0, ptype)
    ptype = np.where(active & (Tw_sfc <= 0.5) & (max_tw_aloft <= 0.5), 7, ptype)
    ptype = np.where(active & (Tw_sfc <= 0.0) & (max_tw_aloft > 1.5), 1, ptype)
    ptype = np.where(active & (Tw_sfc <= 0.0) & (max_tw_aloft > 0.5) & (max_tw_aloft <= 1.5), 5, ptype)
    return ptype


# --- DATA EXTRACTION ---
# --- BELOW-GROUND FILL FOR PRESSURE-LEVEL MAPS ---
# The SFCOA-HRRR file leaves 850/700mb blank wherever that level is underground (most of the West).
# Model pressure-level output used for maps like SPC's normally extrapolates there instead. We do the
# same: start from the nearest level above ground and come down to the target level using a standard
# 6.5 K/km lapse rate (temperature) and the hypsometric equation (height). Winds and moisture take the
# value from that nearest above-ground level. These are not real observations, only continuity.
_LAPSE_EXP = 0.190263          # Rd * 6.5 K/km / g
_RD_OVER_G = 287.05 / 9.80665


def _level_fields_filled(ds_main, z_dim, ds_level, level_hpa):
    names = [n for n in ('tmpk', 'hght', 'uwin', 'vwin', 'mixr') if n in ds_level.data_vars]
    out = {n: ds_level[n].values.astype(np.float64) for n in names}
    if 'tmpk' not in out or 'hght' not in out:
        return out
    need = ~(np.isfinite(out['tmpk']) & np.isfinite(out['hght']))
    if not need.any():
        return out
    p_all = ds_main[z_dim].values.astype(np.float64)
    p_hpa = p_all / 100.0 if np.nanmax(p_all) > 2000 else p_all
    # levels above the target (lower pressure), nearest first
    for k in [int(k) for k in np.argsort(-p_hpa) if p_hpa[k] < level_hpa - 0.5]:
        if not need.any():
            break
        lev_k = ds_main.isel({z_dim: k})
        t_k = lev_k['tmpk'].values.astype(np.float64)
        z_k = lev_k['hght'].values.astype(np.float64)
        use = need & np.isfinite(t_k) & np.isfinite(z_k)
        if not use.any():
            continue
        p_k = p_hpa[k]
        t_new = t_k * (level_hpa / p_k) ** _LAPSE_EXP
        z_new = z_k - _RD_OVER_G * 0.5 * (t_k + t_new) * np.log(level_hpa / p_k)
        out['tmpk'] = np.where(use, t_new, out['tmpk'])
        out['hght'] = np.where(use, z_new, out['hght'])
        for n in ('uwin', 'vwin', 'mixr'):
            if n in out:
                out[n] = np.where(use & ~np.isfinite(out[n]), lev_k[n].values.astype(np.float64), out[n])
        need &= ~use
    return out


_EARTH_R = 6371000.0


def _earth_gradient_fn(lons, lats):
    """Returns grad(f) -> (df/dx east, df/dy north) in per-meter units on the curvilinear grid.
    Uses each point's real east/north spacing, so it matches the earth-relative winds."""
    lon_r = np.deg2rad(np.asarray(lons, dtype=np.float64))
    lat_r = np.deg2rad(np.asarray(lats, dtype=np.float64))
    coslat = np.cos(lat_r)
    dlon_j, dlon_i = np.gradient(lon_r)
    dlat_j, dlat_i = np.gradient(lat_r)
    xe_i = (_EARTH_R * coslat * dlon_i).astype(np.float32); yn_i = (_EARTH_R * dlat_i).astype(np.float32)
    xe_j = (_EARTH_R * coslat * dlon_j).astype(np.float32); yn_j = (_EARTH_R * dlat_j).astype(np.float32)
    det = xe_i * yn_j - xe_j * yn_i
    det = np.where(np.abs(det) < 1.0, np.float32(1.0), det)
    del lon_r, lat_r, coslat, dlon_j, dlon_i, dlat_j, dlat_i

    def grad(f):
        f_j, f_i = np.gradient(np.asarray(f, dtype=np.float32))
        return (f_i * yn_j - f_j * yn_i) / det, (xe_i * f_j - xe_j * f_i) / det
    return grad


DIAG_INPUT_SMOOTH_PTS = 5.0   # ~15 km Gaussian on temperature and wind before taking derivatives


def _fgen_and_tadv(grad, temp, u, v, which):
    """Petterssen frontogenesis (K/100km/3hr) of temp (potential temperature) or
    temperature advection (10^-5 C/s) of temp."""
    s = DIAG_INPUT_SMOOTH_PTS
    t = _smooth(temp, s).astype(np.float32)
    us = _smooth(u, s).astype(np.float32)
    vs = _smooth(v, s).astype(np.float32)
    tx, ty = grad(t)
    if which == 'tadv':
        return -(us * tx + vs * ty) * 1e5
    ux, uy = grad(us)
    vx, vy = grad(vs)
    mag = np.maximum(np.hypot(tx, ty), 1e-12)
    f = -(tx * (tx * ux + ty * vx) + ty * (tx * uy + ty * vy)) / mag
    return f * 1.08e9   # K/m/s -> K/100km/3hr


def get_parameter_data(ds_main, param_key):
    cfg = PARAMETERS[param_key]

    if 'isobaric' in ds_main.dims:
        z_dim = 'isobaric'
    elif 'isobaricInhPa' in ds_main.dims:
        z_dim = 'isobaricInhPa'
    else:
        z_dim = 'pressure'

    if cfg.get('plot_type') == 'hodograph':
        return None, None, {}    # drawn directly from the sounding columns (see _draw_hodographs)

    if cfg.get('plot_type') == 'level_diag':
        grad = _earth_gradient_fn(ds_main.longitude.values, ds_main.latitude.values)
        extra_fields = {}
        if cfg['level'] == 'sfc':
            t2m = ds_main['tmpk_2m'].values.astype(np.float64)
            psfc = ds_main['pres_sfc'].values.astype(np.float64)
            temp = t2m * (100000.0 / psfc) ** 0.2857          # potential temperature (K)
            u = ds_main['uwin_10m'].values.astype(np.float64)
            v = ds_main['vwin_10m'].values.astype(np.float64)
            extra_fields['theta_k'] = temp
        else:
            p_vals = ds_main[z_dim].values.astype(np.float64)
            p_hpa = p_vals / 100.0 if np.nanmax(p_vals) > 2000 else p_vals
            k = int(np.argmin(np.abs(p_hpa - cfg['level'])))
            actual = float(p_hpa[k])
            lv = _level_fields_filled(ds_main, z_dim, ds_main.isel({z_dim: k}), actual)
            u, v = lv['uwin'], lv['vwin']
            temp = lv['tmpk'] * (1000.0 / actual) ** 0.2857 if cfg['diag'] == 'fgen' else lv['tmpk']
            extra_fields['heights_m'] = lv['hght']
            extra_fields['temp_c'] = lv['tmpk'] - 273.15
            if abs(actual - cfg['level']) > 1:
                extra_fields['level_note'] = f" (file has no {cfg['level']}mb; showing {actual:.0f}mb)"
        field = _fgen_and_tadv(grad, temp, u, v, cfg['diag'])
        return field, (u * 1.94384, v * 1.94384), extra_fields

    elif cfg.get('plot_type') == 'pres_change':
        return ((ds_main['pres_msl'].values * 0.01, ds_main['pres_sfc'].values * 0.01),
                (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None)

    elif cfg.get('plot_type') == 'upper_air':
        level = cfg['level']
        target_level = level * 100 if ds_main[z_dim].values[0] > 2000 else level
        ds_level = ds_main.sel({z_dim: target_level}, method='nearest')
        # Fill points where this level is below ground (the SFCOA file leaves them blank), so contours
        # run continuously across the high terrain like SPC's maps.
        lv = _level_fields_filled(ds_main, z_dim, ds_level, level)

        u = lv['uwin'] * cfg['scale']
        v = lv['vwin'] * cfg['scale']
        speed = np.hypot(u, v)

        extra_fields = {}
        if 'height_levels' in cfg:
            extra_fields['heights_dam'] = lv['hght'] / 10.0
        if 'temp_levels' in cfg:
            extra_fields['temp_c'] = lv['tmpk'] - 273.15
        if cfg.get('plot_rh'):
            target_500 = 500 * 100 if ds_main[z_dim].values[0] > 2000 else 500
            ds_500 = ds_main.sel({z_dim: target_500}, method='nearest')
            rh_700 = mpcalc.relative_humidity_from_mixing_ratio(700 * units.hPa, lv['tmpk'] * units.K, lv['mixr']).to('percent')
            rh_500 = mpcalc.relative_humidity_from_mixing_ratio(500 * units.hPa, ds_500['tmpk'].values * units.K, ds_500['mixr'].values).to('percent')
            extra_fields['mean_rh'] = (rh_700.magnitude + rh_500.magnitude) / 2.0
        if cfg.get('dwpt_levels') is not None and 'mixr' in lv:
            q = lv['mixr'].astype(np.float64)
            if _mixr_is_g_per_kg(ds_main, z_dim):
                q = q * 0.001
            e_hpa = np.maximum(level * q / (0.62198 + q), 1e-3)
            ln_e = np.log(e_hpa / 6.112)
            extra_fields['dwpt_c'] = 243.5 * ln_e / (17.67 - ln_e)
        if cfg.get('plot_divergence'):
            u_metric = lv['uwin'] * units('m/s')
            v_metric = lv['vwin'] * units('m/s')
            dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
            div = mpcalc.divergence(u_metric, v_metric, dx=dx, dy=dy) * 1e5
            extra_fields['divergence'] = ndimage.gaussian_filter(div.magnitude, sigma=cfg.get('div_smoothing', 15))  # grid pts (3 km each)

        return speed, (u, v), extra_fields

    elif param_key == '10m Wind Speed (kt)':
        u = ds_main['uwin_10m'].values * cfg['scale']
        v = ds_main['vwin_10m'].values * cfg['scale']
        return np.hypot(u, v), (u, v), None

    elif cfg.get('plot_type') == 'theta_e_composite':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        theta_e = mpcalc.equivalent_potential_temperature(sp, t2m, d2m).to('kelvin')
        mslp = ds_main['pres_msl'].values * 0.01
        return (theta_e.magnitude, mslp), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'sfc_composite':
        t2m_f = (ds_main['tmpk_2m'].values - 273.15) * 9/5 + 32
        d2m_f = (ds_main['dwpk_2m'].values - 273.15) * 9/5 + 32
        mslp = ds_main['pres_msl'].values * 0.01
        return (t2m_f, d2m_f, mslp), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'composite':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        theta = mpcalc.potential_temperature(sp, t2m).to('kelvin')
        mixing_ratio = mpcalc.mixing_ratio_from_relative_humidity(sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)).to('g/kg')
        return (theta.magnitude, mixing_ratio.magnitude), None, None

    elif cfg.get('plot_type') == 'moisture_convergence':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        u_ms = ds_main['uwin_10m'].values * units('m/s')
        v_ms = ds_main['vwin_10m'].values * units('m/s')
        mixing_ratio = mpcalc.mixing_ratio_from_relative_humidity(sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)).to('g/kg')
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        # Smooth wind and moisture first (~15 km) so the derivative isn't taken on 3-km grid noise,
        # then express in SPC's units: 10^-4 g/kg/s (the old 10^-5 scale made every value 10x larger)
        s_in = cfg.get('mconv_input_sigma_pts', 5.0)
        q_s = _smooth(mixing_ratio.magnitude, s_in) * units('g/kg')
        u_s = _smooth(ds_main['uwin_10m'].values, s_in) * units('m/s')
        v_s = _smooth(ds_main['vwin_10m'].values, s_in) * units('m/s')
        mfc = -mpcalc.divergence(u_s * q_s, v_s * q_s, dx=dx, dy=dy).to('g/kg/s').magnitude * 1e4
        return (mixing_ratio.magnitude, mfc), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'shear':
        scale = cfg.get('scale', 1.94384)
        u_candidates = cfg['var_u'] if isinstance(cfg['var_u'], list) else [cfg['var_u']]
        v_candidates = cfg['var_v'] if isinstance(cfg['var_v'], list) else [cfg['var_v']]
        u_var = next((v for v in u_candidates if v in ds_main.data_vars), None)
        v_var = next((v for v in v_candidates if v in ds_main.data_vars), None)

        if u_var is not None and v_var is not None:
            u_kt = ds_main[u_var].values * scale
            v_kt = ds_main[v_var].values * scale
        elif 'srw_layer_m' in cfg:
            z_bot, z_top = cfg['srw_layer_m']
            spatial_dims = [d for d in ds_main['uwin'].dims if d != z_dim]
            u_3d = ds_main['uwin'].transpose(z_dim, *spatial_dims).values
            v_3d = ds_main['vwin'].transpose(z_dim, *spatial_dims).values
            z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values

            sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
            z_sfc = ds_main[sfc_var].values if sfc_var else np.nanmin(z_3d, axis=0)
            z_agl = z_3d - z_sfc[None, :, :]

            in_layer = (z_agl >= z_bot) & (z_agl <= z_top)
            count = np.sum(in_layer, axis=0)
            u_mean = np.where(count > 0, np.nansum(np.where(in_layer, u_3d, 0.0), axis=0) / np.maximum(count, 1), np.nan)
            v_mean = np.where(count > 0, np.nansum(np.where(in_layer, v_3d, 0.0), axis=0) / np.maximum(count, 1), np.nan)

            if np.any(count == 0):
                z_mid = 0.5 * (z_bot + z_top)
                nearest_k = np.argmin(np.abs(z_agl - z_mid), axis=0)
                jj, ii = np.meshgrid(np.arange(u_mean.shape[0]), np.arange(u_mean.shape[1]), indexing='ij')
                u_mean = np.where(count > 0, u_mean, u_3d[nearest_k, jj, ii])
                v_mean = np.where(count > 0, v_mean, v_3d[nearest_k, jj, ii])

            u_kt = (u_mean - ds_main['supercell_right_mover_u'].values) * scale
            v_kt = (v_mean - ds_main['supercell_right_mover_v'].values) * scale
        else:
            raise KeyError(f"Variables {u_candidates} / {v_candidates} not found in dataset.")

        return np.hypot(u_kt, v_kt), (u_kt, v_kt), None

    elif cfg.get('plot_type') == 'cape_cin':
        cape = ds_main[cfg['var_name_cape']].values
        if cfg['var_name_cape'] == 'dcape':
            cape = np.abs(cape)
            if np.nanmax(cape) < 1.0:
                cape = _in_strips(compute_dcape_3d, ds_main, z_dim)
        try:
            cin = np.abs(ds_main[cfg['var_name_cin']].values)
        except KeyError:
            cin = np.zeros_like(cape)
        return (cape, cin), None, None

    elif cfg.get('plot_type') == 'esrh_composite':
        srh_candidates = cfg['var_srh'] if isinstance(cfg['var_srh'], list) else [cfg['var_srh']]
        srh_var = next((v for v in srh_candidates if v in ds_main.data_vars), None)
        if srh_var is None:
            raise KeyError(f"None of {srh_candidates} found in file.")
        srh = ds_main[srh_var].values
        eil_base = ds_main[cfg['var_eil_base']].values if cfg.get('plot_eil', True) else None
        return (srh, eil_base), (ds_main[cfg['var_u']].values * 1.94384, ds_main[cfg['var_v']].values * 1.94384), None

    elif cfg.get('plot_type') == 'composite_index':
        candidates = cfg['var_index'] if isinstance(cfg['var_index'], list) else [cfg['var_index']]
        found_var = next((v for v in candidates if v in ds_main.data_vars), None)

        def _compute_fallback_field(fb_type):
            ebwd = np.hypot(ds_main['effective_shear_u'].values, ds_main['effective_shear_v'].values)
            shr6 = np.hypot(ds_main['shear_0_6km_u'].values, ds_main['shear_0_6km_v'].values)
            mlcape = np.maximum(ds_main['ml_cape'].values, 0.0)
            mucape = np.maximum(ds_main['mu_cape'].values, 0.0)
            sbcape = np.maximum(ds_main['sb_cape'].values, 0.0)
            mlcin = np.abs(ds_main['ml_cinh'].values)
            mucin = np.abs(ds_main['mu_cinh'].values)
            lr75 = np.maximum(ds_main['lapse_rate_700_500hPa'].values, 0.0)
            lr3 = np.maximum(ds_main['lapse_rate_0_3km'].values, 0.0)

            if fb_type in ('scp_right', 'scp_left'):
                cin_term = np.where(mucin <= 40.0, 1.0, 40.0 / np.maximum(mucin, 1e-6))
                ebwd_term = np.where(ebwd < 10.0, 0.0, np.minimum(ebwd / 20.0, 1.5))
                if fb_type == 'scp_right':
                    srh = np.maximum(ds_main['srh_eff'].values, 0.0)
                    return (mucape / 1000.0) * (srh / 50.0) * ebwd_term * cin_term
                else:
                    srh_l_var = next((v for v in ['srh_eff_left', 'srh_0_3km_left'] if v in ds_main.data_vars), None)
                    srh_l = np.minimum(ds_main[srh_l_var].values, 0.0) if srh_l_var else -np.maximum(ds_main['srh_eff'].values, 0.0)
                    return (mucape / 1000.0) * (srh_l / 50.0) * ebwd_term * cin_term

            elif fb_type == 'stp_fixed':
                sblcl = ds_main['sb_lcl_hght_agl'].values
                srh1 = np.maximum(ds_main['srh_0_1km'].values, 0.0)
                lcl_term = np.clip((2000.0 - sblcl) / 1000.0, 0.0, 1.0)
                shr_term = np.where(shr6 < 12.5, 0.0, np.minimum(shr6 / 20.0, 1.5))
                return (sbcape / 1500.0) * lcl_term * (srh1 / 150.0) * shr_term

            elif fb_type in ('stp_eff', 'stp_500m', 'vtp'):
                mllcl = ds_main['ml_lcl_hght_agl'].values
                lcl_term = np.clip((2000.0 - mllcl) / 1000.0, 0.0, 1.0)
                cin_term = np.clip((200.0 - mlcin) / 150.0, 0.0, 1.0)
                ebwd_term = np.where(ebwd < 12.5, 0.0, np.minimum(ebwd / 20.0, 1.5))
                if fb_type == 'stp_500m':
                    srh500_var = next((v for v in ['srh_0_500m', 'esrh_0_500m'] if v in ds_main.data_vars), 'srh_eff')
                    srh_term = np.maximum(ds_main[srh500_var].values, 0.0) / 75.0
                else:
                    srh_term = np.maximum(ds_main['srh_eff'].values, 0.0) / 150.0
                val = (mlcape / 1500.0) * lcl_term * srh_term * ebwd_term * cin_term
                if fb_type == 'vtp':
                    cape3_var = next((v for v in ['cape_0_3km', 'ml_cape_0_3km', 'sb_cape_0_3km'] if v in ds_main.data_vars), None)
                    cape3 = np.maximum(ds_main[cape3_var].values, 0.0) if cape3_var else np.minimum(mlcape * 0.15, 250.0)
                    val = val * (cape3 / 50.0) * (lr3 / 6.5)
                return val

            elif fb_type in ('cprob_1', 'cprob_2'):
                srh1 = np.maximum(ds_main['srh_0_1km'].values, 0.0)
                z = -3.8 + 0.0006 * mlcape + 0.075 * shr6 + 0.006 * srh1 - 0.012 * mlcin
                if fb_type == 'cprob_2':
                    z = z + 1.5e-6 * (mlcape * srh1) - 0.15
                return np.where(mlcape > 50.0, 100.0 / (1.0 + np.exp(-z)), 0.0)

            elif fb_type == 'nstp':
                lr1_var = next((v for v in ['lapse_rate_0_1km', 'lapse_rate_0_3km'] if v in ds_main.data_vars), 'lapse_rate_0_3km')
                lr = np.maximum(ds_main[lr1_var].values, 0.0)
                cape3_var = next((v for v in ['cape_0_3km', 'ml_cape_0_3km', 'sb_cape_0_3km'] if v in ds_main.data_vars), None)
                cape3 = np.maximum(ds_main[cape3_var].values, 0.0) if cape3_var else np.minimum(mlcape * 0.15, 250.0)
                cin_term = np.clip((250.0 - mlcin) / 250.0, 0.0, 1.0)
                shr_term = np.clip((18.0 - shr6) / 18.0, 0.0, 1.0)
                return (lr / 9.0) * (cape3 / 100.0) * cin_term * shr_term

            elif fb_type in ('ship', 'sars_size', 'sars_base_pct', 'sars_sig_pct', 'lhp'):
                target_500 = 500 * 100 if ds_main[z_dim].values[0] > 2000 else 500
                t500_c = ds_main.sel({z_dim: target_500}, method='nearest')['tmpk'].values - 273.15
                t2m = ds_main['tmpk_2m'].values * units.K
                d2m = ds_main['dwpk_2m'].values * units.K
                sp = ds_main['pres_sfc'].values * units.Pa
                mr = mpcalc.mixing_ratio_from_relative_humidity(
                    sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)
                ).to('g/kg').magnitude
                mr_cap = np.clip(mr, 0.0, 13.6)
                shr_cap = np.clip(shr6, 0.0, 27.0)
                t500_term = np.maximum(-t500_c, 5.5)
                ship = (mucape * mr_cap * lr75 * t500_term * shr_cap) / 42000000.0
                ship = np.where(mucape < 1300.0, ship * (mucape / 1300.0), ship)
                ship = np.where(lr75 < 5.8, ship * (lr75 / 5.8), ship)
                if fb_type == 'ship':
                    return ship
                elif fb_type == 'sars_size':
                    return np.where(mucape > 100.0, 0.5 + 1.35 * np.sqrt(np.maximum(ship, 0.0)), 0.0)
                elif fb_type == 'sars_base_pct':
                    return np.where(mucape > 100.0, np.clip(100.0 * (1.0 - np.exp(-0.65 * ship)), 0.0, 100.0), 0.0)
                elif fb_type == 'sars_sig_pct':
                    return np.where(mucape > 100.0, np.clip(100.0 * (1.0 - np.exp(-0.48 * np.maximum(ship - 0.3, 0.0))), 0.0, 100.0), 0.0)
                elif fb_type == 'lhp':
                    return np.where(mucape >= 400.0, (mucape / 2000.0) * (lr75 / 7.0) * (shr6 / 18.0) * 6.0, 0.0)

            elif fb_type in ('dcp', 'mbcp'):
                dcape = np.abs(ds_main['dcape'].values)
                if np.nanmax(dcape) < 1.0:
                    dcape = _in_strips(compute_dcape_3d, ds_main, z_dim)
                if fb_type == 'dcp':
                    u_mean6 = np.hypot(ds_main['uwin_10m'].values + 0.5 * ds_main['shear_0_6km_u'].values,
                                       ds_main['vwin_10m'].values + 0.5 * ds_main['shear_0_6km_v'].values)
                    return (dcape / 980.0) * (mucape / 2000.0) * (shr6 / 20.0) * (u_mean6 / 16.0)
                else:
                    return np.where((sbcape > 100.0) & (lr3 > 6.5),
                                    (sbcape / 2000.0) * (dcape / 800.0) * (lr3 / 7.5) * 4.0, 0.0)

            elif fb_type == 'craven_sigsig':
                return (mlcape * shr6) / 1000.0
            elif fb_type == 'brn':
                return np.where(mlcape >= 50.0, mlcape / (0.5 * np.maximum(shr6, 1.0) ** 2), np.nan)
            elif fb_type == 'mcsm':
                return np.where(mucape > 100.0, (mucape / 1500.0) * (shr6 / 15.0) * 35.0, 0.0)
            elif fb_type == 'esp':
                cape3_var = next((v for v in ['cape_0_3km', 'ml_cape_0_3km', 'sb_cape_0_3km'] if v in ds_main.data_vars), None)
                cape3 = np.maximum(ds_main[cape3_var].values, 0.0) if cape3_var else np.minimum(mlcape * 0.15, 250.0)
                return np.where(lr3 > 7.0, (cape3 / 50.0) * ((lr3 - 7.0) / 1.0), 0.0)
            elif fb_type == 'ehi1':
                return (sbcape * np.maximum(ds_main['srh_0_1km'].values, 0.0)) / 160000.0
            elif fb_type == 'ehi3':
                return (sbcape * np.maximum(ds_main['srh_0_3km'].values, 0.0)) / 160000.0
            elif fb_type == 'vgp3':
                shr3 = np.hypot(ds_main['shear_0_3km_u'].values, ds_main['shear_0_3km_v'].values)
                return np.sqrt(sbcape) * (shr3 / 3000.0)
            elif fb_type == 'snsq':
                return _in_strips(compute_snsq_3d, ds_main, z_dim)

            return np.zeros_like(mlcape)

        idx_val = ds_main[found_var].values.astype(np.float64) if found_var is not None else _compute_fallback_field(cfg.get('fallback_type'))

        if cfg.get('scale_thousands') and np.nanmax(idx_val) > 500.0:
            idx_val = idx_val / 1000.0
        if cfg.get('is_percent') and np.nanmax(idx_val) <= 1.05:
            idx_val = idx_val * 100.0
        if cfg.get('force_negative') and np.nanmax(idx_val) > 0 and np.nanmin(idx_val) >= 0:
            idx_val = -np.abs(idx_val)

        cin_val = None
        if cfg.get('fill_self'):
            cin_val = idx_val.copy()
        elif 'cin_var' in cfg:
            cin_candidates = cfg['cin_var'] if isinstance(cfg['cin_var'], list) else [cfg['cin_var']]
            c_var = next((v for v in cin_candidates if v in ds_main.data_vars), None)
            if c_var is not None:
                cin_val = ds_main[c_var].values.astype(np.float64)
                if not cfg.get('cin_is_percent'):
                    cin_val = np.abs(cin_val)
            elif 'fallback_cin' in cfg:
                cin_val = _compute_fallback_field(cfg['fallback_cin'])
            if cin_val is not None and cfg.get('cin_is_percent') and np.nanmax(cin_val) <= 1.05:
                cin_val = cin_val * 100.0

        wind_tuple = None
        if 'wind_u' in cfg and 'wind_v' in cfg:
            wind_tuple = (ds_main[cfg['wind_u']].values * 1.94384, ds_main[cfg['wind_v']].values * 1.94384)

        return (idx_val, cin_val), wind_tuple, None

    elif cfg.get('plot_type') == 'vort_mlcape3':
        u_ms = ds_main['uwin_10m'].values * units('m/s')
        v_ms = ds_main['vwin_10m'].values * units('m/s')
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        vort_1e5 = (mpcalc.vorticity(u_ms, v_ms, dx=dx, dy=dy) * 1e5).magnitude
        cape3_var = next((v for v in ['ml_cape_0_3km', 'cape_0_3km', 'ml3cape', 'mlcape_0_3km'] if v in ds_main.data_vars), None)
        cape_3km = np.maximum(ds_main[cape3_var].values, 0.0) if cape3_var is not None else _in_strips(compute_mlcape_0_3km, ds_main, z_dim)
        return (vort_1e5, cape_3km), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'moisture_field':
        candidates = cfg['var_field'] if isinstance(cfg['var_field'], list) else [cfg['var_field']]
        found_var = next((v for v in candidates if v in ds_main.data_vars), None)
        fb = cfg.get('fallback_type')

        if found_var is not None:
            field = ds_main[found_var].values.astype(np.float64)
            if fb == 'pwat' and np.nanmedian(field) > 5.0:
                field = field / 25.4
            elif fb == 'ml_mixr' and np.nanmedian(field) < 0.1:
                field = field * 1000.0
        else:
            p_1d = ds_main[z_dim].values.astype(np.float64)
            if p_1d[0] > 2000:
                p_1d = p_1d / 100.0
            spatial_dims = [d for d in ds_main['mixr'].dims if d != z_dim]
            q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
            if np.nanmedian(q_3d) > 0.1:
                q_3d = q_3d * 0.001
            if p_1d[0] < p_1d[-1]:
                p_1d = p_1d[::-1]
                q_3d = q_3d[::-1]

            p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
            t2m = ds_main['tmpk_2m'].values * units.K
            d2m = ds_main['dwpk_2m'].values * units.K
            sp = ds_main['pres_sfc'].values * units.Pa
            q_sfc = mpcalc.mixing_ratio_from_relative_humidity(
                sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)
            ).to('kg/kg').magnitude

            p_3d = p_1d[:, None, None]
            if fb == 'pwat':
                pw_mm = np.zeros_like(p_sfc)
                for k in range(len(p_1d) - 1):
                    p_bot = np.minimum(p_1d[k], p_sfc)
                    p_top = np.minimum(p_1d[k + 1], p_sfc)
                    dp_pa = np.maximum(p_bot - p_top, 0.0) * 100.0
                    pw_mm += (0.5 * (q_3d[k] + q_3d[k + 1]) * dp_pa) / 9.80665
                field = pw_mm / 25.4
            else:
                in_ml = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
                cnt = np.sum(in_ml, axis=0)
                field = ((q_sfc + np.sum(np.where(in_ml, q_3d, 0.0), axis=0)) / (cnt + 1.0)) * 1000.0

        vec_mode = cfg.get('vector_mode')
        vec_data = None
        if vec_mode == 'quiver_850_mtrans':
            target_850 = 850 * 100 if ds_main[z_dim].values[0] > 2000 else 850
            ds_850 = ds_main.sel({z_dim: target_850}, method='nearest')
            q_850 = ds_850['mixr'].values.astype(np.float64)
            if np.nanmedian(q_850) < 0.1:
                q_850 = q_850 * 1000.0
            vec_data = (q_850 * ds_850['uwin'].values, q_850 * ds_850['vwin'].values)
        elif vec_mode == 'streamlines_sfc':
            vec_data = (ds_main['uwin_10m'].values, ds_main['vwin_10m'].values)

        return field, vec_data, None

    elif cfg.get('plot_type') == 'winter_ptype':
        return _in_strips(compute_ptype_spc, ds_main, z_dim), None, None

    elif cfg.get('plot_type') == 'les1':
        return _in_strips(compute_les1_fields, ds_main, z_dim), None, None

    elif cfg.get('plot_type') == 'les2':
        u_bl, v_bl = _in_strips(compute_bl_wind, ds_main, z_dim)
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        div_1e5 = (mpcalc.divergence(u_bl * units('m/s'), v_bl * units('m/s'), dx=dx, dy=dy) * 1e5).magnitude
        return div_1e5, (u_bl, v_bl), None

    elif cfg.get('plot_type') == 'dgz_composite':
        return _in_strips(compute_dgz_depth_and_rh, ds_main, z_dim), None, None

    else:
        return ds_main[cfg['var_name']].values * cfg['scale'], None, None


# --- SHARED DRAWING HELPERS ---
HRRR_DX_KM = 3.0

def _sigma_pts(cfg, wfo, key='smooth_sigma_km'):
    """Gaussian smoothing width in grid points from a width in km (0 = off).
    Full CONUS uses '<key>_conus' when set, since a whole-country view needs smoother lines."""
    km = cfg.get(key, 0.0)
    if wfo == 'Full CONUS':
        km = cfg.get(key + '_conus', km)
    elif is_region(wfo):   # regional view: halfway between WFO and CONUS smoothing
        km = 0.5 * (km + cfg.get(key + '_conus', km))
    return float(km) / HRRR_DX_KM


def _smooth(arr, sigma):
    """NaN-safe Gaussian smoothing; contours from raw 3-km HRRR are noisy and hard to read."""
    arr = np.asarray(arr, dtype=np.float64)
    if sigma <= 0:
        return arr
    nan_mask = ~np.isfinite(arr)
    if not nan_mask.any():
        return ndimage.gaussian_filter(arr, sigma=sigma)
    filled = np.where(nan_mask, 0.0, arr)
    weights = ndimage.gaussian_filter((~nan_mask).astype(np.float64), sigma=sigma)
    out = ndimage.gaussian_filter(filled, sigma=sigma) / np.maximum(weights, 1e-8)
    out[nan_mask] = np.nan
    return out


def _hatched_bands(ax, x, y, z, levels, colors, hatch='////', zorder=1.5, tint_alpha=0.0):
    """SPC-style colored diagonal hatching, one color per band, transparent between lines.
    tint_alpha > 0 adds a see-through fill in a lighter shade of each band's color underneath."""
    if tint_alpha > 0:
        tints = [tuple(0.5 + 0.5 * c for c in mcolors.to_rgb(col)) for col in colors]   # halfway to white
        ax.contourf(x, y, z, levels=levels, colors=tints, alpha=tint_alpha, zorder=zorder - 0.05)
    for lo, hi, col in zip(levels[:-1], levels[1:], colors):
        with matplotlib.rc_context({'hatch.color': col, 'hatch.linewidth': 0.9}):
            cs = ax.contourf(x, y, z, levels=[lo, hi], colors='none', hatches=[hatch], zorder=zorder)
        if hasattr(cs, 'set_hatchcolor'):  # newer Matplotlib
            cs.set_hatchcolor(col)


def _band_legend(fig, ax, levels, colors, label):
    """Solid color-box legend under the map, like SPC's (boxes labeled by their lower bound)."""
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(levels[:len(colors) + 1], cmap.N)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.04, shrink=0.45, aspect=30,
                      ticks=levels[:len(colors)], spacing='uniform', label=label)
    cb.ax.set_xticklabels([str(v) for v in levels[:len(colors)]])
    return cb


def _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len=5.0):
    """10 m wind barbs (kt) for maps that SPC draws with surface wind, when the map's cfg sets 'sfc_barbs'."""
    if not cfg.get('sfc_barbs'):
        return
    try:
        u = _crop(ds_active['uwin_10m'].values) * 1.94384
        v = _crop(ds_active['vwin_10m'].values) * 1.94384
    except Exception:
        return
    ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
             u[::skip_barb, ::skip_barb], v[::skip_barb, ::skip_barb],
             length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6,
             transform=ccrs.PlateCarree(), zorder=3)


# --- CACHED FAST PNG RENDERER (Native Lambert Conformal Grid + Spatial Crop) ---
# SPEEDUP: no ttl. The file path is already part of the cache key, so a new NOMADS cycle gets
# new maps automatically; the old ttl=300 threw away every finished map every 5 minutes.
def _draw_hodographs(ax, ds, wfo, cfg, lons, lats, x_proj, y_proj):
    """Grid of hodographs over the view: 0-9 km winds colored by layer, effective inflow layer shaded,
    Bunkers right/left movers and 0-6 km mean wind. Only where SBCAPE >= hodo_min_sbcape."""
    import warnings
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    region = is_region(wfo)
    spacing_km = cfg['hodo_spacing_km_region'] if region else cfg['hodo_spacing_km_wfo']
    k = cfg['hodo_avg_pts_region'] if region else cfg['hodo_avg_pts_wfo']
    step = max(2, int(round(spacing_km / HRRR_DX_KM)))
    lon_min, lon_max, lat_min, lat_max = WFO_DOMAINS[wfo]
    inset = 0.45 * spacing_km / 111.0
    ny, nx = lats.shape
    RR, CC = np.meshgrid(np.arange(step // 2, ny, step), np.arange(step // 2, nx, step), indexing='ij')
    RR, CC = RR.ravel(), CC.ravel()
    plat, plon = lats[RR, CC], lons[RR, CC]
    keep = ((plon > lon_min + inset) & (plon < lon_max - inset) & (plat > lat_min + inset) & (plat < lat_max - inset)
            & (RR >= k) & (RR < ny - k) & (CC >= k) & (CC < nx - k))
    RR, CC = RR[keep], CC[keep]

    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    z_dim = 'isobaric' if 'isobaric' in ds.dims else ('isobaricInhPa' if 'isobaricInhPa' in ds.dims else 'pressure')
    offs = np.arange(-k, k + 1)
    dR, dC = np.meshgrid(offs, offs, indexing='ij')
    nn = dR.size

    def gather(name, rows, cols):
        """Box-average of a 2D or 3D field around each point. 2D -> (npts,), 3D -> (nz, npts)."""
        if name not in ds:
            return None
        R = (rows[:, None] + dR.ravel()[None, :]).ravel()
        C = (cols[:, None] + dC.ravel()[None, :]).ravel()
        da = ds[name].isel({y_dim: xr.DataArray(R, dims='pt'), x_dim: xr.DataArray(C, dims='pt')})
        if z_dim in da.dims:
            da = da.transpose(z_dim, 'pt')
        v = np.asarray(da.values, dtype=np.float64)
        v = v.reshape(v.shape[:-1] + (rows.size, nn))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(v, axis=-1)

    msg = None
    if RR.size:
        mucape_pts = gather('mu_cape', RR, CC)
        ok = np.nan_to_num(mucape_pts) >= cfg['hodo_min_mucape']
        RR, CC = RR[ok], CC[ok]
    if RR.size == 0:
        msg = f"No hodographs: MUCAPE is below {cfg['hodo_min_mucape']:.0f} J/kg everywhere in this view"
    if msg:
        ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center', fontsize=12, zorder=10,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='#888', boxstyle='round,pad=0.6'))
        return

    # sounding columns at each hodograph point
    p_1d = ds[z_dim].values.astype(np.float64)
    p_1d = p_1d / 100.0 if p_1d.max() > 2000 else p_1d
    U, V, Z, T = (gather(n, RR, CC) for n in ('uwin', 'vwin', 'hght', 'tmpk'))
    q = gather('mixr', RR, CC)
    if q is None:
        q = np.zeros_like(T)
    elif _mixr_is_g_per_kg(ds, z_dim):
        q = q / 1000.0
    g2 = {n: gather(n, RR, CC) for n in ('uwin_10m', 'vwin_10m', 'hght_sfc', 'pres_sfc', 'tmpk_2m', 'dwpk_2m',
                                          'supercell_right_mover_u', 'supercell_right_mover_v',
                                          'supercell_left_mover_u', 'supercell_left_mover_v',
                                          'mu_cape', 'mu_cinh', 'eil_bottom_hght_agl', 'eil_top_hght_agl')}
    psfc = g2['pres_sfc'] / 100.0 if np.nanmax(g2['pres_sfc']) > 2000 else g2['pres_sfc']
    zsfc = g2['hght_sfc'] if g2['hght_sfc'] is not None else np.zeros(RR.size)
    td2 = np.minimum(g2['dwpk_2m'], g2['tmpk_2m'])
    q2 = _EPS * _es_hpa(td2) / np.maximum(psfc - _es_hpa(td2), 1.0)
    col = _Column(p_1d, T, q, Z, U, V, psfc, g2['tmpk_2m'], q2, zsfc, g2['uwin_10m'], g2['vwin_10m'])
    heights = np.arange(0.0, cfg['hodo_top_m'] + 1.0, 250.0)
    uh, vh = map(np.array, zip(*[col.wind_at(h) for h in heights]))          # (nh, npts) m/s
    rmu, rmv = g2['supercell_right_mover_u'], g2['supercell_right_mover_v']
    # Effective inflow layer and the MU parcel's LFC / EL, computed for these columns with the same
    # parcel code everywhere (SFCOA files only carry the layer base).
    nan = np.full(RR.size, np.nan)
    eb = et = mu_el = mu_lfc = nan
    if g2['mu_cape'] is not None and g2['mu_cinh'] is not None:
        eff = fc_derived_core(p_1d, T, q, Z, U, V, psfc, g2['tmpk_2m'], td2, zsfc, g2['uwin_10m'], g2['vwin_10m'],
                              rmu, rmv, g2['mu_cape'], -np.abs(g2['mu_cinh']), parts='eff',
                              left_mover=(rmu, rmv))   # left mover only feeds a field not used here
        eb, et = eff['eil_bottom_hght_agl'], eff['eil_top_hght_agl']
        mu_el, mu_lfc = eff['mu_el_hght_agl'], eff['mu_lfc_hght_agl']
    # Bunkers mean wind (brown square), SPC definition: pressure-weighted mean from the effective inflow
    # base to 65% of the MU equilibrium level height. Without an effective layer: 0-6 km mean.
    m6 = heights <= 6000.0
    mean_u, mean_v = uh[m6].mean(axis=0), vh[m6].mean(axis=0)
    deep = np.isfinite(eb) & np.isfinite(mu_el) & (0.65 * mu_el > eb + 250.0)
    if deep.any():
        frac = np.linspace(0.0, 1.0, 31)[:, None]
        zb, zt = np.where(deep, eb, 0.0), np.where(deep, 0.65 * mu_el, 6000.0)
        lnp_lev = np.broadcast_to(np.log(col.p)[:, None], col.Z.shape)
        su, sv, sp = 0.0, 0.0, 0.0
        for f in frac[:, 0]:
            h = zb + f * (zt - zb)
            u_, v_ = col.wind_at(h)
            (lnp_,) = col.at_height(h, [lnp_lev], [np.log(psfc)])
            w = np.exp(lnp_)
            su, sv, sp = su + w * u_, sv + w * v_, sp + w
        mean_u, mean_v = np.where(deep, su / sp, mean_u), np.where(deep, sv / sp, mean_v)
    if g2['supercell_left_mover_u'] is not None:
        lmu, lmv = g2['supercell_left_mover_u'], g2['supercell_left_mover_v']
    else:
        lmu, lmv = 2 * mean_u - rmu, 2 * mean_v - rmv

    # map placement: rotate earth-relative winds so north points to local map north
    x0, y0 = x_proj[RR, CC], y_proj[RR, CC]
    lon0, lat0 = lons[RR, CC], lats[RR, CC]
    north = PROJECTION.transform_points(ccrs.PlateCarree(), lon0, lat0 + 0.05)
    ang = np.arctan2(north[:, 0] - x0, north[:, 1] - y0)          # clockwise from map +y
    ca, sa = np.cos(ang), np.sin(ang)
    ring_r = 0.40 * spacing_km * 1000.0                              # map meters
    s = ring_r / cfg['hodo_ring_kt']                                 # map meters per kt
    KT = 1.94384

    def to_map(u_ms, v_ms):
        uk, vk = u_ms * KT, v_ms * KT
        return x0 + s * (uk * ca + vk * sa), y0 + s * (-uk * sa + vk * ca)

    hx, hy = to_map(uh, vh)                                          # (nh, npts)
    lw = 1.25 if region else 1.6
    # dashed rings and center crosses
    for i in range(RR.size):
        ax.add_patch(Circle((x0[i], y0[i]), ring_r, fill=False, ls=(0, (3, 3)), lw=0.5, ec='#8c8c8c', zorder=2.6))
    cross = [[(x0[i] - 0.12 * ring_r, y0[i]), (x0[i] + 0.12 * ring_r, y0[i])] for i in range(RR.size)] + \
            [[(x0[i], y0[i] - 0.12 * ring_r), (x0[i], y0[i] + 0.12 * ring_r)] for i in range(RR.size)]
    ax.add_collection(LineCollection(cross, colors='#8c8c8c', linewidths=0.5, zorder=2.6))
    # effective inflow layer: area swept between the right-mover and the hodograph through the layer
    rx, ry = to_map(rmu, rmv)
    polys = []
    has_eil = np.isfinite(eb) & np.isfinite(et) & (et > eb)
    bx, by = to_map(*col.wind_at(np.where(has_eil, eb, 0.0)))
    tx, ty = to_map(*col.wind_at(np.where(has_eil, et, 0.0)))
    for i in np.nonzero(has_eil)[0]:
        sel = (heights > eb[i]) & (heights < et[i])
        polys.append([(rx[i], ry[i]), (bx[i], by[i])] + list(zip(hx[sel, i], hy[sel, i])) + [(tx[i], ty[i])])
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors='#7ec8f0', edgecolors='none', alpha=0.75, zorder=2.8))
    # LFC above the effective inflow layer: orange dashed line from the right-mover to the LFC wind
    lfc_high = np.isfinite(et) & np.isfinite(mu_lfc) & (mu_lfc > et)
    if cfg.get('hodo_show_lfc_line') and lfc_high.any():
        fx, fy = to_map(*col.wind_at(np.where(lfc_high, mu_lfc, 0.0)))
        lines = [[(rx[i], ry[i]), (fx[i], fy[i])] for i in np.nonzero(lfc_high)[0]]
        ax.add_collection(LineCollection(lines, colors='#ff8c00', linewidths=lw * 0.9, linestyles=(0, (3, 2)),
                                         zorder=3.3))
    # hodograph lines colored by layer
    segs, cols = [], []
    for j in range(len(heights) - 1):
        color = next(c for top, c in cfg['hodo_layers'] if heights[j] < top)
        for i in range(RR.size):
            if np.isfinite(hx[j, i]) and np.isfinite(hx[j + 1, i]):
                segs.append([(hx[j, i], hy[j, i]), (hx[j + 1, i], hy[j + 1, i])])
                cols.append(color)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle='round', zorder=3.2))
    # storm motions
    lx, ly = to_map(lmu, lmv)
    mx, my = to_map(mean_u, mean_v)
    ms = 3.2 if region else 4.2
    ax.plot(rx, ry, 'o', color='#e00000', ms=ms, mec='white', mew=0.4, zorder=3.4, linestyle='none')
    ax.plot(lx, ly, 'o', color='#1e5ae6', ms=ms, mec='white', mew=0.4, zorder=3.4, linestyle='none')
    ax.plot(mx, my, 's', mfc='none', mec='#6b2a00', ms=ms * 0.9, mew=0.9, zorder=3.4, linestyle='none')
    handles = [Line2D([], [], color=c, lw=2, label=f"{lo/1000:.0f}-{top/1000:.0f} km")
               for (lo, (top, c)) in zip([0] + [t for t, _ in cfg['hodo_layers'][:-1]], cfg['hodo_layers'])]
    handles += [Line2D([], [], marker='o', color='#e00000', ls='none', label='Bunkers RM'),
                Line2D([], [], marker='o', color='#1e5ae6', ls='none', label='Bunkers LM'),
                Line2D([], [], marker='s', mfc='none', mec='#6b2a00', ls='none', label='Bunkers mean wind'),
                Line2D([], [], color='#7ec8f0', lw=6, alpha=0.75, label='Effective inflow layer')]
    if cfg.get('hodo_show_lfc_line'):
        handles.append(Line2D([], [], color='#ff8c00', ls=(0, (3, 2)), lw=1.5, label='LFC above eff. layer'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.015), ncol=4, fontsize=7,
              frameon=False, handlelength=1.6, columnspacing=1.2, title_fontsize=7,
              title=(f"Dashed ring = {cfg['hodo_ring_kt']:.0f} kt  |  plotted where MUCAPE ≥ {cfg['hodo_min_mucape']:.0f} J/kg  |  "
                     f"winds averaged over ~{(2 * k + 1) * HRRR_DX_KM:.0f} km"))


def _draw_map_png(file_path, parameter, wfo='Full CONUS', show_cwa=True):
    from matplotlib.colors import LinearSegmentedColormap

    t_start = time.perf_counter()
    ds_active, lons, lats, x_proj, y_proj = get_domain_dataset_and_grid(file_path, wfo)
    if os.path.basename(str(file_path)).startswith(FC_PREFIX) and _fc_needs_eff(parameter) \
            and 'srh_eff' not in ds_active.data_vars:
        ds_active, lons, lats, x_proj, y_proj = _fc_with_eff(file_path, wfo)
    data, wind_data, extra_fields = get_parameter_data(ds_active, parameter)
    t_data = time.perf_counter()

    extent = WFO_DOMAINS.get(wfo, [-126.0, -66.0, 23.0, 50.0])
    lon_min, lon_max, lat_min, lat_max = extent

    # Crop 2D grid to the selected sector (+buffer) for 15x faster plotting & zero contour artifacts
    cfg_pre = PARAMETERS[parameter]
    ny, nx = lons.shape
    if wfo == 'Full CONUS':
        r0, r1, c0, c1 = 0, ny, 0, nx
        skip_fill = 4
        skip_barb = int(45 * cfg_pre.get('conus_barb_thin', 1.0))
    else:
        pad = 1.5
        mask = (
            (lons >= lon_min - pad) & (lons <= lon_max + pad) &
            (lats >= lat_min - pad) & (lats <= lat_max + pad)
        )
        if np.any(mask):
            rows, cols = np.where(mask)
            r0, r1 = max(0, rows.min() - 2), min(ny, rows.max() + 3)
            c0, c1 = max(0, cols.min() - 2), min(nx, cols.max() + 3)
        else:
            r0, r1, c0, c1 = 0, ny, 0, nx
        skip_fill = 2 if is_region(wfo) else 1
        skip_barb = max(6, int(min(r1 - r0, c1 - c0) / (20 if is_region(wfo) else 14)))

    barb_len = BARB_LENGTH_CONUS if wfo == 'Full CONUS' else BARB_LENGTH

    def _crop(arr):
        return arr[r0:r1, c0:c1]

    lons_c = _crop(lons)
    lats_c = _crop(lats)
    x_c = _crop(x_proj)
    y_c = _crop(y_proj)

    x_sub = x_c[::skip_fill, ::skip_fill]
    y_sub = y_c[::skip_fill, ::skip_fill]
    lons_sub = lons_c[::skip_fill, ::skip_fill]
    lats_sub = lats_c[::skip_fill, ::skip_fill]

    # Object-oriented Figure (thread/session safe — zero global plt state!)
    fig = Figure(figsize=(10.5, 8.2), dpi=RENDER_DPI)
    ax = fig.add_subplot(1, 1, 1, projection=PROJECTION)
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # MEMORY: fixed 50m detail. Cartopy's default switches to the very large 10m files when zoomed in.
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor=PARAMETERS[parameter].get('ocean_color', OCEAN_COLOR), zorder=1)
    # SPC look: thin red CWA outlines underneath, gray state lines drawn on top of them
    ax.add_feature(cfeature.STATES.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # Coastlines and country borders in the same gray (outlines Mexico; the states layer has no Mexican states)
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # Great Salt Lake and Lake Okeechobee, same gray as the states
    lakes = _near(load_extra_lakes(), lon_min, lon_max, lat_min, lat_max)
    if lakes:
        ax.add_geometries(lakes, ccrs.PlateCarree(), edgecolor=STATE_LINE_COLOR, facecolor='none',
                          linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # U.S. counties: lightest gray, thinnest line, underneath everything else on the base map
    counties = load_county_geometries('20m' if (wfo == 'Full CONUS' or is_region(wfo)) else '5m')
    if wfo != 'Full CONUS':
        counties = _near(counties, lon_min, lon_max, lat_min, lat_max)
    if counties:
        ax.add_geometries(counties, ccrs.PlateCarree(), edgecolor=COUNTY_LINE_COLOR, facecolor='none',
                          linewidth=COUNTY_LINE_WIDTH, zorder=COUNTY_ZORDER)

    if show_cwa and _CWA_GEOMETRY_CACHE is not None:
        if wfo == 'Full CONUS':
            geoms_to_draw = _CWA_GEOMETRY_CACHE
        else:
            # WFO view: outline only the selected office, not its neighbors
            geoms_to_draw = _CWA_BY_DOMAIN.get(wfo)
            if not geoms_to_draw:   # fallback if the office isn't found: old behavior (all nearby outlines)
                bbox_poly = shapely_box(lon_min - 1.0, lat_min - 1.0, lon_max + 1.0, lat_max + 1.0)
                geoms_to_draw = [g for g in _CWA_GEOMETRY_CACHE if g.intersects(bbox_poly)]
        if geoms_to_draw:
            ax.add_geometries(
                geoms_to_draw, ccrs.PlateCarree(),
                edgecolor=CWA_LINE_COLOR, facecolor='none', linewidth=CWA_LINE_WIDTH, alpha=1.0, zorder=CWA_ZORDER
            )

    t_base = time.perf_counter()
    cfg = PARAMETERS[parameter]
    title_note = ''

    # Note: All contour / contourf calls plot directly in native (x_sub, y_sub) Lambert Conformal meters
    # without transform=ccrs.PlateCarree(), preventing Cartopy curvilinear wrap lines!
    if cfg['plot_type'] == 'composite':
        theta, mixing_ratio = data
        sig = _sigma_pts(cfg, wfo)
        mr_sub = _smooth(_crop(mixing_ratio), sig)[::skip_fill, ::skip_fill]
        th_sub = _smooth(_crop(theta), sig)[::skip_fill, ::skip_fill]
        if cfg.get('mr_hatch'):
            _hatched_bands(ax, x_sub, y_sub, mr_sub, cfg['mr_levels'], cfg['mr_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['mr_levels'], cfg['mr_colors'], 'Mixing Ratio (g/kg)')
        else:
            cf_mr = ax.contourf(x_sub, y_sub, mr_sub, levels=cfg['mr_levels'], colors=cfg['mr_colors'], alpha=0.6, zorder=1.5)
            fig.colorbar(cf_mr, ax=ax, orientation='horizontal', pad=0.04, shrink=0.72, label='Mixing Ratio (g/kg)')
        if cfg.get('mr_contour_levels') is not None:
            cs_mrl = ax.contour(x_sub, y_sub, mr_sub, levels=cfg['mr_contour_levels'], colors=cfg.get('mr_contour_color', '#1c92fc'),
                                linestyles='dashed', linewidths=0.9, zorder=1.8)
            ax.clabel(cs_mrl, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        th_c = cfg.get('theta_color', 'red')
        cs_theta = ax.contour(x_sub, y_sub, th_sub, levels=np.arange(240, 360, 2), colors=th_c,
                              linewidths=cfg.get('theta_linewidth', 1.2), zorder=2)
        ax.clabel(cs_theta, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=th_c)
        _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len)

    elif cfg['plot_type'] == 'sfc_composite':
        t2m_f, d2m_f, mslp = data
        u_val, v_val = wind_data
        sig = _sigma_pts(cfg, wfo)
        t_s = _smooth(_crop(t2m_f), sig)[::skip_fill, ::skip_fill]
        td_s = _smooth(_crop(d2m_f), sig)[::skip_fill, ::skip_fill]
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]

        # 1. Hatched dewpoint shading >= 56 F, with SPC-style legend
        _hatched_bands(ax, x_sub, y_sub, td_s, cfg['dwpt_fill_levels'], cfg['dwpt_fill_colors'], zorder=1.5)
        _band_legend(fig, ax, cfg['dwpt_fill_levels'], cfg['dwpt_fill_colors'], 'Dewpoint (°F)')

        # 2. Dewpoint: blue dashed every 4 F
        cs_td = ax.contour(x_sub, y_sub, td_s, levels=cfg['dwpt_levels'], colors=cfg['dwpt_color'],
                           linestyles='dashed', linewidths=cfg.get('dwpt_linewidth', 1.5), zorder=2.0)
        ax.clabel(cs_td, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=cfg['dwpt_color'])

        # 3. Temperature: solid every 5 F, colored by range, plus a bold 32 F line
        cold_max, mild_max = cfg['temp_cold_max'], cfg['temp_mild_max']
        c_cold, c_mild, c_warm = cfg['temp_colors']
        t_levels = list(cfg['temp_levels'])
        t_colors = [c_cold if t <= cold_max else (c_mild if t <= mild_max else c_warm) for t in t_levels]
        cs_t = ax.contour(x_sub, y_sub, t_s, levels=t_levels, colors=t_colors, linewidths=cfg.get('temp_linewidth', 1.0), zorder=2.1)
        ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_frz = ax.contour(x_sub, y_sub, t_s, levels=[32], colors=cfg['freeze_color'], linewidths=cfg.get('freeze_linewidth', 2.6), zorder=2.2)
        ax.clabel(cs_frz, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        # 4. MSLP: black solid every 4 hPa
        cs_mslp = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black', linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_mslp, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        # 5. 10 m wind barbs
        u_c, v_c = _crop(u_val), _crop(v_val)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg['barb_color'], linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'theta_e_composite':
        theta_e, mslp = data
        u_val, v_val = wind_data
        sig = _sigma_pts(cfg, wfo)
        te_s = _smooth(_crop(theta_e), sig)[::skip_fill, ::skip_fill]
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]

        # 1. Theta-E: dashed every 2 K, colored by value like SPC (no fill)
        te_levels = list(cfg['te_levels'])
        def _te_color(v):
            for upper, col in cfg['te_color_breaks']:
                if v <= upper:
                    return col
        te_colors = [_te_color(v) for v in te_levels]
        cs_te = ax.contour(x_sub, y_sub, te_s, levels=te_levels, colors=te_colors,
                           linestyles='dashed', linewidths=1.1, zorder=2.0)
        ax.clabel(cs_te, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        # 2. MSLP: black solid every 2 hPa
        cs_mslp = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black', linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_mslp, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        # 3. 10 m wind barbs
        u_c, v_c = _crop(u_val), _crop(v_val)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg['barb_color'], linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'moisture_convergence':
        mr, mconv = data
        u_val, v_val = wind_data
        if cfg.get('mr_fill', True):
            cf_mr = ax.contourf(x_sub, y_sub, _crop(mr)[::skip_fill, ::skip_fill], levels=cfg['mr_levels'],
                                colors=cfg['mr_colors'], alpha=0.6, zorder=1.5)
            fig.colorbar(cf_mr, ax=ax, orientation='horizontal', pad=0.04, shrink=0.72, label='Mixing Ratio (g/kg)')
        if cfg.get('mr_contour_levels') is not None:
            mr_c = cfg.get('mr_contour_color', 'black')
            cs_mrl = ax.contour(x_sub, y_sub, _smooth(_crop(mr), 1.5)[::skip_fill, ::skip_fill], levels=cfg['mr_contour_levels'],
                                colors=mr_c, linewidths=0.7, zorder=1.8)
            ax.clabel(cs_mrl, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=mr_c)
        mc_c = cfg.get('mconv_color', 'darkblue')
        mconv_s = _smooth(_crop(mconv), _sigma_pts(cfg, wfo))
        cs_mc = ax.contour(x_sub, y_sub, mconv_s[::skip_fill, ::skip_fill], levels=cfg['mconv_levels'],
                           colors=mc_c, linewidths=cfg.get('mconv_linewidth', 1.5), zorder=2)
        ax.clabel(cs_mc, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=mc_c)
        u_c, v_c = _crop(u_val), _crop(v_val)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'custom_contour':
        data_values = _crop(data)
        sigma_val = cfg.get('smoothing', 0)
        if sigma_val > 0:
            nan_mask = np.isnan(data_values)
            if np.any(nan_mask):
                data_values = ndimage.gaussian_filter(np.where(nan_mask, 0.0, data_values), sigma=sigma_val) / np.maximum(
                    ndimage.gaussian_filter(np.where(nan_mask, 0.0, 1.0), sigma=sigma_val), 1e-8)
                data_values[nan_mask] = np.nan
            else:
                data_values = ndimage.gaussian_filter(data_values, sigma=sigma_val)
        if cfg.get('hatch_levels'):
            _hatched_bands(ax, x_sub, y_sub, data_values[::skip_fill, ::skip_fill],
                           cfg['hatch_levels'], cfg['hatch_colors'], zorder=1.5)
            if cfg.get('hatch_legend'):
                _band_legend(fig, ax, cfg['hatch_levels'], cfg['hatch_colors'], cfg['hatch_legend'])
        cs = ax.contour(x_sub, y_sub, data_values[::skip_fill, ::skip_fill], levels=cfg['levels'],
                        colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                        linewidths=cfg.get('linewidths', 1.4), zorder=2)
        ax.clabel(cs, inline=True, fmt=cfg.get('label_fmt', '%g'), fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'shear':
        # Nov 29: always smoothed (km-based, by view); barbs use the same smoothed winds.
        # Effective-layer maps: no effective layer counts as 0, so values taper to 0 at the layer's edge.
        sig = _sigma_pts(cfg, wfo)
        mag_kt = _crop(data)
        if 'Effective' in parameter:
            mag_kt = np.nan_to_num(mag_kt, nan=0.0)
        mag_kt = _smooth(mag_kt, sig)
        u_kt, v_kt = _smooth(_crop(wind_data[0]), sig), _smooth(_crop(wind_data[1]), sig)
        cs = ax.contour(x_sub, y_sub, mag_kt[::skip_fill, ::skip_fill], levels=cfg['levels'],
                        colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                        linewidths=cfg.get('linewidths', 1.4), zorder=2)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'esrh_composite':
        srh, eil_base = data
        u_kt, v_kt = _crop(wind_data[0]), _crop(wind_data[1])
        # Nov 29: same km-based smoothing as the shear maps; barbs smoothed too
        sig = _sigma_pts(cfg, wfo)
        srh_vals = _crop(srh)
        if 'Effective' in parameter:
            srh_vals = np.nan_to_num(srh_vals, nan=0.0)
        srh_vals = _smooth(srh_vals, sig)
        u_kt, v_kt = _smooth(u_kt, sig), _smooth(v_kt, sig)

        if cfg.get('plot_eil', True) and eil_base is not None:
            eil_vals = _crop(eil_base)
            if cfg.get('eil_hatch'):
                _hatched_bands(ax, x_sub, y_sub, eil_vals[::skip_fill, ::skip_fill],
                               cfg['eil_levels'], cfg['eil_colors'], zorder=1.5)
                _band_legend(fig, ax, cfg['eil_levels'], cfg['eil_colors'], 'Effective Inflow Base (m AGL)')
            else:
                cf_eil = ax.contourf(x_sub, y_sub, eil_vals[::skip_fill, ::skip_fill],
                                     levels=cfg['eil_levels'], colors=cfg['eil_colors'], alpha=0.38, zorder=1.5)
                cbar = fig.colorbar(cf_eil, ax=ax, orientation='horizontal', pad=0.04, shrink=0.55,
                                    ticks=cfg.get('eil_ticks', [10, 250, 1000]),
                                    label='Effective Inflow Base (m AGL)')
                cbar.ax.set_xticklabels(cfg.get('eil_ticklabels', ['10', '250', '1000+']))

        cs_srh = ax.contour(x_sub, y_sub, srh_vals[::skip_fill, ::skip_fill], levels=cfg['srh_levels'],
                            colors=cfg['srh_colors'], linestyles=cfg.get('srh_linestyles', 'solid'),
                            linewidths=cfg.get('srh_linewidths', 1.4), zorder=2)
        ax.clabel(cs_srh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'composite_index':
        idx_val, cin_val = data
        # Nov 29: km-based smoothing by view (same convention as the Wind Shear bundle); barbs too
        sig = _sigma_pts(cfg, wfo)
        idx_vals = _smooth(_crop(idx_val), sig)
        idx_sub = idx_vals[::skip_fill, ::skip_fill]

        if cin_val is not None:
            cin_vals = _crop(cin_val)
            if cfg.get('cin_hatch'):
                _hatched_bands(ax, x_sub, y_sub, cin_vals[::skip_fill, ::skip_fill],
                               cfg['cin_levels'], cfg['cin_colors'], zorder=1.5)
                _band_legend(fig, ax, cfg['cin_levels'], cfg['cin_colors'], cfg.get('cin_label', 'CIN (J/kg)'))
            else:
                cf_cin = ax.contourf(x_sub, y_sub, cin_vals[::skip_fill, ::skip_fill],
                                     levels=cfg['cin_levels'], colors=cfg['cin_colors'],
                                     alpha=cfg.get('cin_alpha', 0.42), zorder=1.5)
                cbar = fig.colorbar(cf_cin, ax=ax, orientation='horizontal', pad=0.04, shrink=0.58,
                                    ticks=cfg['cin_ticks'], label=cfg.get('cin_label', 'CIN (J/kg)'))
                cbar.ax.set_xticklabels(cfg['cin_ticklabels'])

        if cfg.get('show_max_h', False):
            local_max = (idx_sub == ndimage.maximum_filter(idx_sub, size=18)) & (idx_sub >= 1.5)
            my, mx = np.where(local_max)
            for r_i, c_i in zip(my, mx):
                lo_v, la_v = lons_sub[r_i, c_i], lats_sub[r_i, c_i]
                if lon_min <= lo_v <= lon_max and lat_min <= la_v <= lat_max:
                    ax.text(lo_v, la_v, f"H\n{idx_sub[r_i, c_i]:.1f}", color='white',
                            fontsize=7.5, fontweight='bold', ha='center', va='center',
                            transform=ccrs.PlateCarree(), zorder=4)

        if not cfg.get('no_contours', False):
            cs_idx = ax.contour(x_sub, y_sub, idx_sub, levels=cfg['levels'],
                                colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                                linewidths=cfg.get('linewidths', 1.4), zorder=2)
            ax.clabel(cs_idx, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE)

        if wind_data is not None:
            u_kt, v_kt = _smooth(_crop(wind_data[0]), sig), _smooth(_crop(wind_data[1]), sig)
            ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                     u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                     length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'vort_mlcape3':
        vort_1e5, cape_3km = data
        u_kt, v_kt = _crop(wind_data[0]), _crop(wind_data[1])
        vort_full = ndimage.gaussian_filter(np.nan_to_num(_crop(vort_1e5), nan=0.0), sigma=cfg.get('vort_smoothing', 4.0))
        cape_full = ndimage.gaussian_filter(np.nan_to_num(_crop(cape_3km), nan=0.0), sigma=cfg.get('cape_smoothing', 1.5))
        # Draw vorticity only where there is some 0-3km CAPE to stretch it (plus a distance buffer for
        # uncertainty in where the CAPE edge is). The vorticity values themselves are untouched.
        thr = cfg.get('vort_cape_min')
        if thr is not None:
            near_cape = cape_full >= thr
            buf_pts = int(round(cfg.get('vort_cape_buffer_km', 0.0) / HRRR_DX_KM))
            if buf_pts > 0:
                near_cape = ndimage.binary_dilation(near_cape, iterations=buf_pts)
            vort_faint = np.where(near_cape, np.nan, vort_full)[::skip_fill, ::skip_fill]
            vort_full = np.where(near_cape, vort_full, np.nan)
            # Vorticity away from CAPE: thin light-gray lines, no labels, kept for boundary awareness
            if cfg.get('vort_faint_color') and np.isfinite(vort_faint).any():
                ax.contour(x_sub, y_sub, vort_faint, levels=cfg['vort_levels'], colors=cfg['vort_faint_color'],
                           linewidths=cfg.get('vort_faint_linewidth', 0.4), zorder=1.9)
        vort_sub = vort_full[::skip_fill, ::skip_fill]
        # Nov 29: 3CAPE contours smoothed ~9 km WFO / ~24 km CONUS (the CAPE mask above keeps its light smoothing)
        cape_sub = _smooth(np.nan_to_num(_crop(cape_3km), nan=0.0),
                           _sigma_pts(cfg, wfo, 'cape3_smooth_km'))[::skip_fill, ::skip_fill]
        cs_vort = ax.contour(x_sub, y_sub, vort_sub, levels=cfg['vort_levels'], colors=cfg.get('vort_color', '#0099ff'), linewidths=cfg.get('vort_linewidth', 1.0), zorder=2)
        ax.clabel(cs_vort, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_cape3 = ax.contour(x_sub, y_sub, cape_sub, levels=cfg['cape3_levels'],
                              colors=cfg['cape3_colors'], linewidths=cfg['cape3_linewidths'], zorder=2.2)
        ax.clabel(cs_cape3, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'moisture_field':
        field_vals = _crop(data)
        sigma_val = cfg.get('smoothing', 0)
        if sigma_val > 0:
            field_vals = ndimage.gaussian_filter(np.nan_to_num(field_vals, nan=0.0), sigma=sigma_val)
        field_sub = field_vals[::skip_fill, ::skip_fill]
        if cfg.get('fill_hatch'):
            _hatched_bands(ax, x_sub, y_sub, field_sub, cfg['fill_levels'], cfg['fill_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['fill_levels'], cfg['fill_colors'], cfg['fill_label'])
        else:
            cf_m = ax.contourf(x_sub, y_sub, field_sub, levels=cfg['fill_levels'],
                               colors=cfg['fill_colors'], alpha=cfg.get('fill_alpha', 0.55), zorder=1.5)
            cbar = fig.colorbar(cf_m, ax=ax, orientation='horizontal', pad=0.04, shrink=0.58,
                                ticks=cfg['fill_ticks'], label=cfg['fill_label'])
            cbar.ax.set_xticklabels(cfg['fill_ticklabels'])
        cs_m = ax.contour(x_sub, y_sub, field_sub, levels=cfg['levels'],
                          colors=cfg.get('contour_color', 'black'), linewidths=cfg.get('contour_width', 1.0), zorder=2)
        ax.clabel(cs_m, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE)

        vec_mode = cfg.get('vector_mode')
        if vec_mode == 'quiver_850_mtrans' and wind_data is not None:
            uq, vq = _crop(wind_data[0]), _crop(wind_data[1])
            skip_q = 45 if wfo == 'Full CONUS' else max(6, skip_barb)
            ax.quiver(lons_c[::skip_q, ::skip_q], lats_c[::skip_q, ::skip_q],
                      uq[::skip_q, ::skip_q], vq[::skip_q, ::skip_q],
                      color=cfg.get('vector_color', '#8b4513'), scale=3200, width=0.0028, headwidth=4.0, headlength=4.5,
                      transform=ccrs.PlateCarree(), zorder=3)
        elif vec_mode == 'streamlines_sfc' and wind_data is not None:
            u_c = np.nan_to_num(_crop(wind_data[0]), nan=0.0)
            v_c = np.nan_to_num(_crop(wind_data[1]), nan=0.0)
            u_rot, v_rot = PROJECTION.transform_vectors(ccrs.PlateCarree(), lons_c, lats_c, u_c, v_c)
            x_1d = np.linspace(x_c.min(), x_c.max(), 110)
            y_1d = np.linspace(y_c.min(), y_c.max(), 110)
            x_reg, y_reg = np.meshgrid(x_1d, y_1d)
            tree = cKDTree(np.column_stack([x_c.ravel(), y_c.ravel()]))
            _, idx = tree.query(np.column_stack([x_reg.ravel(), y_reg.ravel()]), k=1)
            ax.streamplot(x_1d, y_1d, u_rot.ravel()[idx].reshape(x_reg.shape),
                          v_rot.ravel()[idx].reshape(x_reg.shape),
                          density=1.6, color=cfg.get('vector_color', '#8b4513'), linewidth=0.85, arrowsize=1.0, zorder=3)

    elif cfg['plot_type'] == 'winter_ptype':
        ptype = _crop(data)
        step_txt = 28 if wfo == 'Full CONUS' else max(5, int(min(ptype.shape) / 18))
        color_map = cfg.get('ptype_colors') or {
            0: '#888888', 1: '#cc0000', 2: '#cc0000', 3: '#cc0000',
            4: '#9900cc', 5: '#9900cc', 6: '#9900cc',
            7: '#00aadd', 8: '#0066cc', 9: '#0044aa', 10: '#555555'
        }
        for r_i in range(0, ptype.shape[0], step_txt):
            for c_i in range(0, ptype.shape[1], step_txt):
                code = int(ptype[r_i, c_i])
                if 0 <= code <= 10:
                    lo_v, la_v = lons_c[r_i, c_i], lats_c[r_i, c_i]
                    if lon_min <= lo_v <= lon_max and lat_min <= la_v <= lat_max:
                        ax.text(lo_v, la_v, str(code), color=color_map.get(code, '#555555'),
                                fontsize=cfg.get('ptype_fontsize', 8.0),
                                fontweight='normal' if cfg.get('ptype_colors') or code == 0 else 'bold',
                                ha='center', va='center', transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'les1':
        bl_rh, dt_sfc_850, sbcape = data
        sigma_val = cfg.get('smoothing', 1.5)
        rh_s = ndimage.gaussian_filter(np.nan_to_num(_crop(bl_rh), nan=0.0), sigma=sigma_val)[::skip_fill, ::skip_fill]
        dt_s = ndimage.gaussian_filter(np.nan_to_num(_crop(dt_sfc_850), nan=0.0), sigma=sigma_val)[::skip_fill, ::skip_fill]
        cape_s = ndimage.gaussian_filter(np.nan_to_num(_crop(sbcape), nan=0.0), sigma=sigma_val)[::skip_fill, ::skip_fill]
        cf_rh = ax.contourf(x_sub, y_sub, rh_s, levels=cfg['rh_fill_levels'],
                            colors=cfg['rh_fill_colors'], alpha=0.55, zorder=1.5)
        cbar = fig.colorbar(cf_rh, ax=ax, orientation='horizontal', pad=0.04, shrink=0.55,
                            ticks=[70, 80, 90], label='Boundary-Layer RH (%)')
        cbar.ax.set_xticklabels(['70', '80', '90'])
        cs_rh = ax.contour(x_sub, y_sub, rh_s, levels=cfg['rh_levels'],
                           colors='black', linestyles='dotted', linewidths=0.8, zorder=2)
        ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_dt = ax.contour(x_sub, y_sub, dt_s, levels=cfg['dt_levels'], colors=cfg.get('dt_color', '#ff7700'), linewidths=1.4, zorder=2.2)
        ax.clabel(cs_dt, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_cape = ax.contour(x_sub, y_sub, cape_s, levels=cfg['cape_levels'], colors=cfg.get('cape_color', 'red'), linewidths=1.1, zorder=2.4)
        ax.clabel(cs_cape, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'les2':
        div_1e5 = _crop(data)
        u_bl, v_bl = _crop(wind_data[0]), _crop(wind_data[1])
        div_sub = ndimage.gaussian_filter(np.nan_to_num(div_1e5, nan=0.0), sigma=cfg.get('smoothing', 2.5))[::skip_fill, ::skip_fill]
        cs_conv = ax.contour(x_sub, y_sub, div_sub, levels=cfg['conv_levels'], colors=cfg.get('conv_color', 'red'), linewidths=1.2, zorder=2.2)
        ax.clabel(cs_conv, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 (u_bl * 1.94384)[::skip_barb, ::skip_barb], (v_bl * 1.94384)[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=2.5)
        u_c, v_c = np.nan_to_num(u_bl, nan=0.0), np.nan_to_num(v_bl, nan=0.0)
        u_rot, v_rot = PROJECTION.transform_vectors(ccrs.PlateCarree(), lons_c, lats_c, u_c, v_c)
        x_1d = np.linspace(x_c.min(), x_c.max(), 110)
        y_1d = np.linspace(y_c.min(), y_c.max(), 110)
        x_reg, y_reg = np.meshgrid(x_1d, y_1d)
        tree = cKDTree(np.column_stack([x_c.ravel(), y_c.ravel()]))
        _, idx = tree.query(np.column_stack([x_reg.ravel(), y_reg.ravel()]), k=1)
        ax.streamplot(x_1d, y_1d, u_rot.ravel()[idx].reshape(x_reg.shape),
                      v_rot.ravel()[idx].reshape(x_reg.shape),
                      density=1.6, color='black', linewidth=0.85, arrowsize=1.0, zorder=3)

    elif cfg['plot_type'] == 'dgz_composite':
        dgz_depth, dgz_rh = data
        sigma_val = cfg.get('smoothing', 1.5)
        depth_s = ndimage.gaussian_filter(np.nan_to_num(_crop(dgz_depth), nan=0.0), sigma=sigma_val)[::skip_fill, ::skip_fill]
        rh_s = ndimage.gaussian_filter(np.nan_to_num(_crop(dgz_rh), nan=0.0), sigma=sigma_val)[::skip_fill, ::skip_fill]
        if cfg.get('rh_fill_hatch'):
            _hatched_bands(ax, x_sub, y_sub, rh_s, [90, 105], [cfg.get('rh_fill_color', '#048a04')], zorder=1.5)
        else:
            ax.contourf(x_sub, y_sub, rh_s, levels=[90, 105], colors=['#00cc00'], alpha=0.35, zorder=1.5)
        cs_rh = ax.contour(x_sub, y_sub, rh_s, levels=cfg['rh_levels'],
                           colors=cfg['rh_colors'], linewidths=cfg['rh_linewidths'], zorder=2)
        ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_depth = ax.contour(x_sub, y_sub, depth_s, levels=cfg['depth_levels'],
                              colors=cfg['depth_colors'], linewidths=cfg['depth_linewidths'], zorder=2.3)
        ax.clabel(cs_depth, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'contour':
        start, stop, step = cfg['contour_range']
        clevs = np.arange(start, stop, step)
        cs = ax.contour(x_sub, y_sub, _crop(data)[::skip_fill, ::skip_fill], levels=clevs,
                        colors=cfg['color'], linewidths=cfg.get('linewidth', 1.5), zorder=ISOBAR_ZORDER)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE)
        _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len)

    elif cfg['plot_type'] == 'filled':
        start, stop, step = cfg['contour_range']
        clevs = np.arange(start, stop, step)
        data_sub = _crop(data)[::skip_fill, ::skip_fill]
        cf = ax.contourf(x_sub, y_sub, data_sub, levels=clevs, cmap=cfg['cmap'], alpha=0.7, zorder=2)
        fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.04, shrink=0.72, label=cfg['title'])
        cs = ax.contour(x_sub, y_sub, data_sub, levels=clevs, colors='black', linewidths=0.3, alpha=0.5, zorder=2)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='black')
        if wind_data:
            u_c, v_c = _crop(wind_data[0]), _crop(wind_data[1])
            sb = 15 if wfo == 'Full CONUS' else max(4, skip_barb // 2)
            ax.barbs(lons_c[::sb, ::sb], lats_c[::sb, ::sb], u_c[::sb, ::sb], v_c[::sb, ::sb],
                     length=barb_len, color='black', linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'upper_air':
        sig_w = _sigma_pts(cfg, wfo, 'wind_smooth_km')
        u_c, v_c = _smooth(_crop(wind_data[0]), sig_w), _smooth(_crop(wind_data[1]), sig_w)
        if sig_w > 0:
            data = np.asarray(data, dtype=np.float64).copy()
            data[r0:r1, c0:c1] = _smooth(_crop(data), sig_w)   # isotachs from the same smoothed winds' speed
        if cfg.get('plot_rh') and 'mean_rh' in extra_fields:
            rh_sub = _crop(extra_fields['mean_rh'])[::skip_fill, ::skip_fill]
            if cfg.get('rh_hatch'):
                _hatched_bands(ax, x_sub, y_sub, rh_sub, [70, 101], ['#048a04'], zorder=1.5)
                _band_legend(fig, ax, [70, 101], ['#048a04'], '700-500mb Mean RH (%)')
                cs_rh = ax.contour(x_sub, y_sub, rh_sub, levels=[70, 80, 90], colors='#04ce04', linewidths=1.2, zorder=2.2)
                ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#04ce04')
            else:
                ax.contourf(x_sub, y_sub, rh_sub, levels=[70, 100], colors=['#a1d99b'], alpha=0.5, zorder=2)
                cs_rh = ax.contour(x_sub, y_sub, rh_sub, levels=[70], colors='darkgreen', linewidths=1.2, zorder=2.2)
                ax.clabel(cs_rh, inline=True, fmt='70%% RH', fontsize=CONTOUR_LABEL_SIZE, colors='darkgreen')
        elif cfg.get('isotach_levels'):
            # SPC style: hatched isotach bands + legend, thin navy outlines
            speed_sub = _crop(data)[::skip_fill, ::skip_fill]
            _hatched_bands(ax, x_sub, y_sub, speed_sub, cfg['isotach_levels'], cfg['isotach_colors'], zorder=1.5,
                           tint_alpha=cfg.get('isotach_tint', 0.0))
            _band_legend(fig, ax, cfg['isotach_levels'], cfg['isotach_colors'], 'Isotachs (kt)')
            if cfg.get('isotach_outline', '#144e8c'):
                ax.contour(x_sub, y_sub, speed_sub, levels=cfg['isotach_levels'][:-1],
                           colors=cfg.get('isotach_outline', '#144e8c'), linewidths=0.6, zorder=1.6)
        elif cfg.get('speed_fill', True):
            speed_sub = _crop(data)[::skip_fill, ::skip_fill]
            start, stop, step = cfg['contour_range']
            clevs = np.arange(start, stop, step)
            cf = ax.contourf(x_sub, y_sub, speed_sub, levels=clevs, cmap=cfg['cmap'], alpha=0.7, zorder=2)
            fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.04, shrink=0.72, label=cfg['title'])
            cs = ax.contour(x_sub, y_sub, speed_sub, levels=clevs, colors='black', linewidths=0.3, alpha=0.5, zorder=2)
            ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='black')

        if 'height_levels' in cfg and 'heights_dam' in extra_fields:
            hght_sub = ndimage.gaussian_filter(_crop(extra_fields['heights_dam']), sigma=3)[::skip_fill, ::skip_fill]
            cs_h = ax.contour(x_sub, y_sub, hght_sub, levels=cfg['height_levels'], colors='black', linewidths=HEIGHT_LINE_WIDTH, zorder=ISOBAR_ZORDER)
            ax.clabel(cs_h, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        if 'temp_levels' in cfg and 'temp_c' in extra_fields:
            temp_sub = ndimage.gaussian_filter(_crop(extra_fields['temp_c']), sigma=3)[::skip_fill, ::skip_fill]
            t_levels = cfg['temp_levels']
            cold_c, warm_c = cfg.get('temp_cold_color', 'blue'), cfg.get('temp_warm_color', 'red')
            t_colors = [cold_c if t <= 0 else warm_c for t in t_levels] if cfg.get('temp_dynamic_color') else warm_c
            cs_t = ax.contour(x_sub, y_sub, temp_sub, levels=t_levels, colors=t_colors, linestyles='dashed', linewidths=1.0, zorder=2.5)
            ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        if cfg.get('dwpt_levels') is not None and 'dwpt_c' in extra_fields:
            td_sub = ndimage.gaussian_filter(_crop(extra_fields['dwpt_c']), sigma=3)[::skip_fill, ::skip_fill]
            cs_td = ax.contour(x_sub, y_sub, td_sub, levels=cfg['dwpt_levels'], colors=cfg.get('dwpt_color', '#048a04'),
                               linewidths=1.0, zorder=2.5)
            ax.clabel(cs_td, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        if 'plot_divergence' in cfg and 'divergence' in extra_fields:
            div_sub = _crop(extra_fields['divergence'])[::skip_fill, ::skip_fill]
            div_c = cfg.get('div_color', 'magenta')
            cs_d = ax.contour(x_sub, y_sub, div_sub, levels=cfg['div_levels'], colors=div_c,
                              linewidths=cfg.get('div_linewidth', 1.5), zorder=2.5)
            ax.clabel(cs_d, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=div_c)

        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'level_diag':
        sig = _sigma_pts(cfg, wfo)
        f_sub = _smooth(_crop(data), sig)[::skip_fill, ::skip_fill]
        if cfg['diag'] == 'fgen':
            f_levels, f_colors, f_label = FGEN_LEVELS, FGEN_COLORS, 'Frontogenesis (K/100km/3hr)'
        else:
            f_levels, f_colors, f_label = TADV_LEVELS, TADV_COLORS, 'Temperature Advection (10^-5 °C/s)'
        # Fill each run of colored bands separately and skip the 'none' (neutral) band: a 'none' color inside
        # one contourf call turns black once alpha is applied.
        run_lv, run_c = [f_levels[0]], []
        for lo, hi, col in zip(f_levels[:-1], f_levels[1:], f_colors):
            if col == 'none':
                if run_c:
                    ax.contourf(x_sub, y_sub, f_sub, levels=run_lv, colors=run_c, alpha=0.85, zorder=1.5)
                run_lv, run_c = [hi], []
            else:
                run_c.append(col); run_lv.append(hi)
        if run_c:
            ax.contourf(x_sub, y_sub, f_sub, levels=run_lv, colors=run_c, alpha=0.85, zorder=1.5)
        line_lv = [lv for lv in f_levels if abs(lv) < 1000]
        cs_f = ax.contour(x_sub, y_sub, f_sub, levels=line_lv, colors='#fc8204', linewidths=0.5, zorder=1.6)
        if cfg['diag'] == 'tadv':
            ax.clabel(cs_f, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#fc8204')
        # Legend: every color box, labeled at the box edges (open-ended boxes at the ends)
        leg_c = [c if c != 'none' else 'white' for c in f_colors]
        inner = [lv for lv in f_levels if abs(lv) < 1000]
        edges = ([inner[0] - 1] if f_levels[0] <= -1000 else []) + inner + [inner[-1] + 1]
        cb = _band_legend(fig, ax, edges, leg_c, f_label)
        cb.set_ticks(inner)
        cb.ax.set_xticklabels([str(v) for v in inner])

        if extra_fields.get('heights_m') is not None:
            h_sub = _smooth(_crop(extra_fields['heights_m']), 3)[::skip_fill, ::skip_fill]
            cs_h = ax.contour(x_sub, y_sub, h_sub, levels=np.arange(0, 6000, 30), colors='black',
                              linewidths=HEIGHT_LINE_WIDTH, zorder=ISOBAR_ZORDER)
            ax.clabel(cs_h, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        if extra_fields.get('temp_c') is not None:
            t_sub = _smooth(_crop(extra_fields['temp_c']), 3)[::skip_fill, ::skip_fill]
            t_levels = np.arange(-50, 40, 2)
            cs_t = ax.contour(x_sub, y_sub, t_sub, levels=t_levels,
                              colors=['#0402fc' if t <= 0 else '#fc0204' for t in t_levels],
                              linestyles='dashed', linewidths=0.7, zorder=2.5)
            ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        if extra_fields.get('theta_k') is not None:
            th_sub = _smooth(_crop(extra_fields['theta_k']), max(sig, 3))[::skip_fill, ::skip_fill]
            th_c = cfg.get('theta_color', '#b40404')
            cs_th = ax.contour(x_sub, y_sub, th_sub, levels=np.arange(240, 360, 2), colors=th_c,
                               linewidths=0.7, zorder=2.5)
            ax.clabel(cs_th, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=th_c)
        title_note = extra_fields.get('level_note', '')
        u_c, v_c = _crop(wind_data[0]), _crop(wind_data[1])
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6,
                 transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'pres_change':
        mslp, psfc_now = data
        sig = _sigma_pts(cfg, wfo)
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]
        if 'pres_sfc_2h_ago' in ds_active.data_vars:      # HRRR forecast file: same run, 2 h earlier
            prev_p = ds_active['pres_sfc_2h_ago'].values * 0.01
        else:
            prev_path = file_hours_before(file_path, cfg.get('hours_back', 2))
            prev_p = (get_domain_dataset_and_grid(prev_path, wfo)[0]['pres_sfc'].values * 0.01
                      if prev_path is not None else None)
        if prev_p is not None:
            dp = psfc_now - prev_p
            dp_sub = _smooth(_crop(dp), sig)[::skip_fill, ::skip_fill]
            pos = np.arange(0, 21, 1); neg = np.arange(-20, 0, 1)
            cs_pos = ax.contour(x_sub, y_sub, dp_sub, levels=pos, colors='#fc0204', linewidths=0.8, zorder=2.5)
            cs_neg = ax.contour(x_sub, y_sub, dp_sub, levels=neg, colors='#0402fc', linestyles='dashed',
                                linewidths=1.0, zorder=2.5)
            ax.clabel(cs_pos, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#fc0204')
            ax.clabel(cs_neg, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#0402fc')
        else:
            title_note = ' (2-hr change unavailable: earlier analysis not on NOMADS)'
        cs_p = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black',
                          linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_p, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        u_c, v_c = _crop(wind_data[0]), _crop(wind_data[1])
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', SPC_BARB), linewidth=0.6,
                 transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'hodograph':
        if wfo == 'Full CONUS':
            ax.text(0.5, 0.5, "Hodographs are only available in Regional and CWA views",
                    transform=ax.transAxes, ha='center', va='center', fontsize=15, fontweight='bold', color='#333',
                    bbox=dict(facecolor='white', alpha=0.9, edgecolor='#888', boxstyle='round,pad=0.7'), zorder=10)
        else:
            _draw_hodographs(ax, ds_active, wfo, cfg, lons, lats, x_proj, y_proj)

    elif cfg['plot_type'] == 'cape_cin':
        cape, cin = data
        sigma_val = cfg.get('smoothing', 0)
        cape_clean = np.nan_to_num(_crop(cape)[::skip_fill, ::skip_fill], nan=0.0)
        cin_clean = np.nan_to_num(_crop(cin)[::skip_fill, ::skip_fill], nan=0.0)
        cape_plot = ndimage.gaussian_filter(cape_clean, sigma=sigma_val) if sigma_val > 0 else cape_clean
        cin_plot = ndimage.gaussian_filter(cin_clean, sigma=sigma_val) if sigma_val > 0 else cin_clean

        if cfg.get('cin_hatch'):
            _hatched_bands(ax, x_sub, y_sub, cin_plot, cfg['cin_levels'], cfg['cin_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['cin_levels'], cfg['cin_colors'], 'CIN (J/kg)')
        else:
            cf_cin = ax.contourf(x_sub, y_sub, cin_plot, levels=cfg['cin_levels'],
                                 colors=cfg['cin_colors'], alpha=0.5, zorder=1.5)
            cbar = fig.colorbar(cf_cin, ax=ax, orientation='horizontal', pad=0.04, shrink=0.55,
                                ticks=[25, 100], label='CIN (J/kg)')
            cbar.ax.set_xticklabels(['25', '100'])
        c_levels = cfg['cape_levels']
        c_colors = ['saddlebrown' if val < 800 else 'red' for val in c_levels] if cfg.get('cape_dynamic_colors') else cfg['cape_colors']
        cs_cape = ax.contour(x_sub, y_sub, cape_plot, levels=c_levels, colors=c_colors,
                             linewidths=cfg.get('cape_linewidths', 1.2), zorder=2)
        ax.clabel(cs_cape, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    if 'time' in ds_active.coords:
        run_time = pd.to_datetime(ds_active.coords['time'].values).strftime('%Y-%m-%d %H:%M UTC')
    elif 'valid_time' in ds_active.coords:
        run_time = pd.to_datetime(ds_active.coords['valid_time'].values).strftime('%Y-%m-%d %H:%M UTC')
    else:
        run_time = 'N/A'

    fc_label = ds_active.attrs.get('hrrr_label') if hasattr(ds_active, 'attrs') else None
    if fc_label:
        title_note += FORECAST_NOTES.get(parameter, '')
    ax.set_title(
        (f"HRRR Forecast: {cfg['title']}{title_note}\nDomain: {wfo}  |  {fc_label}  |  Valid: {run_time}"
         if fc_label else
         f"SPC Mesoanalysis: {cfg['title']}{title_note}\nDomain: {wfo}  |  Run Time: {run_time}"),
        fontsize=11.5, fontweight='bold', pad=10
    )

    t_plot = time.perf_counter()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.18, dpi=RENDER_DPI)
    fig.clear()
    t_end = time.perf_counter()
    if LOG_TIMINGS:
        who = 'background' if threading.current_thread().name.startswith('prefetch') else 'user'
        src_kind = 'hrrr-fcst' if os.path.basename(str(file_path)).startswith('hrrrfc') else 'sfcoa'
        print(f"[timing] {parameter} | {wfo} | {src_kind} | data {t_data - t_start:.1f}s | base map {t_base - t_data:.1f}s"
              f" | fields {t_plot - t_base:.1f}s | save {t_end - t_plot:.1f}s | total {t_end - t_start:.1f}s | {who}",
              flush=True)
    return buf.getvalue()


# MEMORY: only MAX_CONCURRENT_RENDERS new maps are drawn at once; other requests wait their turn
# instead of piling up in memory. Maps already drawn come straight from the cache and never wait.
MAX_CONCURRENT_RENDERS = 1   # [STREAMLIT-LIMIT] memory: 3-4 on a host with 16 GB


def _release_freed_memory():   # [STREAMLIT-LIMIT] memory (harmless to keep anywhere)
    """Return freed memory to the operating system. Python and NumPy keep freed blocks by default,
    so memory use only ratchets upward after each big map, and the host counts that against the limit."""
    try:
        import ctypes
        gc.collect()
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


@st.cache_data(max_entries=64, show_spinner=False)   # [STREAMLIT-LIMIT] memory: 64 maps; raise on a big host
def render_map_png(file_path, parameter, wfo='Full CONUS', show_cwa=True):
    state = _shared_state()
    user = not _is_background_thread()
    if user:                       # tells background work to pause until this map is done
        with state['lock']:
            state['user_renders'] += 1
    try:
        with state['render_slots']:
            try:
                return _draw_map_png(file_path, parameter, wfo, show_cwa)
            finally:
                _release_freed_memory()
    finally:
        if user:
            with state['lock']:
                state['user_renders'] -= 1


# --- LIVE GREEN STATUS BANNER ---
def render_green_status_banner(file_basename, hour_offset, checked_epoch_ms, checked_utc_str):
    (st.iframe if hasattr(st, 'iframe') else components.html)(
        f"""
        <div style="
            background: linear-gradient(90deg, #14532d 0%, #166534 100%);
            border: 1px solid #22c55e;
            border-radius: 8px;
            padding: 10px 16px;
            color: #f0fdf4;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace;
            font-size: 13.5px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 6px rgba(0,0,0,0.25);
        ">
            <div>
                <span style="display:inline-block; width:10px; height:10px; background:#4ade80; border-radius:50%; margin-right:8px; box-shadow:0 0 6px #4ade80;"></span>
                <strong>AUTO-POLL ACTIVE</strong>  |
                Active File: <code style="background:rgba(0,0,0,0.3); padding:2px 6px; border-radius:4px; color:#bbf7d0;">{file_basename}</code>
                 (Offset: <strong>{hour_offset:+d}h</strong>)
            </div>
            <div style="margin-top: 2px;">
                Last Check: <strong>{checked_utc_str}</strong>
                (<span id="elapsed-txt">0m 00s ago</span>)  |
                Next Check in: <strong id="countdown-txt" style="color:#86efac;">05:00</strong>
            </div>
        </div>
        <script>
            const checkedMs = {checked_epoch_ms};
            function updateTimers() {{
                const nowMs = Date.now();
                const elapsedSec = Math.max(0, Math.floor((nowMs - checkedMs) / 1000));
                const elM = Math.floor(elapsedSec / 60);
                const elS = elapsedSec % 60;
                const elSpan = document.getElementById('elapsed-txt');
                if (elSpan) elSpan.textContent = elM + 'm ' + String(elS).padStart(2, '0') + 's ago';

                const remSec = Math.max(0, 300 - (elapsedSec % 300));
                const rM = Math.floor(remSec / 60);
                const rS = remSec % 60;
                const cdSpan = document.getElementById('countdown-txt');
                if (cdSpan) cdSpan.textContent = String(rM).padStart(2, '0') + ':' + String(rS).padStart(2, '0');
            }}
            updateTimers();
            setInterval(updateTimers, 1000);
        </script>
        """,
        height=56,
    )


# --- TOP CONTROL BAR & TIMELINE SLIDER ---
for _n in SPC_CATEGORIES.get('Composite Indices', []):   # Nov 29: ~9 km WFO, ~24 km CONUS
    _spc_set(_n, smooth_sigma_km=9.0, smooth_sigma_km_conus=24.0)
# Other maps drawn the same way keep their old fixed smoothing (grid points x 3 km)
for _n, _c in PARAMETERS.items():
    if _c.get('plot_type') == 'composite_index' and 'smooth_sigma_km' not in _c:
        _c['smooth_sigma_km'] = float(_c.get('smoothing', 0)) * 3.0

MENU_TREE = {
    cat: [p for p in items if p in PARAMETERS]
    for cat, items in SPC_CATEGORIES.items()
}
MENU_TREE = {cat: items for cat, items in MENU_TREE.items() if items}

col1, col2, col3 = st.columns([1.1, 1.5, 1.4])
with col1:
    menu_sel = st.selectbox("SPC Menu", list(MENU_TREE.keys()), key="spc_menu_sel")
with col2:
    param_sel = st.selectbox("Parameter", MENU_TREE[menu_sel], key="spc_param_sel")
with col3:
    wfo_sel = st.selectbox("Sector / WFO", list(WFO_DOMAINS.keys()), key="spc_wfo_sel")
    _zoom_target = None if (wfo_sel == 'Full CONUS' or is_region(wfo_sel)) else region_for_wfo(wfo_sel)

    def _zoom_out(target):
        st.session_state['spc_wfo_sel'] = target

    if _zoom_target:
        st.button("Zoom out to region", on_click=_zoom_out, args=(_zoom_target,),
                  help=_zoom_target.replace('Region: ', ''), width='stretch')


def _offset_label(off):
    """Slider labels show the real cycle time, e.g. '-3h · 16Z' or 'Latest · 19Z'."""
    try:
        runs, _, _ = list_available_runs()
        if off > 0:
            return f"+{off}h · {(int(runs[0][2]) + off) % 24:02d}Z (HRRR fcst)"
        cyc = runs[min(-off, len(runs) - 1)][2]
        return f"Latest · {cyc}Z" if off == 0 else f"{off:+d}h · {cyc}Z"
    except Exception:
        return "Latest" if off == 0 else f"{off:+d}h"


s_col1, s_col2, s_col3, s_col4 = st.columns([2.5, 0.65, 0.8, 0.8], vertical_alignment="bottom")
with s_col1:
    # Past hours: SFCOA analyses. +1..+3h: raw HRRR forecast.
    hour_offset = st.select_slider(
        "Analysis time",
        options=list(range(-MAX_PAST_HOURS, MAX_FWD_HOURS + 1)),
        value=0,
        format_func=_offset_label,
        key="spc_hour_slider",
        help="Past hours: SFCOA-HRRR analyses. +1 to +3h: raw HRRR forecast (built in the background)."
    )
with s_col2:
    open_gif = st.button("🎞️ Create GIF", type="primary", width='stretch')
with s_col3:
    if st.button("🔄 Check NOMADS Now", width='stretch'):
        list_available_runs.clear()
        st.rerun()
with s_col4:
    show_cwa = st.toggle("Show CWA boundaries", value=False, key="spc_show_cwa")


# --- GIF MAKER ---
GIF_SIZES = {'Full size': 1.0, '75%': 0.75, '50% (small, for chat)': 0.5}


def build_gif(png_list, frame_ms, last_pause_ms, scale=1.0):
    """Stitch map PNGs into a looping GIF. One shared 256-color palette for all frames (no flicker),
    no dithering (keeps hatching and contours clean), every frame the same size (no jitter)."""
    from PIL import Image
    frames = [Image.open(io.BytesIO(b)).convert('RGB') for b in png_list]
    W, H = frames[0].size
    same = []
    for im in frames:
        if im.size != (W, H):   # pad or trim to the first frame's size, centered
            canvas = Image.new('RGB', (W, H), 'white')
            canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
            im = canvas
        if scale != 1.0:
            im = im.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.LANCZOS)
        same.append(im)
    w, h = same[0].size
    # palette from a strip of every frame, so colors that only show up in later hours are included
    strip = Image.new('RGB', (w // 2, (h // 2) * len(same)))
    for i, im in enumerate(same):
        strip.paste(im.resize((w // 2, h // 2)), (0, i * (h // 2)))
    pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in same]
    durations = [int(frame_ms)] * (len(q) - 1) + [int(frame_ms + last_pause_ms)]
    buf = io.BytesIO()
    q[0].save(buf, format='GIF', save_all=True, append_images=q[1:], duration=durations, loop=0, disposal=1)
    return buf.getvalue()


_dialog = getattr(st, 'dialog', None) or getattr(st, 'experimental_dialog', None)


def _gif_dialog_body(param, wfo, cwa):
    st.markdown(f"**{param}**  \n{wfo}")
    opts = list(range(-MAX_PAST_HOURS, MAX_FWD_HOURS + 1))
    start, end = st.select_slider("Hours in the loop", options=opts, value=(-MAX_PAST_HOURS, 0),
                                  format_func=_offset_label, key="gif_range")
    c1, c2, c3 = st.columns(3)
    frame_ms = c1.number_input("Time per frame (ms)", 150, 3000, 700, 50, key="gif_frame_ms")
    pause_ms = c2.number_input("Extra pause on last frame (ms)", 0, 5000, 1300, 100, key="gif_pause_ms")
    size_lbl = c3.selectbox("Size", list(GIF_SIZES), index=1, key="gif_size")
    hours = list(range(start, end + 1))
    st.caption(f"{len(hours)} frames. Hours already viewed are instant; others take about as long as a normal map"
               + (" (forecast frames use the HRRR forecast files)." if end > 0 else "."))
    settings = (param, wfo, cwa, start, end, frame_ms, pause_ms, size_lbl)
    if st.button("Build GIF", type="primary", width='stretch', disabled=len(hours) < 2):
        prog = st.progress(0.0, text="Starting...")
        pngs = []
        try:
            for i, off in enumerate(hours):
                prog.progress(i / len(hours), text=f"Rendering {_offset_label(off)} ({i + 1} of {len(hours)})...")
                path = download_hrrr_forecast(off)[0] if off > 0 else download_sfcoa(off)[0]
                pngs.append(render_map_png(path, param, wfo, cwa))
            prog.progress(1.0, text="Putting the frames together...")
            st.session_state['gif_result'] = (settings, build_gif(pngs, frame_ms, pause_ms, GIF_SIZES[size_lbl]))
            prog.empty()
        except Exception as e:
            prog.empty()
            st.error(f"Could not build the GIF: {e}")
    res = st.session_state.get('gif_result')
    if res and res[0] == settings:
        gif = res[1]
        b64 = base64.b64encode(gif).decode()
        st.markdown(f'<img src="data:image/gif;base64,{b64}" style="width:100%;height:auto;" alt="Map loop">',
                    unsafe_allow_html=True)
        slug = re.sub(r'[^A-Za-z0-9]+', '_', f"{param}_{wfo}").strip('_')[:60]
        name = f"mesoviewer_{slug}_{_offset_label(start).split(' ')[0]}_to_{_offset_label(end).split(' ')[0]}.gif"
        name = name.replace('+', 'p').replace('-', 'm').replace('·', '')
        kw = dict(label=f"Download GIF ({len(gif) / 1e6:.1f} MB)", data=gif, file_name=name,
                  mime='image/gif', width='stretch')
        try:
            st.download_button(**kw, on_click='ignore')   # newer Streamlit: don't rerun on download
        except TypeError:
            st.download_button(**kw)


if _dialog is not None:
    gif_dialog = _dialog("Create GIF", width="large")(_gif_dialog_body)
else:
    def gif_dialog(param, wfo, cwa):
        with st.expander("Create GIF", expanded=True):
            _gif_dialog_body(param, wfo, cwa)

if open_gif:
    gif_dialog(param_sel, wfo_sel, show_cwa)


def memory_readout():
    """Server memory now and peak since start (Linux), to see how close the app runs to its limit."""
    try:
        import resource
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux
        now_mb = None
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    now_mb = int(line.split()[1]) / 1024.0
                    break
        disk_mb = sum(os.path.getsize(p) for p in glob.glob("*_spc_post.t*z.sfcoa_hrrr.*.nc")) / 1e6
        txt = f"Server memory: {now_mb:,.0f} MB now · {peak_mb:,.0f} MB peak · data files on disk: {disk_mb:,.0f} MB"
        st.caption(txt)
    except Exception:
        pass


def show_map_fit_to_screen(png_bytes):
    """Fit the map to the browser window: never wider than the page, never taller than the
    visible screen below the controls, so the whole map is visible without scrolling."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    st.markdown(
        f"""
        <div style="display:flex; justify-content:center;">
          <img src="data:image/png;base64,{b64}" alt="SPC mesoanalysis map"
               style="max-width:100%; max-height:max(420px, calc(100vh - 290px));
                      width:auto; height:auto; object-fit:contain;">
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- AUTO-POLL FRAGMENT + MAP DISPLAY ---
def _render_dashboard():
    try:
        if hour_offset > 0:
            _, _, checked_epoch_ms, checked_utc_str = download_sfcoa(0)
            start_forecast_prebuild()
            nc_file, fc_label, fc_path = forecast_file_if_ready(hour_offset)
            if nc_file is None:
                if fc_path is None:
                    st.warning(f"No HRRR forecast found yet for {hour_offset:+d}h (checked the last 4 runs).")
                    return
                # The build runs in a background thread. This loop touches Streamlit every second, so moving
                # the slider ends it right away instead of piling up builds (that crashed the app).
                key = request_forecast_build(hour_offset)
                ph, t0 = st.empty(), time.time()
                while nc_file is None:
                    err = _shared_state().get('fc_errors', {}).get(key)
                    if err:
                        ph.error(f"Could not build the HRRR forecast for {hour_offset:+d}h: {err}")
                        return
                    if time.time() - t0 > 600:
                        ph.warning("The HRRR forecast is still building after 10 minutes. Try again shortly.")
                        return
                    ph.info(f"Building the HRRR forecast for {hour_offset:+d}h ({fc_label}): {int(time.time() - t0)} s. "
                            "Forecast hours build one at a time, so this can take a minute or two.")
                    time.sleep(1.0)
                    nc_file, fc_label, _ = forecast_file_if_ready(hour_offset)
                ph.empty()
            render_green_status_banner(os.path.basename(nc_file), hour_offset, checked_epoch_ms, checked_utc_str)
            st.caption(f"Raw HRRR forecast ({fc_label}), not an SFCOA analysis: no surface-observation "
                       "correction, so expect differences from the analysis hours.")
            with st.spinner(f"Rendering {param_sel} ({wfo_sel})..."):
                png_bytes = render_map_png(nc_file, param_sel, wfo_sel, show_cwa)
            show_map_fit_to_screen(png_bytes)
            memory_readout()
            return

        nc_file, offset_note, checked_epoch_ms, checked_utc_str = download_sfcoa(hour_offset)
        render_green_status_banner(os.path.basename(nc_file), hour_offset, checked_epoch_ms, checked_utc_str)
        if offset_note:
            st.info(offset_note)
        start_forecast_prebuild()   # builds +1..+3h in the background as soon as a new HRRR run is posted

        with st.spinner(f"Rendering {param_sel} ({wfo_sel})..."):
            png_bytes = render_map_png(nc_file, param_sel, wfo_sel, show_cwa)
        show_map_fit_to_screen(png_bytes)

        # Now that the user has a map, get the older hours ready in the background
        start_background_prefetch(param_sel, wfo_sel, show_cwa)
        memory_readout()

    except Exception as e:
        st.error(f"Error loading or rendering map: {e}")
        st.code(traceback.format_exc())


if hasattr(st, "fragment"):
    @st.fragment(run_every=300)
    def live_polling_section():
        _render_dashboard()
    live_polling_section()
else:
    _render_dashboard()
