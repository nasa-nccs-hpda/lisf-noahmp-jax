"""History output driven by the LIS model output attributes table (`Model output attributes file`), following LIS core/LIS_historyMod.F90
and core/LIS_histDataMod.F90.

Columns of a table line (as in LIS):  short_name: select? units signconv timeavg? min/max? std? vert.levels grib_id grib_scale  # long name
  select?    1 = the variable is written, 0 = not written
  timeavg?   0 = instantaneous (<name>_inst), 1 = time average (<name>_tavg), 2 = both, 3 = accumulated (<name>_acc)
  min/max?   non-zero = also <name>_min and <name>_max
  units      picks between the rate and the amount of a variable where LIS diagnoses both (Qs, Qsb: kg/m2s or kg/m2)
  signconv   UP or DN; a value different from the model's direction flips the sign (as LIS does)
Averaging follows LIS: only defined values (not -9999) enter a window; _inst is the last defined value of the window, _tavg the sum of the
defined values divided by their number, _acc the sum, _min and _max the extremes. A window with no defined value gives -9999.
Not supported: std? (the standard deviation, <name>_std); a table that selects it is reported by lisf-noahmp-jax-check-config.
"""
import numpy as np

UDEF = np.float32(-9999.0)

# name -> (units, standard_name, long_name) as written by LIS for Noah-MP.5.0 (read from a LIS history file)
META = {
    'Swnet': ('W m-2', 'surface_net_downward_shortwave_flux', 'net downward shortwave radiation'),
    'Lwnet': ('W m-2', 'surface_net_downward_longwave_flux', 'net downward longwave radiation'),
    'Qle': ('W m-2', 'surface_upward_latent_heat_flux', 'latent heat flux'),
    'Qh': ('W m-2', 'surface_upward_sensible_heat_flux', 'sensible heat flux'),
    'Qg': ('W m-2', 'downward_heat_flux_in_soil', 'soil heat flux'),
    'Evap': ('kg m-2 s-1', 'total_evapotranspiration', 'total evapotranspiration'),
    'Qs': ('kg m-2 s-1', 'surface_runoff_amount', 'surface runoff'),
    'Qsb': ('kg m-2 s-1', 'subsurface_runoff_amount', 'subsurface runoff amount'),
    'Rainf': ('kg m-2 s-1', 'precipitation_rate', 'precipitation rate'),
    'Snowf': ('kg m-2 s-1', 'snowfall_rate', 'snowfall rate'),
    'VegT': ('K', 'canopy_temperature', 'canopy temperature'),
    'BareSoilT': ('K', 'bare_soil_temperature', 'bare soil temperature'),
    'RadT': ('K', 'surface_radiative_temperature', 'surface radiative temperature'),
    'Albedo': ('-', 'surface_albedo', 'surface albedo'),
    'SWE': ('kg m-2', 'liquid_water_content_of_surface_snow', 'snow water equivalent'),
    'TWS': ('mm', 'terrestrial_water_storage', 'terrestrial water storage'),
    'SoilMoist': ('m^3 m-3', 'soil_moisture_content', 'soil moisture content'),
    'SoilTemp': ('K', 'soil_temperature', 'soil temperature'),
    'SmLiqFrac': ('m^3 m-3', 'liquid_fraction_of_soil_moisture', 'average layer fraction of liquid moisture'),
    'ECanop': ('kg m-2 s-1', 'interception_evaporation', 'interception evaporation'),
    'TVeg': ('kg m-2 s-1', 'vegetation_transpiration', 'vegetation transpiration'),
    'ESoil': ('kg m-2 s-1', 'bare_soil_evaporation', 'bare soil evaporation'),
    'CanopInt': ('kg m-2', 'total_canopy_water_storage', 'total canopy water storage'),
    'SubSnow': ('kg m-2 s-1', 'snow_sublimation', 'snow sublimation'),
    'Snowcover': ('-', 'surface_snow_area_fraction', 'snow cover'),
    'SnowDepth': ('m', 'snow_depth', 'snow depth'),
    'SnowTProf': ('K', 'snow_temperature_profile', 'snow temperature profile'),
    'Wind_f': ('m s-1', 'wind_speed', 'wind speed'),
    'Rainf_f': ('kg m-2 s-1', 'rainfall_flux', 'rainfall flux'),
    'Tair_f': ('K', 'air_temperature', 'air temperature'),
    'Qair_f': ('kg kg-1', 'specific_humidity', 'specific humidity'),
    'Psurf_f': ('Pa', 'surface_air_pressure', 'surface pressure'),
    'SWdown_f': ('W m-2', 'surface_downwelling_shortwave_flux_in_air', 'surface downward shortwave radiation'),
    'LWdown_f': ('W m-2', 'surface_downwelling_longwave_flux_in_air', 'surface downward longwave radiation'),
    'Emiss_f': ('-', 'emissivity', 'emissivity'),
    'Landcover': ('-', 'landcover', 'landcover'),
    'LAI': ('-', 'leaf_area_index', 'leaf area index'),
    'SAI': ('-', 'stem_area_index', 'stem area index'),
    'Greenness': ('-', 'green_vegetation_fraction', 'green vegetation fraction'),
    'VegCanopT': ('K', 'canopy_air_temperature', 'canopy air temperature'),
    'AvgGrndT': ('K', 'average_ground_surface_temperature', 'average ground surface temperature'),
    'VegT2m': ('K', '2-m_air_temperature_over_vegetated_part', '2-m air temperature over vegetated part'),
    # not written by the LIS Noah-MP 5.0 history in the reference runs unless the table selects them
    'AvgSurfT': ('K', 'surface_temperature', 'surface temperature'),
    'RelSMC': ('-', 'relative_soil_moisture', 'relative soil moisture'),
    'RHMin': ('%', 'min_relative_humidity', 'minimum relative humidity'),
    'Landmask': ('-', 'landmask', 'landmask'),
    'Soiltype': ('-', 'soiltype', 'soiltype'),
    'Elevation': ('m', 'elevation', 'elevation'),
}

# name -> dict(keys = per-step diagnostic keys (one per vertical level), dir = direction of the model value, variants = {kind: keys})
# A diagnostic key is a field of the dict returned by driver/model_mp.py (per step, -9999 where LIS has an undefined value).
def _v(*keys, d="-"):
    return dict(keys=list(keys), dir=d)

REG = {
    "Swnet": _v("Swnet", d="DN"), "Lwnet": _v("Lwnet", d="DN"), "Qle": _v("Qle", d="UP"), "Qh": _v("Qh", d="UP"), "Qg": _v("Qg", d="DN"),
    "Evap": _v("Evap", d="UP"),
    "Qs": dict(keys=None, dir="OUT", variants={"rate": ["Qs_rate"], "amount": ["Qs_amount"]}),
    "Qsb": dict(keys=None, dir="OUT", variants={"rate": ["Qsb_rate"], "amount": ["Qsb_amount"]}),
    "Rainf": _v("Rainf", d="DN"), "Snowf": _v("Snowf", d="DN"),
    "VegT": _v("VegT"), "BareSoilT": _v("BareSoilT"), "RadT": _v("RadT"), "Albedo": _v("Albedo"),
    "SWE": _v("SWE"), "TWS": _v("TWS"),
    "SoilMoist": _v(*[f"SoilMoist{k}" for k in range(1, 5)]), "SoilTemp": _v(*[f"SoilTemp{k}" for k in range(1, 5)]),
    "SmLiqFrac": _v(*[f"SmLiqFrac{k}" for k in range(1, 5)]),
    "ECanop": _v("ECanop", d="UP"), "TVeg": _v("TVeg", d="UP"), "ESoil": _v("ESoil", d="UP"),
    "CanopInt": _v("CanopInt"), "SubSnow": _v("SubSnow"), "Snowcover": _v("Snowcover"), "SnowDepth": _v("SnowDepth"),
    "SnowTProf": _v(*[f"SnowTProf{k}" for k in range(1, 4)]),
    "Wind_f": _v("Wind_f"), "Rainf_f": _v("Rainf_f"), "Tair_f": _v("Tair_f"), "Qair_f": _v("Qair_f"), "Psurf_f": _v("Psurf_f"),
    "SWdown_f": _v("SWdown_f"), "LWdown_f": _v("LWdown_f"), "Emiss_f": _v("Emiss_f"),
    "LAI": _v("LAI"), "SAI": _v("SAI"), "Greenness": _v("Greenness"),
    "VegCanopT": _v("VegCanopT"), "AvgGrndT": _v("AvgGrndT"), "VegT2m": _v("VegT2m"), "AvgSurfT": _v("AvgSurfT"),
    "RelSMC": _v(*[f"RelSMC{k}" for k in range(1, 5)]),
}
STATIC = ("Landcover", "Landmask", "Soiltype", "Elevation")     # time-invariant: always the same value in _inst and _tavg
SPECIAL = ("RHMin",)                                               # carried in the model state, written as _inst/_tavg alike

RATE_UNITS = {"kg/m2s", "kgm-2s-1", "kgm^-2s^-1", "mm/s", "kg/m2/s"}
AMOUNT_UNITS = {"kg/m2", "kgm-2", "kgm^-2", "mm"}


class Entry:
    def __init__(self, name, select, units, signconv, timeavg, minmax, std, vlevels, longname=""):
        self.name, self.select, self.units, self.signconv = name, select, units, signconv
        self.timeavg, self.minmax, self.std, self.vlevels, self.longname = timeavg, minmax, std, vlevels, longname

    def __repr__(self):
        return f"Entry({self.name}, select={self.select}, units={self.units}, dir={self.signconv}, timeavg={self.timeavg}, minmax={self.minmax}, std={self.std})"


def read_table(path):
    """{short_name: Entry} for every line of a LIS model output attributes table."""
    out = {}
    with open(path) as f:
        for ln in f:
            body, _, comment = ln.partition("#")
            if ":" not in body:
                continue
            name, _, rest = body.partition(":")
            t = rest.split()
            if len(t) < 7:
                continue
            out[name.strip()] = Entry(name.strip(), int(t[0]), t[1], t[2].upper(), int(t[3]), int(t[4]), int(t[5]), int(t[6]), comment.strip())
    return out


def _norm(u):
    return u.replace(" ", "").lower()


def keys_for(entry, name):
    """(diagnostic keys, kind) for a table entry; kind is None, 'rate' or 'amount'. Raises ValueError for units that match neither."""
    r = REG[name]
    if r["keys"] is not None:
        return r["keys"], None
    u = _norm(entry.units)
    kind = "rate" if u in RATE_UNITS else "amount" if u in AMOUNT_UNITS else None
    if kind is None:
        raise ValueError(f"output variable {name}: units {entry.units!r} in the output table match neither a rate (kg/m2s) nor an amount (kg/m2)")
    return r["variants"][kind], kind


def _units_for(name, kind):
    u, sn, ln = META[name]
    if kind == "amount":
        u = "kg m-2"
    return u, sn, ln


def selected(table):
    """Names written for this table: select? = 1 and a variable the port can produce. Returns (written, unavailable, unsupported_std)."""
    ok, na, std = [], [], []
    for n, e in table.items():
        if not e.select:
            continue
        if n in REG or n in STATIC or n in SPECIAL:
            ok.append(n)
            if e.std:
                std.append(n)
        else:
            na.append(n)
    return ok, na, std


def sign_factor(entry, name):
    r = REG.get(name)
    if r is None:
        return 1.0
    return -1.0 if (r["dir"] in ("UP", "DN") and entry.signconv in ("UP", "DN") and entry.signconv != r["dir"]) else 1.0


def assemble(table, sm, cnt, last, mn, mx, static, special):
    """Fields of one history file. sm, cnt, last, mn, mx: dicts diagnostic key -> (ntile,) arrays of the window (defined values only).
    static: name -> (ntile,); special: name -> (ntile,). Returns a list of (file variable name, data, layered, (units, standard_name, long_name))."""
    f32 = np.float32
    out = []

    def add(var, arrs, name, kind=None, layered=False):
        out.append((var, arrs if layered else arrs[0], layered, _units_for(name, kind), name))

    for name, e in table.items():
        if not e.select:
            continue
        if name in STATIC or name in SPECIAL:
            v = (static if name in STATIC else special)[name]
            if e.timeavg in (0, 2) or name in STATIC:
                add(f"{name}_inst", [v], name)
            if e.timeavg in (1, 2) and name not in STATIC:
                add(f"{name}_tavg", [v], name)
            continue
        if name not in REG:
            continue
        keys, kind = keys_for(e, name)
        sg = sign_factor(e, name)
        lay = len(keys) > 1
        ok = [cnt[k] > 0 for k in keys]
        flip = lambda a: a * f32(sg) if sg != 1.0 else a
        # only the windows this entry asks for are built (the values are the same as building all of them)
        tav = lambda: [np.where(o, flip(sm[k] / np.maximum(cnt[k], f32(1.0))), UDEF).astype(f32, copy=False) for k, o in zip(keys, ok)]
        ins = lambda: [np.where(o, flip(last[k]), UDEF).astype(f32, copy=False) for k, o in zip(keys, ok)]
        acc = lambda: [np.where(o, flip(sm[k]), UDEF).astype(f32, copy=False) for k, o in zip(keys, ok)]
        lo = lambda: [np.where(o, flip(mn[k] if sg > 0 else mx[k]), UDEF).astype(f32, copy=False) for k, o in zip(keys, ok)]
        hi = lambda: [np.where(o, flip(mx[k] if sg > 0 else mn[k]), UDEF).astype(f32, copy=False) for k, o in zip(keys, ok)]
        if e.timeavg == 0:
            add(f"{name}_inst", ins(), name, kind, lay)
        elif e.timeavg == 1:
            add(f"{name}_tavg", tav(), name, kind, lay)
        elif e.timeavg == 2:
            add(f"{name}_tavg", tav(), name, kind, lay); add(f"{name}_inst", ins(), name, kind, lay)
        elif e.timeavg == 3:
            add(f"{name}_acc", acc(), name, kind, lay)
        if e.minmax:
            add(f"{name}_min", lo(), name, kind, lay); add(f"{name}_max", hi(), name, kind, lay)
    return out


def needed_windows(table):
    """Which diagnostic windows assemble() reads for this table: dict {sm, cnt, last, mn, mx} -> sorted list of diagnostic keys.
    Everything else the chunk accumulates is never written, so it need not be copied to the host."""
    need = {"sm": set(), "cnt": set(), "last": set(), "mn": set(), "mx": set()}
    for name, e in table.items():
        if not e.select or name in STATIC or name in SPECIAL or name not in REG:
            continue
        keys, _ = keys_for(e, name)
        need["cnt"].update(keys)
        if e.timeavg in (0, 2):
            need["last"].update(keys)
        if e.timeavg in (1, 2):
            need["sm"].update(keys)
        if e.timeavg == 3:
            need["sm"].update(keys)
        if e.minmax:
            need["mn"].update(keys); need["mx"].update(keys)
    return {w: sorted(v) for w, v in need.items()}
