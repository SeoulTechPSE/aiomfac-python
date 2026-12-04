"""Generate notebooks/aiomfac_validation_15_mixing_rules.ipynb: sensitivity of the viscosity of the organic-rich liquid
(scenarios S2 and S3 of notebook 06) to the organic-inorganic mixing rule.

The phase compositions of notebook 06 are taken as they are (no new phase-equilibrium solves); only the viscosity of
the organic-rich liquid is recomputed with
  (a) salt-free: ions removed, water and organic renormalized, G2020 organic model,
  (b) aquorg (Lilek and Zuend, 2022, Sect. 3.4.2), G2020 for the organic part,
  (c) aquelec (Lilek and Zuend, 2022, Sect. 3.4.1), G2020 for the organic part -- the rule of the paper,
  (d) aquelec with the mole-fraction rule (mixing="mole_fraction"; the quantity AIOMFAC-web v3.14 reports),
  (e) salt-free with the mole-fraction rule.
Rule (c) must reproduce notebook 06 to round-off. The AS mass fraction of the water-free organic-rich liquid is also
stored (quoted in Sect. 3.4 of the paper). Without the ambient data file, the notebook reports the differences
of the predictions, averaged over the measured RH range of each site; a change of the prediction by Delta changes the
mean offset (measured minus predicted) by -Delta at the same RH. With the data file (AMBIENT_XLSX), it also computes
the mean offsets of Table 5 for every rule. Only offsets and counts are written to the result file.

Run:  python build_nb15.py && (cd ../notebooks && [AMBIENT_XLSX=<data file>] jupyter nbconvert --to notebook \
          --execute --inplace aiomfac_validation_15_mixing_rules.ipynb --ExecutePreprocessor.timeout=-1)
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Organic-rich liquid of ambient PM2.5: sensitivity to the organic-inorganic mixing rule

Scenarios S2 (liquid-liquid phase separation, crystallization suppressed) and S3 (equilibrium with solid AS) of
notebook 06, proxies pinonic and pinic acid with predicted Tg, ammonium sulfate. The compositions of the organic-rich
liquid are those of notebook 06; the viscosity is recomputed with five rules:

* **salt-free:** ions removed, water and organic renormalized, G2020;
* **aquorg** and **aquelec** (Lilek and Zuend, 2022), G2020 for the organic part (aquelec is the rule of the paper);
* **aquelec, mole fraction** (the mixture viscosity that AIOMFAC-web v3.14 reports) and **salt-free, mole fraction**.
""")

code(r'''
import json, math, os, sys, warnings
import numpy as np
import aiomfac_py
from aiomfac_py import ActivityModel, Component
from aiomfac_py.s2as import smiles_to_components
from aiomfac_py.tgml_armeli import predict_tg_ml_smiles
from aiomfac_py.viscosity import (aquelec_viscosity, aquorg_viscosity, organic_mixture_viscosity,
                                  pure_organic_viscosity_vtf)
warnings.filterwarnings("ignore")
print("aiomfac_py", aiomfac_py.__version__, aiomfac_py.__file__)

NB06 = json.load(open("ambient_phase_state_results.json"))
T_SITE = {"Ansan": 300.0, "Seoul": 290.0, "Beijing": 290.0}
RH_RANGE = {"Ansan": (17.0, 40.0), "Seoul": (29.0, 42.0), "Beijing": (30.0, 40.0)}   # resolved points (Sect. 2.4)
PROXIES = {"pinonic acid": "CC(=O)C1CC(C1(C)C)CC(=O)O", "pinic acid": "CC1(C(CC1C(=O)O)CC(=O)O)C"}
TG = {p: predict_tg_ml_smiles(s).tg_K for p, s in PROXIES.items()}
assert all(abs(TG[p] - NB06["proxy_tg"][p]) < 1e-9 for p in TG), "Tg differs from notebook 06"
ORG = {p: Component(2, "org", smiles_to_components([s], water_as_component1=True).components[1].subgroups)
       for p, s in PROXIES.items()}
W = Component(1, "Water", ((16, 1),))
AS_C = Component(3, "(NH4)2SO4", ((204, 2), (261, 1)))
M3 = {p: ActivityModel([W, ORG[p], AS_C]) for p in PROXIES}
M2 = {p: ActivityModel([W, ORG[p]]) for p in PROXIES}
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt
MW = {p: MolWt(Chem.MolFromSmiles(s)) for p, s in PROXIES.items()}
MW_AS = 132.14
RULES = ["salt_free", "aquorg", "aquelec", "aquelec_molefrac", "salt_free_molefrac"]
print("Tg", {k: round(v, 1) for k, v in TG.items()})
''')

md("## 1. Viscosity of the organic-rich liquid with each rule")

code(r'''
def rules(x_ion, proxy, T):
    """x_ion: mole fractions of water, organic, NH4+, SO4-- in the organic-rich liquid (notebook 06)."""
    w, o, nh4, so4 = x_ion
    eta0 = {2: pure_organic_viscosity_vtf(T, TG[proxy])}
    xs = np.array([w, o]) / (w + o)
    r2 = M2[proxy].evaluate(xs, T, basis="mole")
    out = dict(salt_free=organic_mixture_viscosity(M2[proxy], r2.x, T, eta0).log10_eta_pas,
               salt_free_molefrac=organic_mixture_viscosity(M2[proxy], r2.x, T, eta0,
                                                            mixing="mole_fraction").log10_eta_pas)
    if so4 < 1e-10 * (w + o):                      # notebook 06 uses the salt-free G2020 value here
        out.update(aquorg=out["salt_free"], aquelec=out["salt_free"], aquelec_molefrac=out["salt_free_molefrac"])
        return out
    x = np.array([w, o, so4]); x /= x.sum()       # salt-unit mole fractions
    r = M3[proxy].evaluate(x, T, basis="mole")
    out["aquelec"] = math.log10(aquelec_viscosity(M3[proxy], r, T, eta0).eta_pas)
    out["aquorg"] = math.log10(aquorg_viscosity(M3[proxy], r, T, eta0).eta_pas)
    out["aquelec_molefrac"] = math.log10(aquelec_viscosity(M3[proxy], r, T, eta0, mixing="mole_fraction").eta_pas)
    return out

GRID = []
for g in NB06["grid"]:
    T = T_SITE[g["site"]]
    for sc in ("s2", "s3"):
        s = g[sc]
        if s["status"] != "converged":
            continue
        x = s["x_org_phase"]
        GRID.append(dict(site=g["site"], proxy=g["proxy"], oir_label=g["oir_label"], rh=g["rh"], scenario=sc,
                         x_w=x[0], as_per_org_plus_as=x[3] / (x[1] + x[3]),
                         as_mass_frac_water_free=x[3] * MW_AS / (x[1] * MW[g["proxy"]] + x[3] * MW_AS),
                         nb06=s["log10_eta_org_phase"],
                         **rules(x, g["proxy"], T)))
check = max(abs(r["aquelec"] - r["nb06"]) for r in GRID)
print(f"{len(GRID)} organic-rich liquids; aquelec reproduces notebook 06 to {check:.1e}")
assert check < 1e-9
for p in PROXIES:                                # salt content of the S2 organic-rich liquid on the RH grid (Sect. 3.4)
    v = [100 * r["as_mass_frac_water_free"] for r in GRID if r["proxy"] == p and r["scenario"] == "s2"]
    print(f"S2 {p}: AS mass percentage of the water-free organic-rich liquid, RH 5-45 %: {min(v):.2f}-{max(v):.2f}")
for r in GRID:
    if r["oir_label"] == "oir_mean" and r["site"] != "Beijing" and 0.15 <= r["rh"] <= 0.45:
        print(f"{r['site']:7s} {r['proxy']:12s} {r['scenario']} RH={r['rh']:.2f} AS/(org+AS)={r['as_per_org_plus_as']:.3f} "
              + " ".join(f"{k}={r[k]:6.2f}" for k in RULES))
''')

md("""
## 2. Differences from aquelec over the measured RH range

Mean and largest difference of log10 eta (rule minus aquelec), linear interpolation of the RH grid, averaged
uniformly over the RH range of each site's resolved points. The organic-rich liquid has the same composition at every
OIR (two liquids at fixed T and RH), so the mean OIR stands for all.
""")

code(r'''
DIFF = []
for site in ("Ansan", "Seoul", "Beijing"):
    rh_u = np.linspace(*RH_RANGE[site], 201)
    for proxy in PROXIES:
        for sc in ("s2", "s3"):
            rows = sorted([r for r in GRID if r["site"] == site and r["proxy"] == proxy and r["scenario"] == sc
                           and r["oir_label"] == "oir_mean"], key=lambda r: r["rh"])
            rh = np.array([r["rh"] * 100 for r in rows])
            base = np.array([r["aquelec"] for r in rows])
            row = dict(site=site, proxy=proxy, scenario=sc,
                       as_per_org_plus_as=float(np.interp(rh_u, rh, [r["as_per_org_plus_as"] for r in rows]).mean()))
            for k in RULES:
                if k == "aquelec":
                    continue
                d = np.interp(rh_u, rh, np.array([r[k] for r in rows]) - base)
                row[f"mean_diff_{k}"] = float(d.mean()); row[f"max_abs_diff_{k}"] = float(np.abs(d).max())
            DIFF.append(row)
            print(f"{site:7s} {proxy:12s} {sc}  AS/(org+AS)={row['as_per_org_plus_as']:.3f}  " +
                  "  ".join(f"{k}: {row[f'mean_diff_{k}']:+.2f} (max {row[f'max_abs_diff_{k}']:.2f})"
                            for k in RULES if k != "aquelec"))
oir_spread = max(np.ptp([r[k] for r in GRID if r["site"] == s and r["proxy"] == p and r["scenario"] == "s2"
                         and r["rh"] == rh]) for k in RULES for s in T_SITE for p in PROXIES
                 for rh in {r["rh"] for r in GRID})
print(f"largest spread over OIR (min, mean, max) of the S2 organic-rich viscosity, any rule: {oir_spread:.1e}")
''')

md("## 3. Mean offsets of Table 5 for every rule (only with the ambient data file)")

code(r'''
OFFSETS = None
try:
    sys.path.insert(0, "../ambient_data")
    from ambient_data import load
    PTS = load()
except (FileNotFoundError, ImportError) as e:
    print("ambient data not available:", str(e)[:120]); PTS = None
if PTS is not None:
    OFFSETS = []
    for site in ("Ansan", "Seoul", "Beijing"):
        pts = [p for p in PTS if p["site"] == site and not p["censored"]]
        rhm = np.array([p["rh_pct"] for p in pts]); meas = np.array([p["log10_eta"] for p in pts])
        for proxy in PROXIES:
            for sc in ("s2", "s3"):
                rows = sorted([r for r in GRID if r["site"] == site and r["proxy"] == proxy and r["scenario"] == sc
                               and r["oir_label"] == "oir_mean"], key=lambda r: r["rh"])
                rh = [r["rh"] * 100 for r in rows]
                row = dict(site=site, proxy=proxy, scenario=sc, n=len(pts))
                for k in RULES:
                    off = meas - np.interp(rhm, rh, [r[k] for r in rows])
                    row[f"mean_offset_{k}"] = float(off.mean()); row[f"sd_{k}"] = float(off.std())
                    row[f"n_within_1_{k}"] = int(np.sum(np.abs(off) <= 1))
                OFFSETS.append(row)
                print(f"{site:7s} {proxy:12s} {sc}  " + "  ".join(f"{k} {row[f'mean_offset_{k}']:+.2f}" for k in RULES))
    nb06 = {(s["site"], s["proxy"], s["scenario"]): s["mean_offset"] for s in NB06["scores"] if s["oir_label"] == "oir_mean"}
    print("aquelec offsets equal notebook 06:",
          max(abs(r["mean_offset_aquelec"] - nb06[(r["site"], r["proxy"], r["scenario"])]) for r in OFFSETS) < 1e-9)

json.dump(dict(aiomfac_py_version=aiomfac_py.__version__, tg=TG, rules=RULES, rh_range=RH_RANGE,
               check_aquelec_vs_nb06=check, grid=[{k: v for k, v in r.items() if k != "nb06"} for r in GRID],
               differences=DIFF, oir_spread_s2=oir_spread, offsets=OFFSETS,
               note="offsets = measured minus predicted; measured values not stored"),
          open("mixing_rule_results.json", "w"), indent=1, default=float)
print("wrote mixing_rule_results.json")
''')

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, "../notebooks/aiomfac_validation_15_mixing_rules.ipynb")
print("wrote ../notebooks/aiomfac_validation_15_mixing_rules.ipynb")
