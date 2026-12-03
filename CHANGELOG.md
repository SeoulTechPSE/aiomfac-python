# Changelog

## Unreleased (paper_1 material only)

No code changes. `papers/paper1_viscosity/`: notebook 15 (`build_nb15.py`) recomputes the viscosity of the
organic-rich liquid of the ambient scenarios S2 and S3 (notebook 06 compositions) with a salt-free liquid, aquorg,
aquelec and the mole-fraction rule, and, with the ambient data file, the Table 5 offsets for every rule
(`mixing_rule_results.json`); Supplement Sect. S5 and Table S6 in `make_supplement.py`.

## v1.3.2 (2026-11)

No code changes (identical to v1.3.1 and to commit 03a5ab2 of `main`). `papers/paper1_viscosity/` is updated: three
new notebooks for the viscosity-pipeline paper (12: viscosity errors as RH errors and mixing-time classes; 13: alpha-pinene
SOA as a monomer-dimer surrogate; 14: the same surrogate for ambient PM2.5), their result files and build scripts, and
Fig. 7. The ambient PM2.5 point values are still not included.

## v1.3.1 (2026-11)

Maintenance release of the 1.3 line with the viscosity fixes below (code identical to commit 03a5ab2 of `main`). It
also contains, in `papers/paper1_viscosity/`, the notebooks, scripts, result files and figures of the paper
"Evaluating a structure-based viscosity pipeline for organic aerosol" (Yoo, in preparation). The later work on `main`
(phase diagrams and ZPF tracing, `aiomfac-diagram`, near-critical liquids, solver speed-ups) is not part of this
release.

- **Fix, aquelec mixing rule** (`aquelec_viscosity`): ion molalities were multiplied by
  `lambda = w_w / (w_w + sum w_org)` as printed in Lilek and Zuend (2022) Eq. (20); the paper's own definition
  (`m_i,aquelec = n_i / W_w`) and the Fortran need division by lambda. Changes log10 eta by up to 0.022 for water +
  glycerol + NaCl (more for organic- and salt-rich mixtures); verified against the AIOMFAC-web v3.14 output.
- **New option `mixing="mole_fraction"`** for `organic_mixture_viscosity`, `aquelec_viscosity`, `aquorg_viscosity`:
  the mole-fraction mixing rule that AIOMFAC-web v3.14 reports. Default stays `"g2020"`. Reproduces the v3.14 output
  for seven ion-free binaries and for water + glycerol + NaCl (aquelec).

- **Fix, AIOMFAC-VISC organic** (`organic_mixture_viscosity`, and through it `aquelec_viscosity`/`aquorg_viscosity`):
  Gervasi et al. (2020) Eq. 5 was coded with `Q_k` multiplying only the first of its two terms. Mixture viscosities
  change by up to about 0.1 log10 units (e.g. water + sucrose, 10 mol% sucrose: 0.09). After the fix the port
  reproduces the paper's Supplement Table S5 error statistics (new regression test). The glycerol/CRC test now uses a
  log10 tolerance of 0.06 (the corrected model is up to 12 % below those data, as in G2020 Fig. 4a).
- **PEG oligomers** (components with more than one CH2OCH2[PEG] subgroup, 154): the published G2020 equations give
  mixture viscosities orders of magnitude above both pure components (water + PEG-400: up to ~1e38 Pa s). The
  AIOMFAC-web v3.14 workaround (residual term zero, `gamma^C x` capped at 1) is now applied by default through the new
  keyword `peg_treatment="aiomfac_web_v3.14"` of `organic_mixture_viscosity`, `aquelec_viscosity` and
  `aquorg_viscosity`; it matches the v3.14 Fortran to < 1e-12 and cuts the error for water + triethylene glycol from
  1.00 to 0.107 log10 units (Hoga et al., 2018). `peg_treatment=None` restores the published equations. A
  `UserWarning` is issued either way. **Behaviour change** for PEG-containing systems. AIOMFAC-web v3.14's switch to
  the mole-fraction mixing rule for reported viscosities is available as `mixing="mole_fraction"` (see above).

## v1.3.0 (2026-10)

- **Batched activities** (`ExplicitLiquidModel.ln_a_batch`, optional `jax`): `ln_a` for many compositions at one
  temperature through the vectorized JAX transcription of `ad_activity` (compiled once per system, temperature and
  batch size; equal to `ln_a` to round-off, tested for organic, salt, acid-sulfate and carbonate systems). On one CPU
  thread (`tools/bench_batch.py`) it costs 0.2-1.4 microseconds per composition in batches of 1000-10 000, against
  0.1-0.3 ms per `ln_a` call (NumPy), 35-90 microseconds per call of the compiled function, and 3-4 microseconds per
  evaluation of the Fortran AIOMFAC on the same machine.
- **Numba prototype** (`tools/numba_prototype.py`): the short-range term for water + organics as one compiled loop
  kernel, 2.3 microseconds per binary evaluation (Fortran level), as an estimate of what a compiled core would gain.
- **Solid data**: Mg(NO3)2·6H2O had a placeholder ln K0 = 0 without an anchor, which kept the crystal stable up to
  RH ~ 1; it is now anchored to its 25 °C solubility (4.80 mol/kg), giving a deliquescence RH of 0.554 at 298 K
  (measured 0.529).
- **Bicarbonate systems vs. Fortran** (documentation and tests only): the differences from the Fortran code in
  bicarbonate systems without sulfate come from the Fortran `Gammas()`, which refreshes the sum of ion molalities
  only for bisulfate systems. With that line corrected, the Fortran results agree with this port to the printed
  digits; the earlier explanation (catastrophic cancellation) was wrong. A test against the corrected values is added.

## v1.2.0 (2026-10)

- **Gibbs-function liquids** (`aiomfac_py.gibbs_model`, optional `jax`): `GibbsLiquidModel` uses ln a = ∇g and the exact
  Hessian ∇²g of a JAX function g(n) = G/RT (excess-Gibbs-energy surrogates of AIOMFAC); gradient, forward-over-reverse
  Hessian and Hessian-vector product are jit-compiled once and reused (temperature as an argument, shared caches,
  optional persistent cache). `PhaseEquilibrium(..., liquid_model=...)` accepts such a model (also for child problems).

## v1.1.0 (2026-10)

New solvers on top of the validated activity-coefficient model (the AIOMFAC port itself is unchanged from v1.0.1):

- **Solid–liquid equilibrium** (`aiomfac_py.sle`, `aiomfac_py.solids`): primal–dual active-set solver with K_sp(T) and a
  hydrate database; acid sulfates (H+/HSO4-, NH4HSO4, letovicite and Na acid salts, with the thermodynamic constants of
  Clegg et al., 1998); carbonate and hydroxide solids with internal HCO3-/OH- speciation; NH3, HNO3, HCl and CO2 gas
  phases in open (fixed partial pressure) and closed (ideal gas) modes.
- **Combined liquid–liquid–solid(–gas) equilibrium** (`aiomfac_py.phase_equilibrium.PhaseEquilibrium`):
  transformed Gibbs-energy minimization with explicit speciation (HSO4-, HCO3-, OH-, CO2(aq) as species),
  tangent-plane stability tests for new liquids, solids by an active set, RH continuation with warm starts;
  Newton inner solver (split Hessian with reuse, or an exact Hessian by automatic differentiation with the optional
  `ad` extra, `hess_scheme="ad"`) and a RAND-type inner solver in logarithmic amounts (`inner_method="rand"`).
  Liquids that contain only water after trace removal are dropped.
- **Main tool** (`aiomfac-tool`, `aiomfac_py.tool`): one entry point for the SLE, LLE, combined and gas–particle
  calculations, selected by mode and engine flags in a TOML case file, with CSV/JSON output; user manual in
  `docs/user_manual.md` and example cases in `examples/cases/`.
- Documentation fixes (Gervasi et al., 2020, author list).

The LLE solver (`aiomfac_py.lle`) and the new equilibrium solvers are verified against analytical cases, against each
other and against published phase diagrams, not against the Fortran model (which has no equivalent solver).

## v1.0.1 (2026-10-04)

Metadata release (Zenodo DOI 10.5281/zenodo.23137735); code identical to v1.0.0.

## v1.0.0

First public release: pure-Python port of AIOMFAC (AIOMFAC-web v3.14), validated term by term against an instrumented
Fortran build; S2AS SMILES-to-subgroup conversion, LLE solver, AIOMFAC-VISC and the Armeli et al. (2023) ML Tg predictor.
