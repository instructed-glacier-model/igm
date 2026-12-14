# bedrock_temperature

Vertical heat conduction in the bedrock below the ice, coupled to the
`enthalpy` module. The geothermal flux is applied at the bottom of a bedrock
layer instead of the ice base, so the bedrock stores heat when the ice base
warms and gives it back when it cools.

The diffusion equation, boundary conditions, initialisation and default
parameters follow PISM's bedrock thermal unit, adapted to IGM's enthalpy
module, with an implicit coupling, an energy-balance flux and a non-uniform
grid.

Status: experimental. Tested on columns of ice at rest (`tests/test_bedrock_temperature`).

## Usage

List `bedrock_temperature` before `enthalpy` in the processes. The input
`basal_heat_flux` is taken as the geothermal flux at the
bottom of the layer.

| Parameter | Default | Meaning |
|---|---|---|
| `numerics.Nz` | 21 | Number of levels; should differ from the iceflow and enthalpy grids, as `write_ncdf` names vertical dimensions after their length |
| `numerics.depth` | 1000 m | Thickness of the layer; should exceed sqrt(kappa t), about 500 m for 10 kyr |
| `numerics.vert_spacing` | 4.0 | 1.0 is uniform; larger is finer near the top |
| `thermal.k_bedrock` | 3.0 W m-1 K-1 | Conductivity |
| `thermal.bedrock_density` | 3300 kg m-3 | Density |
| `thermal.c_bedrock` | 1000 J kg-1 K-1 | Specific heat capacity |
| `surface.T_offset` | 0.0 K | Ice-free ground minus mean air temperature |

Outputs: `T_bedrock` (K, bottom level first) and `bedrock_heat_flux` (W m-2).
For a restart, save `T_bedrock` and `geothermal_heat_flux`.

## Method

Each column solves `rho c dT/dt = k d2T/dz2` (no advection, no horizontal
conduction, no source) with finite volumes and implicit Euler, on fixed levels
below the bedrock top.

- Bottom: the geothermal flux (`state.geothermal_heat_flux`).
- Top: the temperature of the ice base under grounded ice, the mean air
  temperature on ice-free land, the pressure-melting point under water.
- Start: `T_bedrock` if given as input, otherwise the steady linear profile.

Coupling with the ice is implicit. The bedrock levels are first eliminated
from the bottom up, which gives the flux at the top as a linear function of the
ice basal temperature:

    flux = basal_heat_flux
         - basal_heat_flux_conductance * (T_base - basal_heat_flux_T_ref)

The enthalpy module applies it as a Robin condition (cold, dry bed) or
evaluates it at the melting point for the basal melt rate. The bedrock solve
is completed at the next update. With `enthalpy.solver.vertical_update_freq`
> 0, the bedrock is advanced with the vertical update of the enthalpy, over the
same time. This equals solving ice and bedrock as one
system and is stable for any time step. The top flux is the energy balance of
the column, so heat is conserved exactly.

The enthalpy module reads `basal_heat_flux_conductance` and
`basal_heat_flux_T_ref` in `solver/vertical/vertical.py` and applies the Robin
condition in `solver/vertical/utils/assembly.py`; it behaves as before when
`bedrock_temperature` is not used.
