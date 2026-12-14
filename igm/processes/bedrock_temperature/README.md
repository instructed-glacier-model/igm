# bedrock_temperature

Vertical heat conduction in the bedrock below the ice, coupled to the
`enthalpy` module. The geothermal flux is applied at the bottom of a bedrock
layer instead of the ice base, so the bedrock stores heat when the ice base
warms and gives it back when it cools.

The diffusion equation, boundary conditions, initialisation and default
parameters follow PISM's bedrock thermal unit, adapted to IGM's enthalpy
module, with an implicit coupling, an energy-balance flux and a non-uniform
grid.

Status: experimental. Tested on columns of ice at rest
(`tests/test_bedrock_temperature`).

## Usage

List `bedrock_temperature` immediately before `enthalpy` in the processes:
both advance over the same time step, so no module that changes the time
(`time`) or the geometry (`thk`) may run between them. The geothermal flux at
the bottom of the layer is the input `geothermal_heat_flux`, else the input
`basal_heat_flux`.

| Parameter | Default | Meaning |
|---|---|---|
| `numerics.Nz` | 21 | Number of levels, at least 3; a size different from the iceflow and enthalpy grids keeps its own vertical dimension (`z21`) in the output files |
| `numerics.depth` | 1000 m | Thickness of the layer; should exceed sqrt(kappa t), about 500 m for 10 kyr and 1.7 km for 100 kyr |
| `numerics.vert_spacing` | 4.0 | At least 1.0; 1.0 is uniform, larger is finer near the top (the stretching of the enthalpy grid) |
| `thermal.k_bedrock` | 3.0 W m-1 K-1 | Conductivity |
| `thermal.bedrock_density` | 3300 kg m-3 | Density |
| `thermal.c_bedrock` | 1000 J kg-1 K-1 | Specific heat capacity |
| `surface.T_offset` | 0.0 K | Ice-free ground minus mean air temperature |

Outputs: `T_bedrock` (K, bottom level first) and `bedrock_heat_flux` (W m-2),
which can also be read and saved under their PISM names, `litho_temp` and
`heat_flux_from_bedrock`.
For a restart, save `T_bedrock` and `geothermal_heat_flux` and keep the same
`numerics`: `T_bedrock` without `geothermal_heat_flux`, or with another number
of levels, is refused, as a saved `basal_heat_flux` is the flux at the top of
the bedrock, not the geothermal flux. Also save `bedrock_heat_flux` for an
exact restart; without it, the top flux is first that of the `T_bedrock`
profile.

## Method

Each column solves `rho c dT/dt = k d2T/dz2` (no advection, no horizontal
conduction, no source) with finite volumes and implicit Euler, on fixed levels
below the bedrock top.

- Bottom: the geothermal flux (`state.geothermal_heat_flux`).
- Top: the temperature of the ice base under grounded ice, the mean air
  temperature on ice-free land, the pressure-melting point under water.
- Start: `T_bedrock` if given as input, otherwise the steady linear profile
  through the top temperature at the first update.

Coupling with the ice is implicit. The change of the bedrock temperature over
a step is affine in the top temperature, so the bedrock is first solved for
two top temperatures, which gives the flux at the top as a linear function of
the ice basal temperature:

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

The module reuses the enthalpy module for the schedule of the vertical update
(`vertical_update_dt`), the pressure-melting point (`compute_pmp_tf`, also for
the sea floor) and the temperature of the ice base (`compute_T_tf`); the
grounded mask of the thickness module (`compute_grounded_mask`), as the
enthalpy module, so both agree on the columns in contact with the ocean; and
the stretched vertical grid of iceflow (`compute_zeta`). The columns are solved
with the Thomas solver shared with the enthalpy module
(`solve_tridiagonal_thomas` in `igm.utils.math`); the solve for the second top
temperature is a single column, as all columns share the matrix. The top
temperatures are compiled with tf.function, the column solve with XLA.
