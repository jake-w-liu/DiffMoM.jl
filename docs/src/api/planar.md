# Planar Spectral-Domain MoM

API for the shielded multilayer planar solver. See
[Shielded Planar Spectral-Domain MoM](../formulations/06-planar-spectral-mom.md)
for the formulation, conventions, and a worked example.

Fabrication import APIs are listed in [Planar Artwork](planar-artwork.md).
Native project APIs are listed in [Planar Native Projects](planar-native.md).
Databank and response APIs are listed in [Planar Networks and Outputs](planar-networks.md).
Rational fitting, passivity certification, and SPICE synthesis are listed in
[Planar Rational Models](planar-rational.md).

## Keywords of many functions

These keywords mean the same in every planar function that has them.

| Keyword | Meaning |
|---------|---------|
| `mx`, `my` | Numbers of box modes in x and y. The default follows the cells or the triangles. |
| `block` | Number of modes that are summed at once. It changes the time, not the result. |
| `surface_zs` | Surface impedance of the sheets in ohms per square: one number, or a vector with an entry for each sheet. |
| `sheet_coupling_zs` | Matrix of impedances between the sheets, see [`planar_two_sheet_zs`](@ref). |
| `via_sigma`, `volume_sigma` | Conductivity of the vias and of the metal volumes in S/m. The default `Inf` stands for metal without loss. |
| `method` | Way of the solution, see [`solve_planar`](@ref). |
| `retain_matrix` | `false` returns the result without its matrix, which takes less memory. |
| `rtol` | Largest relative error of the port voltages that a solution may have. |
| `maxiter` | Largest number of GMRES iterations of a port. The default 0 stands for a multiple of the number of unknowns. |
| `memory`, `restart` | Number of vectors that GMRES keeps, and whether it starts again after them. `restart=false` keeps all of them. |
| `precondition` | `false` solves without the preconditioner. |
| `port`, `voltages`, `incident_waves` | Excitation of a solved network: the number of the driven port, the voltages of all ports, or the power waves that enter all ports. |
| `variables` | Values that replace those of variables in a project, such as `Dict("W" => 0.2)`. |
| `ascent` | `true` reads a project file in the older ASCENT convention, see [Planar Projects](../advanced/planar-projects.md). |
| `component_response` | Function that returns the response of components which the project does not describe, see [Planar Projects](../advanced/planar-projects.md). |
| `terminal_ground`, `ground_direction` | Cover that serves as the ground of ports inside the box: `:below`, `:above`, or `:auto` for the nearest one that conducts. |
| `title`, `width`, `height` | Title of a plot, and its size in pixels. |
| `max_bytes` | Limit of the memory for the arrays. A larger request is an error before the work begins. The default is the memory that is free at this moment. |
| other names with `max_` | Limits of the size of a file or a problem in the unit of the name. They protect against damaged files and mistakes in the input, and can be raised. |

## Geometry, assembly and solution

```@docs
PlanarLayer
PlanarTerminator
PlanarStackup
CellGrid
BoundaryKind
TERM_PEC
TERM_PMC
TERM_SURFACE
TERM_OPEN
TERM_GND
TERM_SPACE
SidewallKind
WALL_PEC
WALL_PMC
SheetLevel
PlanarPort
PlanarPortImpedance
planar_power_waves
planar_wave_voltages
planar_s_to_y
planar_terminal_returns
planar_floating_bridge
PlanarContractedResult
planar_contract_ports
PlanarSourceResult
solve_planar_contracted
planar_interfaces
planar_k0_layer
planar_validate
sheet_level
rasterize_rect!
rasterize_poly!
ViaKind
VIA_UNIFORM
VIA_TAPER
ViaLevel
via_level
VolLevel
vol_level
BrickLevel
brick_level
build_planar_basis
planar_basis_count
PlanarBasisSet
PlanarModeGrid
planar_mode_grid
assemble_planar_z
PlanarPol
TE_POL
TM_POL
PlanarCascade
planar_mode_cascade
planar_modal_voltage
PlanarProblem
PlanarResult
PlanarUFFTOperator
PlanarUFFTResult
planar_ufft_operator
solve_planar_ufft
PlanarConformalMesh
planar_conformal_mesh
planar_refine_conformal
planar_refine_conformal_uniform
PlanarConformalPort
PlanarConformalProblem
PlanarConformalResult
PlanarConformalUFFTOperator
PlanarConformalUFFTResult
PlanarConformalDefectResult
planar_conformal_ufft_operator
solve_planar_conformal_ufft
solve_planar_conformal_defect
assemble_planar_conformal_z
solve_planar_conformal
planar_conformal_current_maps
PlanarHybridProblem
PlanarHybridResult
PlanarHybridUFFTOperator
PlanarHybridUFFTResult
assemble_planar_hybrid_z
planar_hybrid_ufft_operator
solve_planar_hybrid
solve_planar_hybrid_ufft
planar_hybrid_current_maps
PlanarConformalLayout
build_planar_conformal_layout
PlanarCurrentMap
planar_current_maps
write_planar_current_csv
build_planar_problem
solve_planar
planar_sparams
planar_y_to_s
write_touchstone
PlanarRoughness
HammerstadRoughness
HurayRoughness
planar_skin_depth
roughness_factor
planar_surface_zs
PlanarConductorLayer
planar_layered_surface_zs
planar_two_sheet_zs
PlanarAxialRefinement
planar_refine_axial
solve_planar_axial
PlanarParam
planar_default_params
planar_param_values
planar_with_params
planar_objective_gradient
PlanarReferencePlane
PlanarCalibratedResult
planar_reference_planes
PlanarCalibration
planar_s_to_t
planar_t_to_s
planar_line_calibrate
planar_calibration_apply
planar_embed_2port
embed_ports
deembed_cocal_group
planar_mixed_mode
planar_line_standards
DoubleDelayCal
planar_line_abcd
deembed_ports
deembed_port_extension
deembed_double_delay_calibrate
deembed_double_delay_apply
PlanarDoubleDelayCalibration
planar_double_delay_calibrate
planar_group_double_delay_calibrate
planar_cocalibrate
planar_group_line_standards
planar_floating_line_standards
planar_y_to_abcd
planar_abcd_to_y
RLGC
MulticonductorRLGC
PiModel
InductorParams
planar_line_params
planar_rlgc
planar_rlgc_sweep
planar_pi_model
planar_inductor
PlanarSweep
planar_sweep_abs
PlanarResonance
planar_box_resonances
PlanarCircuit
PlanarCircuitResult
circuit_add_rlc!
circuit_add_network!
circuit_add_line!
circuit_add_transformer!
solve_planar_circuit
planar_circuit_sparams
PlanarSpiceLibrary
PlanarSpiceModel
planar_read_spice
planar_read_spectre
planar_spice_model
circuit_add_spice!
planar_spice_sparams
planar_port_incidence
circuit_add_em!
PlanarSubdivision
PlanarSubdivisionResult
planar_subdivide
solve_planar_subdivision
planar_subdivision_currents
PlanarPolygon
PlanarVia
planar_normalize_polygon
PlanarPin
PlanarShapePolygon
PlanarShapeVia
PlanarShape
planar_line
planar_bend
planar_curved_bend
planar_taper
planar_step
planar_tee
planar_cross
planar_coupled_lines
planar_broadside_coupled_lines
planar_radial_stub
planar_spiral
planar_spiral_inductance
planar_mim_capacitor
planar_parallel_plate_capacitance
planar_via_array
planar_air_bridge
planar_interdigital_capacitor
planar_pin
planar_transform
planar_attach
planar_layout_dict
planar_pin_port_dict
planar_layout_bbox
PlanarLayout
build_planar_layout
planar_layout_problem
planar_connectivity
LayoutPolygon
PlanarLayoutDocument
read_gdsii
read_dxf
layout_planar_layout
layout_planar_problem
PlanarProject
PlanarProjectModel
PlanarProjectResult
planar_project_from_dict
planar_project_dict
load_planar_project
write_planar_project
planar_project_value
planar_material_preset
planar_project_metal_zs
planar_project_source_modes
planar_project_layout
planar_project_frequencies
solve_planar_project
planar_project_sweep
plot_planar_layout
plot_planar_currents
save_planar_plot
assemble_planar_z_ufft
PlanarRadiationPattern
planar_radiation_stack
planar_farfield
planar_radiated_power
write_planar_radiation_csv
planar_radiation_metrics
plot_planar_radiation
```
