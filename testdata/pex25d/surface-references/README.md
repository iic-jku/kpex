# FasterCap and STL surface references

These outputs were generated from core main at `216b09b50b77e54672559d7f407003c3a0e67194`, before shared scene solids were introduced. No field solver is run.

- Four shipped PDK stacks, each with four partially overlapping metal rectangles and field margins of 8 µm and 2.5 µm
- The website and Gmsh `two_nets.pex25d` examples, copied here so tests need no sibling checkout
- FasterCap export with `write_stl=true`

The `.lst` references preserve material permittivities and conductor grouping exactly. The tab-separated references preserve each exported surface's bounding box, area, oriented volume integral and horizontal area by height and orientation. They compare geometry independently of facet ordering and triangulation, without committing large meshes. They do not establish numerical solver accuracy or pin every individual facet.

Coordinate units are µm, area units µm² and volume-integral units µm³. The numeric tolerance accounts for the exporter's 12-significant-digit coordinates and remains below the input grid. Analytic unit-square tests check the summary calculation and its sensitivity to missing and reversed facets.

Input examples originate from `iic-jku/kpex-website` (`data/pex25d/two_nets.pex25d`) and `iic-jku/kpex-plugin-gmsh` (`testdata/two_nets.pex25d`). Shipped-stack inputs are constructed by `shipped_stack_scene` in the regression test.
