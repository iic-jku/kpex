# Schottky diodes inside enclosing rings

Layouts and reference netlists from [IHP-Open-PDK PR #83](https://github.com/iic-jku/IHP-Open-PDK/pull/83),
commit `ce761be38c9ce22cd45a441f15f108341fa201f4`, under Apache-2.0 (IHP PDK Authors).
The original GDS bytes are preserved inside gzip archives.

The three diodes have multiplicities 1, 2 and 4. Their surrounding p-tap ring
must not short their six signal nets to the substrate. The second layout adds
p-tap straps between rings, which must not enlarge the diode substrate terminal.

Source directory: `ihp-sg13g2/libs.tech/klayout/tech/lvs/testing/testcases/unit/diode_devices`.
