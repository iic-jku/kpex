# Reading an indexed extraction geometry

A 2.5D run with a binary result (`--pex-result-format pb`, the default) saves the shapes of its circuit
as an indexed extraction geometry, `<cell>_k25d_pex_geometry.pbi`, next to the connectivity snapshot
`<cell>_k25d_pex_connectivity.pb` whose net and device IDs it refers to. `dump_geometry.py` reads it
without KLayout, and reads only the chunks that a selection needs.

For example, of the standard cell `sg13g2_a21o_1` of the tests, from the root of the repository:

```bash
kpex extract --pdk ihp-sg13g2 --2.5D --mode CC \
    --layout testdata/designs/ihp-sg13g2/sg13g2_a21o_1/sg13g2_a21o_1.gds.gz --out-dir output
RUN=output/sg13g2_a21o_1__sg13g2_a21o_1
```

List the layers and nets, with the layers each net has shapes on:

```bash
python -m examples.indexed_geometry.dump_geometry $RUN/sg13g2_a21o_1_k25d_pex_geometry.pbi \
    --connectivity $RUN/sg13g2_a21o_1_k25d_pex_connectivity.pb --list
```

Print the shapes of a net on one LVS layer, with names from the list, as protobuf text of
`kpex.layout.ExtractionGeometry`:

```bash
python -m examples.indexed_geometry.dump_geometry $RUN/sg13g2_a21o_1_k25d_pex_geometry.pbi \
    --connectivity $RUN/sg13g2_a21o_1_k25d_pex_connectivity.pb --net VDD --layer metal1_n_mom
```

Nets without a label have generated names such as `$4`, which the shell needs quoted: `--net '$4'`.
`--net` and `--layer` repeat. `--window X1 Y1 X2 Y2` keeps the shapes whose bounds touch that box,
in database units. A terminal region is always printed whole. Without options, the whole geometry
is printed.
