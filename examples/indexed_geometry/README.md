# Reading an indexed extraction geometry

A 2.5D run with a binary result (`--pex-result-format pb`, the default) saves the shapes of its circuit
as an indexed extraction geometry, `<cell>_k25d_pex_geometry.pbi`, next to the connectivity snapshot
`<cell>_k25d_pex_connectivity.pb` whose net and device IDs it refers to. `dump_geometry.py` reads it
without KLayout, and reads only the chunks that a selection needs.

```bash
kpex extract --pdk sky130A --2.5D --mode CC --layout inv.gds --out-dir output
```

List the layers and nets, with the layers each net has shapes on:

```bash
python -m examples.indexed_geometry.dump_geometry RUN_DIR/inv_k25d_pex_geometry.pbi \
    --connectivity RUN_DIR/inv_k25d_pex_connectivity.pb --list
```

Print the shapes of a net on one LVS layer, as protobuf text of `kpex.layout.ExtractionGeometry`:

```bash
python -m examples.indexed_geometry.dump_geometry RUN_DIR/inv_k25d_pex_geometry.pbi \
    --connectivity RUN_DIR/inv_k25d_pex_connectivity.pb --net VDD --layer met1
```

`RUN_DIR` is the run directory below `--out-dir` that the run reports. `--net` and `--layer` repeat.
`--window X1 Y1 X2 Y2` keeps the shapes whose bounds touch that box, in database units. A terminal
region is always printed whole. Without options, the whole geometry is printed.
