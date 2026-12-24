# SRAM array whose ports MAGIC shorts

Layout and schematic of an array of 4 × 16 SRAM cells, which reproduce
[#1115](https://github.com/iic-jku/kpex/issues/1115). Each of its cells `SP6TBulkConn` has the label `bl`
also on the net of `vss`, so that MAGIC shorts `bl[0]` … `bl[15]` and `vss` in the modes with resistances.

Source: `arraymagiccase.tar.gz`, [attached to #1115](https://github.com/user-attachments/files/36771689/arraymagiccase.tar.gz),
used with permission. The bytes of the two files are unchanged:

- `SP6TArray_4X16BC_conn.oas`: SHA-256 `9bdafd562d1d5981c3b2ee31a28eaac29c74d1f6cbdfc693348574aa5b3e8e53`
- `SP6TArray_4X16BC_conn.spi`: SHA-256 `9bc717c174352562d2c9c4f4b1ac2381c12be1efb7c12a60fd34c2b6af2da2cb`
