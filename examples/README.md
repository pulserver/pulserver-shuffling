# Starting prescriptions

The JSON files in `protocols/` name a sequence plugin, its options and overrides
in Pulserver protocol-wire units. Standard timing keys use integer microseconds. User entries retain
their declared console units; for example, PD-FSE peripheral TR uses milliseconds. The release build resolves the current defaults and
records units for every parameter; it rejects unknown or hidden overrides.

The small matrices are for functional checks. Prescribe the coil, position,
coverage and intended contrast at the site, and review scanner validation
before acquisition. Reconstruction requirements are described in the manual.

The installer saves the resolved examples with its manual. With the interpreter
protocol-import helper installed, it also adds native library protocols at the
chosen index, using the site's existing Pulserver-Example template.
