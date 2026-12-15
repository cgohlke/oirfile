..
  This file is updated by setup.py. Do not edit.

Revisions
=========

2026.12.16

- Add Omp2infoFile class to read matl.omp2info files.
- Remove matl.omp2info support from MpoirFile (breaking).
- Add MpoirFile.thumbnail property.

2026.12.12

- Fix T coordinate scale when first timestamp is nonzero (#5).
- Update shared code.
- Improve docstrings.

2026.10.22

- Support MPOIR archives via MpoirFile class.
- Read OirFile.producer software name from file header.
- Recover blocks by walking chain when index is unusable (untested).
- Warn when returning partial data from OIR files.
- Preserve gaps of missing planes in partial OIR files.
- Fix reading planes truncated mid-sample.
- Fix UID axis parsing with order-independent matching.
- Fix reading multi-channel line scans.
- Use struct.unpack_from when possible.

2026.9.6

- Fix reading snapshot (COLOR2D) OIR files.

2026.7.28

- Fix spatial and time coordinates.
- Add OirFile.timestamps, scanner, and is_linescan properties.

2026.7.10

- Fix reading reference images.
- Fix main image display when file also contains reference image.
- Add option to memory-map OIR files.
- Support multifile OIR (#4).
- Support Python 3.15.

2026.4.25

- Use full name unit strings in coord_units (breaking).
- Drop support for numpy 2.0 (SPEC0).

2026.4.18

- Omit axes from coords when no meaningful metadata is available (breaking).
- Add OirReference class for reference images and their line ROI coordinates.
- Add thumbnail and reference properties to OirFile (#3).
- Add coord_offsets and coord_scales properties to OirFile.
- Add bitspersample and colortype properties to OirFile.
- Normalize colortype "GlayScale" to "GrayScale".
- Use per-frame positions for lambda (L) axis coordinates.

2026.3.28

- Fix reading long line scan where Y exceeds per-frame height.

2026.3.8

- Initial alpha release.
