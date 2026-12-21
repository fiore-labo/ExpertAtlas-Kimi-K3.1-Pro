# presets (tools/weights/presets/)

ROOT-relative files that `k31-install.sh init` and `upgrade` put under the root (`~/expertatlas/kimi31`), each one only where there is
none (a file there is kept). They are the publishers' 3/4-bit experts for Pendant 4 (`pendant4-map.bin`):

- `weights/combos/combo-2980f3d5.json`: the experts combination "EXL3-3/4 · Pendant 4" = the parts
  `experts-exl3-3-957a2cfd` + `experts-mxfp4-957a2cfd` (made by `k31-weights make ... --format exl3-3+mxfp4` over
  pendant4-map; the names follow from the map, so they are the same on every fleet)
- `weights/mixes/mix-17192-*.{json,u8,usage}`: its tables (which experts are MXFP4: 17,192 of 82,432):
  `5c2a2313` coding default, `3805ab5f` the table of the placement place-p4-25, `01e21cb9` set A
- `weights/placements/place-p4-25.{json,map}`: the placement "coding default" (25 % of the expert work on the Pendants)
- `panel/usage/seed-ops8.json`: the counts these were chosen by (routed counts only, no text); the first optimisation data
