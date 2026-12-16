# Frozen milestone inputs

These files are byte-preserving exports of existing curated observations and source policies, not newly assigned observations or a new split. `manifest.json` records every original path and SHA256. Original dated exports remain preserved locally. `sle_v1/inputs/metadata.json` documents observations, branch assignments, source uncertainty, roles, pure-property provenance and historical leakage limitations. The workbook under data/input remains the original source for the joint pure-property evidence.

The full export includes reserved roles for traceability. Supported verification runners select only allowed training/validation rows; presence in this directory is not authorization to fit or tune on the primary panel. Pure property spreads and reported mixture uncertainty are retained. Missing physical uncertainty remains unassigned; numerical tolerances are not experimental SDs.

`nrtl_v1` retains conventional observations and old Code11 parameter seeds for identical optimizer initialization. These seeds are model-derived quantities, not measurements. Old conventional properties may include SLE-derived estimates; the joint pure-property model independently excludes those source records as documented in its reports.
