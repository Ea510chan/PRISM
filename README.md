# PRISM project page

This branch serves the PRISM project website from its root with GitHub Pages.

## Preview

Run `python -m http.server 8000` from the repository root and open <http://localhost:8000>.

## Registration comparison

The viewer displays five scan pairs, Scene 1 through Scene 5. Open `#scene=1` through `#scene=5` to select one directly. Each scene compares the input scans, Ground Truth, PRISM, UMERegRobust, DFAT and PARE-Net with a shared camera.

Each directory under `static/pointclouds/scene-*` contains a reference scan and a source scan. Each binary file contains consecutive XYZ triples as little-endian float32 values. The scene index in `static/pointclouds/scenes.json` supplies the point counts, relative rotation angles, row-major source-to-reference transforms and registration errors.
