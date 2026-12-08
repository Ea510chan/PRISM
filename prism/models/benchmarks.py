"""The published benchmark name is also its test metadata filename stem."""

TEST_SPLITS = {
    "kitti": {"test": "KITTI", "larot": "LaRotKITTI"},
    "nuscenes": {"test": "nuScenes", "larot": "LaRotNuScenes"},
}

BENCHMARK_FAMILY = {
    name: family for family, splits in TEST_SPLITS.items() for name in splits.values()
}
