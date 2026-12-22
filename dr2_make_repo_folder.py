"""Collect everything that belongs in the GitHub repo into ./repo_upload (no data, no esmini binaries).

Usage:  python3 dr2_make_repo_folder.py
Then drag the CONTENTS of repo_upload/ into GitHub's "Upload files" page (folders keep their structure).
"""
import os
import shutil

OUT = "repo_upload"
CODE = ["dr2_geometry.py", "dr2_driver.py", "dr2_step0_tools.py", "dr2_step0_vos_4tu.py", "dr2_step0b_vos_extract.py",
        "dr2_step0_av2_coverage.py", "dr2_step3_tune.py", "dr2_step3_grid.py", "dr2_step4_calibrate.py",
        "dr2_step5_build_demo.py", "dr2_step5_video.py", "curve_demo_template.html", "dr2_make_repo_folder.py",
        "README.md", "requirements.txt"]
RESULTS = ["step3_out/model_params.json", "step3_out/grid_results_calibrated.csv",
           "step3_out/fig_step3_heatmaps_calibrated.png", "step3_out/fig_step3_clothoid_direction_calibrated.png",
           "step4_out/calibration.json", "step4_out/lon_calibrated.json", "step4_out/test_results.json",
           "step4_out/fig_step4_v85_radius.png", "step4_out/simcheck.csv", "step0_out/vos4tu/curves.csv",
           "step0_out/av2/coverage.txt", "curve_demo.html"]
SCEN = ["R60_A35_w325_L", "R100_A35_w325_L", "R250_A35_w325_R", "R800_A35_w350_L", "R800_A35_w375_L"]


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "results")); os.makedirs(os.path.join(OUT, "scenarios"))
    missing = []
    for f in CODE:
        (shutil.copy(f, OUT) if os.path.exists(f) else missing.append(f))
    for f in RESULTS:
        (shutil.copy(f, os.path.join(OUT, "results")) if os.path.exists(f) else missing.append(f))
    for n in SCEN:
        for ext in (".xodr", "_playback.xosc"):
            f = os.path.join("step3_out", "roads", n + ext)
            if os.path.exists(f):
                shutil.copy(f, os.path.join(OUT, "scenarios"))
    n = sum(len(fs) for _, _, fs in os.walk(OUT))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs) / 1e6
    print(f"{OUT}/: {n} files, {size:.1f} MB")
    if missing:
        print("missing (run the step first, or ignore if not needed):", missing)
    print("Video: upload dr2_curves_video.mp4 to the website repo (or a GitHub release), not here, if > 25 MB.")


if __name__ == "__main__":
    main()
