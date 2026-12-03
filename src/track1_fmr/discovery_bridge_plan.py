"""Freeze the first prospective transport/persistence and proposal comparison on MEVA."""

import argparse

from track1_fmr.discovery_backbone import freeze

# Lexicographically first unused clip per fold-2 scoring camera after excluding
# the five existing discovery_backbone tags through transport_fold2_heldout_v1.
CLIPS = (
    "2018-03-07.10-25-01.10-30-01.school.G328",
    "2018-03-05.13-10-00.13-15-00.school.G423",
    "2018-03-07.11-20-00.11-25-00.hospital.G476",
    "2018-03-05.10-45-01.10-50-01.bus.G505",
)
# Reuse the existing fit without changing any coefficients after fold-2 scoring.
FIT_CLIPS = (
    "2018-03-05.10-40-00.10-45-00.hospital.G479",
    "2018-03-07.17-00-00.17-05-00.bus.G331",
    "2018-03-07.17-25-01.17-30-01.hospital.G436",
    "2018-03-11.16-30-00.16-35-00.school.G299",
    "2018-03-11.17-10-00.17-15-00.school.G639",
)
PARAMS = {"motion_prob": 0.2, "sigma_adv": 16.0, "sigma_bg": 16.0, "sigma_stay": 10.0}

# Primary endpoint: equally weight the within-camera paired mean of the original
# coupled score minus the 95%-stay score. A camera with no probes is unsupported.
# Secondary: hold stay mass fixed and compare changed-outcome allocation for
# coupled, wrong-donor, independent and local Gaussian brightness noise. Also report pooled and changed-only
# losses and the number of transitions and cameras that supplied evidence.
# A negative mean across supported cameras is descriptive. Advance the
# forecasting candidate to a point/visibility experiment only with all four
# cameras supported, a negative primary difference on each camera, and a
# negative camera-macro changed-only score difference against each matched control. Otherwise keep the
# baseline and isolate the failing term on fit-side data before a fresh test.
#
# Entrance evaluation is independent of the pixel decision. Compare continuous
# raw-frame proposals at the same caps and with the same declaration rule.
# Freeze the review scorer alongside both methods. Readiness for integration
# additionally requires the existing anchor, burst-precision and runtime gates.
SOURCES = (
    "discovery_bridge_plan",
    "discovery_persistence",
    "proposal_compare",
    "proposal_review",
    "cctv_runner",
    "cctv_models",
    "cctv_scorer",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    plan = freeze(
        args.tag,
        "track1_fmr.discovery_transport:make_experiment",
        list(CLIPS),
        frames=600,
        max_probes=16,
        max_pixels=8192,
        params=PARAMS,
        sources=[f"src/track1_fmr/{name}.py" for name in SOURCES],
        fold="cam_fold_2",
        fit_clips=FIT_CLIPS,
    )
    print(f"Frozen {plan['tag']} with {len(plan['clips'])} development prefixes.")


if __name__ == "__main__":
    main()
