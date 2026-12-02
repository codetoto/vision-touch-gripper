# Validation — 2026-12-02

- Local Anaconda: 7 unittest tests passed, including Streamlit AppTest initial render, save and simulation flow.
- Local Python: FCN checkpoint best_epoch012_val0.6905.pt loaded with strict state-dict validation and weights_only=True.
- Synthetic RGB image produced a finite (3,224,224) map and three finite ROI medians and brightness-dispersion values.
- No physical gripper, force sensor, COM connection, or camera was actuated or validated.
- Browser camera permissions, remote deployment and accuracy on real object images remain untested.
