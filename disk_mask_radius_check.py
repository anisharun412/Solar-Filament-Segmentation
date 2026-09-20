# ============================================================================
# Where does the ground truth actually live, radially?
#
# Paste into your running Kaggle session AFTER Cell 9. Needs RECORDS + GEOM_TR.
# CPU only, ~5 s. Safe to run while training is going.
#
# WHY THIS MATTERS. Two things collide near the limb:
#   1. limb_correct() divides by the azimuthal median profile, which is SMALL
#      out there. Dividing by a small number amplifies noise - visible as the
#      heavy granulation in the near-limb crops of Cell 11.
#   2. the inference disk mask is `rr <= r * 0.995`, which is an arbitrary
#      number I picked, not a measured one.
# So the model is asked to predict in an annulus that is (a) noisy and
# (b) possibly never labelled. Every blob it finds there is a pure FP.
#
# The disk mask is applied at INFERENCE ONLY (predict_image), so whatever this
# prints can be adopted without retraining anything.
# ============================================================================
import numpy as np

rel = []          # radius of each GT polygon vertex, as a fraction of disk radius
rel_out = []      # outermost vertex of each filament
for rid, rec in RECORDS.items():
    if rec["stem"] not in GEOM_TR.index:
        continue
    g = GEOM_TR.loc[rec["stem"]]
    cx, cy, R = float(g["cx"]), float(g["cy"]), float(g["r"])
    for p in polys_of(rec):
        d = np.sqrt((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2) / max(R, 1.0)
        rel.append(d)
        rel_out.append(d.max())

rel = np.concatenate(rel)
rel_out = np.array(rel_out)

print(f"GT polygon vertices: {len(rel):,} from {len(rel_out):,} filaments\n")
print("normalised radius r/R of GT vertices:")
for q in (50, 90, 95, 99, 99.5, 99.9, 100):
    print(f"  p{q:<5} {np.percentile(rel, q):.4f}")

print("\nfraction of filaments whose OUTERMOST vertex exceeds a candidate mask:")
for c in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995):
    lost_f = (rel_out > c).mean()
    lost_v = (rel > c).mean()
    area = 1 - c ** 2          # fraction of disk AREA you stop predicting on
    print(f"  mask r<{c:.3f}  ->  {100*lost_f:5.2f}% of filaments clipped, "
          f"{100*lost_v:5.2f}% of vertices lost, "
          f"removes {100*area:5.1f}% of disk area from consideration")

print("""
HOW TO READ THIS
  Pick the tightest mask whose 'filaments clipped' is still ~0. That buys you
  the FP suppression in the noisy annulus for free.
  Note 'removes X% of disk area' is the FP surface you delete: a mask at 0.96
  drops ~8% of the disk, and that 8% is the noisiest 8%.
  Careful: a filament only needs to be CLIPPED, not deleted, to fall below the
  IoU>0.5 cliff - so weight 'filaments clipped' heavily, not just the vertex %.

TO ADOPT  (inference only, no retraining):
  in Cell 17 predict_image, change the last line's 0.995 to your chosen value,
  then re-run Cells 21-22. Or grid it: add the mask radius as a 4th axis in
  Cell 21 alongside threshold / min_area / close_kernel.
""")
