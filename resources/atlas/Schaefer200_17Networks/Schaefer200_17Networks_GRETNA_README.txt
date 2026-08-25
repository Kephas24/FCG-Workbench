Schaefer-200 / 17 Networks for GRETNA
======================================

Recommended GRETNA atlas:
  Schaefer2018_200Parcels_17Networks_order_FSLMNI152_3mm.nii

Official source image:
  Schaefer2018_200Parcels_17Networks_order_FSLMNI152_1mm.nii

Official parcel lookup table:
  Schaefer2018_200Parcels_17Networks_order.txt

Source:
  Thomas Yeo Lab, Computational Brain Imaging Group (CBIG)
  https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI

Spatial compatibility:
  - Official image: FSL MNI152, 1 mm, 182 x 218 x 182.
  - GRETNA image: FSL/SPM MNI152, 3 mm, 61 x 73 x 61.
  - The 3 mm image was resampled from the official 1 mm label image with
    nearest-neighbour interpolation onto the exact grid used by this project.
  - Its shape, affine, qform and sform match the existing validated Schaefer-400
    GRETNA atlas; the grid also matches HC001F.nii and GRETNA AAL90_3mm.nii.
  - All integer labels 1 through 200 remain present after resampling.
  - Minimum parcel size at 3 mm is 41 voxels; median is 189.5 voxels.

Integrity:
  - Official compressed image SHA-256: 360d582d9cc12946a1f6eb7fc3a79789d04bbba43f14376920f02011611034f6
  - Official lookup table SHA-256: 8b6f9643d8ba87e12062b22e164e82835a18ee63055119f92ce2ca5c6688dc95
  - FCG validates the installed atlas resources with its checksum manifest.

Important:
  Use the 3 mm file only for functional images normalized to the same
  61 x 73 x 61 MNI grid. Do not use the CAT12 MNI152NLin2009cAsym image
  with these GRETNA-normalized functional data.

Citation:
  Schaefer A, Kong R, Gordon EM, et al. Local-global parcellation of the
  human cerebral cortex from intrinsic functional connectivity MRI.
  Cerebral Cortex. 2018;28(9):3095-3114.
  https://doi.org/10.1093/cercor/bhx179
