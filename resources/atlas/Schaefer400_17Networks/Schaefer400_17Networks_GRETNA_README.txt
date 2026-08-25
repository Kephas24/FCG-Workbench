Schaefer-400 / 17 Networks for GRETNA
======================================

Recommended GRETNA atlas:
  Schaefer2018_400Parcels_17Networks_order_FSLMNI152_3mm.nii

Official source image:
  Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii

Official parcel lookup table:
  Schaefer2018_400Parcels_17Networks_order.txt

Source:
  Thomas Yeo Lab, Computational Brain Imaging Group (CBIG)
  https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI

Spatial compatibility:
  - Official image: FSL MNI152, 1 mm, 182 x 218 x 182.
  - GRETNA image: FSL/SPM MNI152, 3 mm, 61 x 73 x 61.
  - GRETNA 3 mm image was resampled from the official 1 mm label image
    with nearest-neighbour interpolation onto the exact grid of the
    normalized functional data used in this project.
  - The 3 mm affine and shape exactly match HC001F.nii and GRETNA's
    AAL90_3mm.nii grid.
  - All integer labels 1 through 400 remain present after resampling.
  - Minimum parcel size at 3 mm is 24 voxels.

Important:
  Use the 3 mm file only for functional images normalized to the same
  61 x 73 x 61 MNI grid. Do not use the older CAT12 MNI152NLin2009cAsym
  image with these GRETNA-normalized functional data.

Citation:
  Schaefer A, Kong R, Gordon EM, et al. Local-global parcellation of the
  human cerebral cortex from intrinsic functional connectivity MRI.
  Cerebral Cortex. 2018;28(9):3095-3114.
  https://doi.org/10.1093/cercor/bhx179
