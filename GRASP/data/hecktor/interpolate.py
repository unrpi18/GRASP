import os 
import nibabel as nib
from nibabel.processing import resample_from_to
from argparse import ArgumentParser
from loguru import logger
from ana.interpolate import interpolate
def main(args):
    anaseg_dir = args.anaseg_dir
    seg_dir = args.seg_dir
    output_dir = args.output_dir
    all_ana_files = sorted([
        os.path.join(anaseg_dir, x) 
        for x in os.listdir(
            anaseg_dir
        ) if x.endswith("CT.nii.gz")
    ])

    all_seg_files = sorted([
        os.path.join(seg_dir, x)  
        for x in os.listdir(
            seg_dir
        ) if x.endswith(".nii.gz")
    ])
    
    for anaseg_path, seg_path in zip(all_ana_files, all_seg_files):
        combined_data = interpolate(anaseg_path, seg_path)
        basename = os.path.basename(anaseg_path)
        new_basename = basename.replace("CT.nii.gz", "interpolated_ANASEG.nii.gz")
        output_file = os.path.join(output_dir, new_basename)
        logger.info(f"Saving the interpolated file to {output_file}")
        
        nib.save(nib.Nifti1Image(combined_data, nib.load(anaseg_path).affine), output_file)
    
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--anaseg_dir", type=str, required=True)
    parser.add_argument("--seg_dir", type=str, required=True)
    args = parser.parse_args()
    main(args)