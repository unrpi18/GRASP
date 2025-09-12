import os 
import nibabel as nib
from nibabel.processing import resample_from_to
from argparse import ArgumentParser

def main(args):
    source_dir = args.source_dir
    
    all_ct_files = sorted([
        os.path.join(source_dir, "imagesTr", x) 
        for x in os.listdir(
            os.path.join(source_dir, "imagesTr")
        ) if x.endswith("CT.nii.gz")
    ])

    all_pet_files = sorted([
        os.path.join(source_dir, "imagesTr", x)  
        for x in os.listdir(
            os.path.join(source_dir, "imagesTr")
        ) if x.endswith("PT.nii.gz")
    ])

    all_seg_files = sorted([
        os.path.join(source_dir,"labelsTr", x)  
        for x in os.listdir(
            os.path.join(source_dir, "labelsTr")
        ) 
    ])

    get_file_name = lambda x: x.split("/")[-1]

    for ct_path, pet_path, label_path in zip(all_ct_files, all_pet_files, all_seg_files):
        ct_nib, pet_nib, label_nib = nib.load(ct_path), nib.load(pet_path), nib.load(label_path)
        if ct_nib.shape != pet_nib.shape:
            print(f"Interpolating PET {pet_path} from {pet_nib.shape} to {ct_nib.shape}")
            pet_nib = resample_from_to(pet_nib, ct_nib, order=3)
            assert pet_nib.shape == ct_nib.shape, f"Expected to get same shape for CT and PET, but got {ct_nib.shape} and {pet_nib.shape}"
        if ct_nib.shape != label_nib.shape:
            print(f"Interploting Label {label_path} from {label_nib.shape} to {ct_nib.shape}. This shold not happen often!")
            label_nib = resample_from_to(label_nib, ct_nib, order=0)
            assert label_nib.shape == ct_nib.shape, f"Expected to get same shape for CT and Label, but got {ct_nib.shape} and {label_nib.shape}"
        
        print("Saving CT")
        os.makedirs(os.path.join(source_dir,"imagesTr_resampled"), exist_ok=True)
        nib.save(
            ct_nib,
            os.path.join(source_dir,"imagesTr_resampled",get_file_name(ct_path))
        )
        
        print("Saving PET")
        os.makedirs(os.path.join(source_dir,"imagesTr_resampled"), exist_ok=True)
        nib.save(
            pet_nib,
            os.path.join(source_dir, "imagesTr_resampled",get_file_name(pet_path))
        )

        print("Saving Label")
        # we only consider the label 1: primary tumor (GTVp), remove the other labels for lymph nodes(set to background)
        label = label_nib.get_fdata()
        label[label != 1] = 0
        label_nib = nib.Nifti1Image(label, label_nib.affine)
        os.makedirs(os.path.join(source_dir,"labelsTr_resampled"), exist_ok=True)
        nib.save(
            label_nib,
            os.path.join(source_dir, "labelsTr_resampled",get_file_name(label_path))
        )
        
        print(f"Success for image {ct_path}, {pet_path} and {label_path}")

if __name__ == '__main__':
    parser = ArgumentParser("Script to extract fingerprint from a given dataset")
    parser.add_argument("--source_dir", type=str, help = "From which images shoudle it be sampeled to.")
    main(parser.parse_args())