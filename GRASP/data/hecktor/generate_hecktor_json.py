import json
import os
import numpy as np
np.random.seed(999)
import nibabel as nib
import pandas as pd

import itertools

from argparse import ArgumentParser


def find_all_files(path):
    found_complete_files = []
    cts = sorted([os.path.relpath(os.path.join(path,"hecktor2022_training","imagesTr_resampled",x), path) 
                 for x in os.listdir(os.path.join(path,"hecktor2022_training","imagesTr_resampled")) 
                 if x.endswith("CT.nii.gz")])
    anas = sorted([os.path.relpath(os.path.join(path,"hecktor2022_training","TotalSegmentator",x), path) 
                  for x in os.listdir(os.path.join(path,"hecktor2022_training","TotalSegmentator")) 
                  if x.endswith("CT.nii.gz")])
    pets = sorted([os.path.relpath(os.path.join(path,"hecktor2022_training","imagesTr_resampled",x), path) 
                  for x in os.listdir(os.path.join(path,"hecktor2022_training","imagesTr_resampled")) 
                  if x.endswith("PT.nii.gz")])
    anasegs = sorted([os.path.relpath(os.path.join(path,"hecktor2022_training","imagesTr_resampled",x), path) 
                     for x in os.listdir(os.path.join(path,"hecktor2022_training","imagesTr_resampled")) 
                     if x.endswith("ANASEG.nii.gz")])
    labels = sorted([os.path.relpath(os.path.join(path,"hecktor2022_training","labelsTr_resampled",x), path) 
                    for x in os.listdir(os.path.join(path,"hecktor2022_training","labelsTr_resampled")) 
                    if x.endswith("nii.gz")])
    
    get_unique_img_id = lambda x: x.split("/")[-1].split("_")[0]
    get_unique_label_id = lambda x:x.split("/")[-1].split(".")[0]
    
    results = []

    for ct, pet, ana, label, anaseg in zip(cts,pets,anas, labels,anasegs):
        assert get_unique_img_id(ct) == get_unique_img_id(pet) == get_unique_label_id(label) == get_unique_img_id(ana) == get_unique_img_id(anaseg), "Did not get the same files"
        seg = nib.load(os.path.join(path,label)).get_fdata()
        has_tumor = np.any(seg > 0)
        results.append(
            {
                "CTRES": ct,
                "ANA": ana,
                "SUV": pet,
                "INTERPOLATED_ANA": anaseg,
                "SEG": label,
                "DIAGNOSIS": "POSITIVE" if has_tumor else "NEGATIVE"
            }
        )
    return results


def get_splits(autopet_path, metadata, nof_splits):
    #Get the List of all Directories containing ct images

    found_complete_files =  find_all_files(autopet_path)    
    print(f"Identified {len(found_complete_files)} images containing CT, PET and Pathology Segmentation.")

    
    #Add metadata to the files
    for f in found_complete_files:        

        person_uid = f["CTRES"].split("/")[-1].split("_")[0]
        sex = metadata[metadata["PatientID"]==person_uid]["Gender"].item()

        f.update(
            {
                "PERSON_UID": person_uid,
                "SEX": sex
            }
        )
        
    
    df = pd.DataFrame(found_complete_files)
    splits = []
    remaining_data = df
    for i in range(nof_splits, 0, -1):
        validation_ratio = 1/i
        remaining_data, current_split = calculate_train_test_split(
            remaining_data, 
            test_ratio=validation_ratio
        )
        splits.append(current_split)
        
    if not remaining_data.empty:
        splits[-1] = pd.concat([splits[-1], remaining_data])

    # Print information for each split
    for idx, split in enumerate(splits):
        print_information(split, f"Split {idx}")

    # Verify no overlapping between splits
    for idx_a, split_a in enumerate(splits):
        for idx_b, split_b in enumerate(splits):
            if idx_a != idx_b:
                assert len(set(split_a["PERSON_UID"].unique()).intersection(set(split_b["PERSON_UID"].unique()))) == 0
    
    return [x.to_dict(orient="records") for x in splits]
    
    


def calculate_train_test_split(found_complete_files, test_ratio):

    #Perform stratigied sampling for train to test
    df = pd.DataFrame(found_complete_files) if type(found_complete_files) is not pd.DataFrame else found_complete_files
    df["Stratified_Col"] = df["SEX"] 

    train_patients = []
    test_patients = []

    grouped = df.groupby('Stratified_Col')
    for name, group in grouped:
        unique_patients = group['PERSON_UID'].unique()
        np.random.shuffle(unique_patients)
        num_test = int(len(unique_patients) * test_ratio)
        test_patients += list(unique_patients[:num_test])
        train_patients += list(unique_patients[num_test:])
        # Split DataFrame based on patient IDs
    train = df[df['PERSON_UID'].isin(train_patients)]
    test = df[df['PERSON_UID'].isin(test_patients)]
    
    #Move the patients which are in both, train and test alternating into the train and into the test file
    duplicated_patients = set(train["PERSON_UID"].unique()).intersection(set(test["PERSON_UID"].unique()))
    
    for idx, patient_uid in enumerate(duplicated_patients):
        train_selected_rows = train[train["PERSON_UID"]==patient_uid]
        test_selected_rows = test[test["PERSON_UID"]==patient_uid]
        assert all(test_selected_rows == train_selected_rows), "Expected to be all elements in the files to be the same"
        if idx%2 == 0:
            #Move from train to test
            for row_idx in train_selected_rows.index:
                train.drop(row_idx, inplace=True)
        else:
            #Move from test to train
            for row_idx in test_selected_rows.index:
                test.drop(row_idx, inplace=True)
    
    return train, test

def print_information(files, identifier=None):
    print("--------------------------------------------\n\n")
    if identifier is not None:
        print(f"Printing information for {identifier}")
    
    ############### INFORMATION
    print(f"Files Shape: {files.shape}")
    sex_count = dict(zip(*np.unique(files["SEX"],return_counts=True)))
    print(f"Sex Count: {sex_count}")
    target_mf_ratio = sex_count["M"] / sex_count["F"]
    print(f"MF ratio: {target_mf_ratio}")
    

def main(args):
    dataset_path = args.dataset_path
    csv_path = args.metainformation_csv
    nof_splits = args.nof_splits
    target_dir = args.target_dir
    
    metadata_csv = pd.read_csv(csv_path)
    

    splits = get_splits(dataset_path, metadata_csv,nof_splits)
    for idx, _ in enumerate(splits):
        with open(os.path.join(target_dir,f"dataset_split_{idx}.json"),"w") as f:
            json_skeleton = {
                    "description": f"Split {idx} of Hecktor dataset",
                    "tensorImageSize": "4D",
                    "NUM_TR": len(list(itertools.chain.from_iterable([x for i,x in enumerate(splits) if i != idx]))),
                    "NUM_VAL": len(splits[idx]),
                    "NUM_TS": 0,
                    "TRAINING": list(itertools.chain.from_iterable([x for i,x in enumerate(splits) if i != idx])),
                    "VALIDATION": splits[idx],
                    "TESTING":[]
            }
        
            json.dump(json_skeleton,f, indent=4)
        
            

if __name__ == '__main__':
    parser = ArgumentParser("Script to generate n-folds from given Hecktor Splits")
    parser.add_argument("--dataset_path", type=str, help="Path to Hecktor root")
    parser.add_argument("--target_dir", type=str, help="Target directory")
    parser.add_argument("--metainformation_csv",type=str, default="", help="Path to csv file to describe the data. Used to generate stratified splits")
    parser.add_argument("--nof_splits", type=int, default=5, help="Number of splits to produce")
    
    main(parser.parse_args())