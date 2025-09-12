import os
def write_additional_prefix(training_val_files,runtime_dir):
    for files in training_val_files:
        files.update({k: os.path.join(runtime_dir, v) for k, v in files.items()})
    return training_val_files
