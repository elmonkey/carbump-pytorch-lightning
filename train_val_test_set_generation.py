"""
Build train/val/test splits from INPUT_ANNOTATIONS_DIRECTORY and INPUT_VIDEOS_DIRECTORY.
Each directory contains one subfolder per sequence (same names in both).
"""
import os
import random
import pickle
import numpy as np
from config import cfg
from pickledic_utils import check_pkl7_file


def generating_train_valid_test_list(annotations_dir, videos_dir, output_dir=None, split_filename=None):
    """
    Scan annotations_dir for sequence folders (each with .pkl7 files); match with videos_dir.
    Write split names to SPLIT_FILE in output_dir. annotations_dir and videos_dir must contain
    matching subfolder names (one per sequence).
    """
    train_percentage = 0.7
    valid_percentage = 0.2
    window_width = int(cfg.windowwidth)

    annotation_folders = []
    vid_folders = []
    count = 0
    for elem in sorted(os.listdir(annotations_dir)):
        annotation_file_path = os.path.join(annotations_dir, elem)
        if not os.path.isdir(annotation_file_path):
            continue
        count += 1
        annotation_files = [f for f in os.listdir(annotation_file_path) if f.endswith(".pkl7")]
        if len(annotation_files) <= window_width:
            continue
        flag = 0
        for annotation_file in annotation_files:
            if not check_pkl7_file(os.path.join(annotation_file_path, annotation_file)):
                flag = 1
                break
        if flag == 0:
            annotation_folders.append(annotation_file_path)
            vid_folders.append(os.path.join(videos_dir, elem))

    print("actual_folders:{}, folders with enough pkl7:{}".format(count, len(annotation_folders)))

    zipped_list = list(zip(annotation_folders, vid_folders))
    random.shuffle(zipped_list)
    annotation_folders, vid_folders = zip(*zipped_list)
    annotation_folders = list(annotation_folders)
    vid_folders = list(vid_folders)

    num_of_train = int(len(annotation_folders) * train_percentage)
    num_of_valid = num_of_train + int(len(annotation_folders) * valid_percentage)

    train_set_annotation = annotation_folders[:num_of_train]
    valid_set_annotation = annotation_folders[num_of_train:num_of_valid]
    test_set_annotation = annotation_folders[num_of_valid:]

    train_set_video = vid_folders[:num_of_train]
    valid_set_video = vid_folders[num_of_train:num_of_valid]
    test_set_video = vid_folders[num_of_valid:]

    data = {
        "train_set_annotation": train_set_annotation,
        "valid_set_annotation": valid_set_annotation,
        "test_set_annotation": test_set_annotation,
        "train_set_video": train_set_video,
        "valid_set_video": valid_set_video,
        "test_set_video": test_set_video,
    }

    data_name = {
        "train_set_name": [os.path.basename(p) for p in train_set_annotation],
        "test_set_name": [os.path.basename(p) for p in test_set_annotation],
        "validation_set_name": [os.path.basename(p) for p in valid_set_annotation],
    }

    if output_dir and split_filename:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, split_filename)
        with open(out_path, "wb") as f:
            pickle.dump(data_name, f)
        print("Wrote split to {}".format(out_path))

    return data


def file_path_from_name(annotations_dir, videos_dir, data_name):
    """Build full paths from sequence names in data_name (train_set_name, etc.)."""
    train_set_annotation = [os.path.join(annotations_dir, n) for n in data_name["train_set_name"]]
    valid_set_annotation = [os.path.join(annotations_dir, n) for n in data_name["validation_set_name"]]
    test_set_annotation = [os.path.join(annotations_dir, n) for n in data_name["test_set_name"]]
    train_set_video = [os.path.join(videos_dir, n) for n in data_name["train_set_name"]]
    valid_set_video = [os.path.join(videos_dir, n) for n in data_name["validation_set_name"]]
    test_set_video = [os.path.join(videos_dir, n) for n in data_name["test_set_name"]]
    return {
        "train_set_annotation": train_set_annotation,
        "valid_set_annotation": valid_set_annotation,
        "test_set_annotation": test_set_annotation,
        "train_set_video": train_set_video,
        "valid_set_video": valid_set_video,
        "test_set_video": test_set_video,
    }
