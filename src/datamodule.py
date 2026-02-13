"""
Lightning DataModule for collision detection dataset.
Uses INPUT_ANNOTATIONS_DIRECTORY, INPUT_VIDEOS_DIRECTORY, OUTPUT_DIRECTORY, SPLIT_FILE (or passed args).
"""
import os
import pickle
import torch
from torch.utils.data import DataLoader

from src.dataset import ActivityDetTimeSeries_1, mycollate
from train_val_test_set_generation import file_path_from_name, generating_train_valid_test_list


def _assert_folders(folders):
    for f in folders:
        assert os.path.exists(f), f
        assert os.path.isdir(f), f


class CarbumpDataModule:
    def __init__(
        self,
        annotations_dir: str,
        videos_dir: str,
        output_dir: str = "",
        batch_size: int = 4,
        window_width: int = 100,
        max_objs: int = 8,
        num_workers: int = 0,
        pad_obj_tensors_to_maxobjs: bool = False,
        use_predefined_split: bool = True,
        split_file: str = "",
        event_mapping: dict = None,
        enable_timereverse: bool = False,
    ):
        self.annotations_dir = os.path.abspath(annotations_dir) if annotations_dir else ""
        self.videos_dir = os.path.abspath(videos_dir) if videos_dir else ""
        self.output_dir = os.path.abspath(output_dir) if output_dir else ""
        self.batch_size = batch_size
        self.window_width = window_width
        self.max_objs = max_objs
        self.num_workers = num_workers
        self.pad_obj_tensors_to_maxobjs = pad_obj_tensors_to_maxobjs
        self.use_predefined_split = use_predefined_split
        self.split_file = split_file
        self.event_mapping = event_mapping or {1: 0}
        self.enable_timereverse = enable_timereverse
        self._train_paths = None
        self._val_paths = None
        self._train_ds = None
        self._val_ds = None

    def setup(self):
        if not self.annotations_dir or not os.path.isdir(self.annotations_dir):
            raise FileNotFoundError("INPUT_ANNOTATIONS_DIRECTORY must point to an existing annotations directory.")
        if not self.videos_dir or not os.path.isdir(self.videos_dir):
            raise FileNotFoundError("INPUT_VIDEOS_DIRECTORY must point to an existing videos directory.")

        split_path = self.split_file or (os.path.join(self.output_dir, "split.pkl") if self.output_dir else "")
        if self.use_predefined_split and split_path and os.path.isfile(split_path):
            with open(split_path, "rb") as f:
                data_name = pickle.load(f)
            data = file_path_from_name(self.annotations_dir, self.videos_dir, data_name)
        else:
            split_filename = os.path.basename(split_path) if split_path else "split.pkl"
            data = generating_train_valid_test_list(
                self.annotations_dir,
                self.videos_dir,
                output_dir=self.output_dir or None,
                split_filename=split_filename if self.output_dir else None,
            )

        self._train_paths = data["train_set_annotation"]
        self._val_paths = data["valid_set_annotation"]
        _assert_folders(self._train_paths)
        _assert_folders(self._val_paths)

        self._train_ds = ActivityDetTimeSeries_1(
            self._train_paths,
            window_width=self.window_width,
            event_types_we_care_about_mapping=self.event_mapping,
            enable_timereverse=self.enable_timereverse,
            MAXOBJS=self.max_objs,
            pad_obj_tensors_to_maxobjs=self.pad_obj_tensors_to_maxobjs,
        )
        self._val_ds = ActivityDetTimeSeries_1(
            self._val_paths,
            window_width=self.window_width,
            event_types_we_care_about_mapping=self.event_mapping,
            enable_timereverse=self.enable_timereverse,
            MAXOBJS=self.max_objs,
            pad_obj_tensors_to_maxobjs=self.pad_obj_tensors_to_maxobjs,
        )

    @property
    def observation_size(self):
        return int(self._train_ds.nfeat_ALL)

    @property
    def num_event_classes(self):
        return int(self._train_ds.neventtypes)

    def train_dataloader(self):
        use_pin = torch.cuda.is_available() or self.pad_obj_tensors_to_maxobjs
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=mycollate,
            pin_memory=use_pin,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def val_dataloader(self):
        use_pin = torch.cuda.is_available()
        return DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            collate_fn=mycollate,
            pin_memory=use_pin,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )
