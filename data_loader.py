import os
import random
import pandas as pd
from roi_crop import CropImageByROICenter3D
from monai.data import DataLoader, CacheDataset
from monai.transforms import (
    Compose,
    LoadImaged,
    NormalizeIntensityd,
    Rotate90d,
    EnsureTyped,
    EnsureChannelFirstd,
    RandAffined,
)



class GenerateDataLoader():
    def __init__(self, data_folder, label_folder, data_name, roi_name, \
                 input_shape, patch_size, ref_num, batch_size, 
                 crop_roi=None, ref_file=None, ref_data_folder=None):
        self.data_folder = data_folder
        self.label_folder = label_folder
        self.data_name = data_name
        self.roi_name = roi_name
        self.input_shape = input_shape
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.ref_num = ref_num
        self.crop_roi = crop_roi

        self.train_label_file = os.path.join(self.label_folder, 'train_index.csv')
        self.val_label_file = os.path.join(self.label_folder, 'val_index.csv')
        if ref_file is None:
            self.ref_file = self.train_label_file
            self.ref_data_folder = data_folder

        else:
            self.ref_file = ref_file
            self.ref_data_folder = ref_data_folder


    def load_file(self, file):
        cases, labels = self.load_label(file)
        images = [os.path.join(self.data_folder, case, self.data_name) for case in cases]
        rois = [os.path.join(self.data_folder, case, self.roi_name) for case in cases]
        files = [{"image": image_name, 'roi': roi_name, 'label': label, 'case': case} 
                       for image_name, roi_name, label, case in zip(images, rois, labels, cases)]
        return files
    
    def load_ref_file(self, cases, label):
        images = [os.path.join(self.ref_data_folder, case, self.data_name) for case in cases]
        rois = [os.path.join(self.ref_data_folder, case, self.roi_name) for case in cases]

        ref_files = [{"image": image_name, 'roi': roi_name, 'label': label, 'case': case} 
                       for image_name, roi_name, case in zip(images, rois, cases)]

        return ref_files
    
    def load_ref_files(self):
        neg_cases, pos_cases = self.select_ref_samples(self.ref_file)
        ref_pos_files = self.load_ref_file(pos_cases, label=1)
        ref_neg_files = self.load_ref_file(neg_cases, label=0)
        return ref_pos_files, ref_neg_files


    def load_files(self):
        train_files = self.load_file(self.train_label_file)
        val_files = self.load_file(self.val_label_file)
        return train_files, val_files

    def select_ref_samples(self, file):
        df = pd.read_csv(file)
        neg_cases = df[df['label']==0]['ID'].values.tolist()
        pos_cases = df[df['label']==1]['ID'].values.tolist()
        neg_case = random.sample(neg_cases, self.ref_num)
        pos_case = random.sample(pos_cases, self.ref_num)
        return neg_case, pos_case

    def load_label(self, file):
        df = pd.read_csv(file)
        ids = df['ID'].values.tolist()
        label_values = df['label'].values.tolist()
        return ids, label_values

    def transforms(self):
        train_transform = Compose(
        [
            LoadImaged(keys=["image", "roi"]),
            EnsureChannelFirstd(keys=["image", "roi"]),
            EnsureTyped(keys=["image", "roi"]),
            Rotate90d(keys=["image", "roi"], k=3, spatial_axes=(0, 1)),
            RandAffined(
                keys=["image", "roi"],
                mode=("bilinear", "nearest"),
                prob=0.8,
                spatial_size=self.input_shape,
                rotate_range=(0.15, 0.15, 0),
                scale_range=(0.1, 0.1, 0),
                shear_range=(0.1, 0.1, 0),
                padding_mode="border",
            ),
            CropImageByROICenter3D(patch_size=self.patch_size, single_roi=self.crop_roi), 
            NormalizeIntensityd(keys="image", nonzero=False, channel_wise=True),     

        ]
        )

        val_transform = Compose(
            [
                LoadImaged(keys=["image", "roi"]),
                EnsureChannelFirstd(keys=["image", "roi"]),
                EnsureTyped(keys=["image", "roi"]),
                Rotate90d(keys=["image", "roi"], k=3, spatial_axes=(0, 1)),
                CropImageByROICenter3D(patch_size=self.patch_size, single_roi=self.crop_roi), 
                NormalizeIntensityd(keys="image", nonzero=False, channel_wise=True),     
            ]
        )

        return train_transform, val_transform
    

    def get_loader(self):
        train_files, val_files= self.load_files()
        ref_pos_files, ref_neg_files = self.load_ref_files()
        train_transform, val_transform = self.transforms()
        train_ds = CacheDataset(train_files, transform=train_transform, cache_rate=1.0, num_workers=4)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=4)
        val_ds = CacheDataset(val_files, transform=val_transform, cache_rate=1.0, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=4)

        ref_pos_ds = CacheDataset(ref_pos_files, transform=val_transform, cache_rate=1.0, num_workers=4)
        ref_pos_loader = DataLoader(ref_pos_ds, batch_size=self.ref_num, shuffle=False, num_workers=4)
        ref_neg_ds = CacheDataset(ref_neg_files, transform=val_transform, cache_rate=1.0, num_workers=4)
        ref_neg_loader = DataLoader(ref_neg_ds, batch_size=self.ref_num, shuffle=False, num_workers=4)

        return train_loader, val_loader, ref_pos_loader, ref_neg_loader
    
    def get_test_loader(self, test_file, is_get_ref=False):
        ref_pos_files, ref_neg_files = self.load_ref_files()

        test_files = self.load_file(test_file)
        _, val_transform = self.transforms()
        test_ds = CacheDataset(test_files, transform=val_transform, cache_rate=1.0, num_workers=4)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False, num_workers=4)

        if is_get_ref:
            ref_pos_ds = CacheDataset(ref_pos_files, transform=val_transform, cache_rate=1.0, num_workers=4)
            ref_pos_loader = DataLoader(ref_pos_ds, batch_size=self.ref_num, shuffle=False, num_workers=4)
            ref_neg_ds = CacheDataset(ref_neg_files, transform=val_transform, cache_rate=1.0, num_workers=4)
            ref_neg_loader = DataLoader(ref_neg_ds, batch_size=self.ref_num, shuffle=False, num_workers=4)
            return test_loader, ref_pos_loader, ref_neg_loader
        else:
            return test_loader
