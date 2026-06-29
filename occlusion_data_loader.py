import os
import random
import numpy as np
import pandas as pd

for _name, _value in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
}.items():
    if not hasattr(np, _name):
        setattr(np, _name, _value)

from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, 
    EnsureTyped, Rotate90d, NormalizeIntensityd,
)
from roi_crop import CropImageByROICenter3D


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

        self.ref_file = ref_file
        self.ref_data_folder = ref_data_folder


    def load_file(self, file):
        cases, labels = self.load_label(file)
        images = [os.path.join(self.data_folder, case, self.data_name) for case in cases]
        rois = [os.path.join(self.data_folder, case, self.roi_name) for case in cases]
        files = [{"image": image_name, 'roi': roi_name, 'label': label, 'case': case} 
                       for image_name, roi_name, label, case in zip(images, rois, labels, cases)]
        return files

    def load_ref_file(self, cases):
        ref_files = []
        for case_group in cases:
            images = [os.path.join(self.ref_data_folder, case, self.data_name) for case in case_group]
            rois = [os.path.join(self.ref_data_folder, case, self.roi_name) for case in case_group]
            group_files = [
                {"image": image_name, 'roi': roi_name, 'case': case} 
                for image_name, roi_name, case in zip(images, rois, case_group)
            ]
            ref_files.append(group_files)

        return ref_files
    
    def load_ref_files(self, case_num):
        neg_cases, pos_cases = self.select_ref_samples(case_num)
        ref_pos_files = self.load_ref_file(pos_cases)
        ref_neg_files = self.load_ref_file(neg_cases)
        return ref_pos_files, ref_neg_files
    
    def select_ref_samples(self, case_num):
        neg_case_list, pos_case_list = [], []
        df = pd.read_csv(self.ref_file)
        df = df.drop_duplicates()
        neg_cases = df[df['label']==0]['ID'].values.tolist()
        pos_cases = df[df['label']==1]['ID'].values.tolist()

        if self.ref_num == 50:
            neg_case_list = [neg_cases[150:200]for _ in range(case_num)] 
            pos_case_list = [pos_cases[150:200] for _ in range(case_num)]        
        else:
            for i in range(case_num):
                neg_case = random.sample(neg_cases, self.ref_num)
                pos_case = random.sample(pos_cases, self.ref_num)
                neg_case_list.append(neg_case)
                pos_case_list.append(pos_case)
        
        return neg_case_list, pos_case_list  

    def load_label(self, file):
        df = pd.read_csv(file)
        ids = df['ID'].values.tolist()
        label_values = df['label'].values.tolist()
        return ids, label_values

    def transforms(self):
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
        return val_transform
    

    def save_ref_file(self, test_cases, ref_pos_files, ref_neg_files, result_folder):
        tables = []
        for i in range(len(test_cases)):
            case = test_cases[i]
            pos_file = ref_pos_files[i]
            pos_cases = [x['case'] for x in pos_file]
            neg_file = ref_neg_files[i]
            neg_cases = [x['case'] for x in neg_file]
            row_value = [case] + pos_cases + neg_cases
            tables.append(row_value)
        
        columns = ['ID'] + ['pos_ref_' + str(x) for x in range(len(ref_pos_files[0]))] + ['neg_ref_' + str(x) for x in range(len(ref_neg_files[0]))] 
        f = pd.DataFrame(tables, columns=columns)
        f.to_csv(os.path.join(result_folder, 'ref_file.csv'), index=False)
    
    
    def combined_transform(self, data, base_transform):
        test_data = base_transform(data["test"])
        pos_ref_data = [base_transform(ref) for ref in data["pos_ref"]]
        neg_ref_data = [base_transform(ref) for ref in data["neg_ref"]]

        return {
            "test": test_data,
            "pos_ref": pos_ref_data,
            "neg_ref": neg_ref_data
        }
        
    def create_combined_dataset(self, test_files, ref_pos_files, ref_neg_files):
        assert len(test_files) == len(ref_pos_files) == len(ref_neg_files), \
            "测试数据和参考数据数量不匹配"

        combined_data = []
        for test, pos_ref, neg_ref in zip(test_files, ref_pos_files, ref_neg_files):
            combined_data.append({
                "test": test,
                "pos_ref": pos_ref,
                "neg_ref": neg_ref,
            })

        return combined_data
    

    def get_test_loader(self, test_file, result_folder, is_get_ref=False):
        test_cases = pd.read_csv(test_file)['ID'].values.tolist()
        ref_pos_files, ref_neg_files = self.load_ref_files(len(test_cases))
        self.save_ref_file(test_cases, ref_pos_files, ref_neg_files, result_folder)
        test_files = self.load_file(test_file)
        val_transform = self.transforms()

        if is_get_ref:
            combined_data = self.create_combined_dataset(test_files, ref_pos_files, ref_neg_files)
            def transform_wrapper(data):
                return self.combined_transform(data, val_transform)
            combined_ds = CacheDataset(
                data=combined_data,
                transform=transform_wrapper,
                cache_rate=1.0,
                num_workers=4
            )
            
            return DataLoader(
                combined_ds, 
                batch_size=self.batch_size, 
                shuffle=False, 
                num_workers=4)
        else:
            test_ds = CacheDataset(test_files, transform=val_transform, cache_rate=1.0, num_workers=4)
            test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False, num_workers=4)
            return test_loader
