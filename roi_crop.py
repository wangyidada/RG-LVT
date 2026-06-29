
import numpy as np
import torch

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

from monai.transforms import Transform, SpatialCropD, BoundingRect

class CropImageByROICenter3D(Transform):
    """
    根据三维ROI的中心裁剪固定大小图像的自定义变换类。

    参数：
    - roi_size: 元组，表示要裁剪的图像在深度、高度、宽度三个维度上的固定大小，例如 (30, 30, 30)。
    - key: 字符串，用于指定图像数据在字典中的键名，默认是 "image"，可根据实际情况修改，例如处理多模态数据时不同模态有不同键名。
    """
    def __init__(self, patch_size, image='image', key="roi", single_roi=None):
        self.patch_size = patch_size
        self.image = image
        self.key = key
        self.single_roi = single_roi
    def __call__(self, data):
        """
        执行根据ROI中心裁剪图像的操作。

        参数：
        - data: 字典类型, 包含图像数据以及可能的其他相关信息, 图像数据应该是torch.Tensor格式, 维度顺序应为(channel, depth, height, width)。

        返回：
        - 裁剪后的图像数据，字典形式返回，键名与输入的 `self.key` 一致，值为裁剪后的图像张量。
        """
        roi = data[self.key]
        _, d, h, w =  roi.shape

        if not isinstance(roi, torch.Tensor):
            raise ValueError(f"输入的 {self.key} 必须是torch.Tensor格式")
        
        if self.single_roi is not None:
            crop_foreground = BoundingRect(select_fn=lambda x: x ==self.single_roi)
        else:
            crop_foreground = BoundingRect(select_fn=lambda x: x > 0)
            
        box = crop_foreground(roi)[0]

        center_x = (box[0] + box[1]) // 2
        center_y = (box[2] + box[3]) // 2
        center_z = (box[4] + box[5]) // 2

        center_x_final = max(self.patch_size[0]//2, center_x)
        center_y_final = max(self.patch_size[1]//2, center_y)
        center_z_final = max(self.patch_size[2]//2, center_z)

        center_x_final = min(d - self.patch_size[0]//2, center_x)
        center_y_final = min(h - self.patch_size[1]//2, center_y)
        center_z_final = min(w - self.patch_size[2]//2, center_z)

        crop_fn = SpatialCropD(keys=[self.image, self.key], roi_size=self.patch_size, roi_center=(center_x_final, center_y_final, center_z_final))
        data = crop_fn(data)

        return data
