import os
from model_config import build_rg_lvt
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib.pyplot as plt
from occlusion_data_loader import GenerateDataLoader


def extract_original_image_slice(original_img_tensor, slice_dim='D', slice_idx=8):
    img_np = original_img_tensor.squeeze().cpu().numpy()
    H, W, D = img_np.shape

    if slice_dim == 'D':
        assert slice_idx < D, "切片索引超出D维度范围"
        img_slice = img_np[:, :, slice_idx]

    img_slice = (img_slice - img_slice.min()) / (img_slice.max() - img_slice.min() + 1e-8)
    img_slice_255 = (img_slice * 255).astype(np.uint8)
    img_slice_255_3ch = cv2.cvtColor(img_slice_255, cv2.COLOR_GRAY2RGB)
    return img_slice_255_3ch


def overlay_heatmap_on_image(original_img_slice, heatmap_color, alpha=0.6, beta=0.4):
    assert original_img_slice.shape == heatmap_color.shape, "原始图像与热力图尺寸不匹配"
    return cv2.addWeighted(original_img_slice, alpha, heatmap_color, beta, 0)


def occlusion_analysis_3d(model, img_tensor, pos_im, neg_im, target_cls=None, 
                          occlusion_size_3d=(3, 3, 1), stride_3d=(1, 1, 1), 
                          occlusion_val=0.0):
    """
    3D遮挡法分析（(3,3,1)窗口，概率下降值赋值给窗口中心体素，适配(48,64,16)图像）
    Args:
        model: loaded RG-LVT model in eval mode
        img_tensor: 单张3D图像张量 (1, 1, 48, 64, 16)（已移至device）
        device: cuda/cpu设备
        target_cls: 目标类别（None自动选择模型预测最高概率类别）
        occlusion_size_3d: 3D遮挡窗口 (3,3,1)（固定为3x3x1）
        stride_3d: 3D滑动步长 (1,1,1)（逐像素滑动，保证每个体素为中心）
        occlusion_val: 遮挡填充值
    Returns:
        importance_map_3d: 3D重要性热力图 (48, 64, 16)（每个体素对应自身作为中心的重要性）
        baseline_prob: 原始图像目标类别预测概率
        target_cls: 目标类别
    """
    occlusion_size_3d = (3, 3, 1)
    occ_H, occ_W, occ_D = occlusion_size_3d
    assert occ_H % 2 == 1 and occ_W % 2 == 1 and occ_D % 2 == 1, "遮挡窗口必须为奇数，确保有中心像素"

    center_offset_H = occ_H // 2
    center_offset_W = occ_W // 2
    center_offset_D = occ_D // 2
    
    model.eval()
    with torch.no_grad():
        if len(img_tensor.shape) != 5:
            img_tensor = img_tensor.unsqueeze(0)
    batch_size, C, H, W, D = img_tensor.shape
    assert batch_size == 1 and C == 1, "仅支持单通道单张3D图像输入 (1,1,48,64,16)"
    assert (H, W, D) == (48, 64, 16), "图像尺寸不匹配，需为(48,64,16)"

    stride_H, stride_W, stride_D = stride_3d

    h_steps = (H - occ_H) // stride_H + 1
    w_steps = (W - occ_W) // stride_W + 1
    d_steps = (D - occ_D) // stride_D + 1
    if (H - occ_H) % stride_H != 0: h_steps += 1
    if (W - occ_W) % stride_W != 0: w_steps += 1
    if (D - occ_D) % stride_D != 0: d_steps += 1

    with torch.no_grad():
        dummy_pos = pos_im.clone()
        dummy_neg = neg_im.clone()
        output_pos, output_neg, output = model([dummy_pos, dummy_neg, img_tensor])

        output_softmax = F.softmax(output, dim=1)
        output_softmax_pos = F.softmax(output_pos, dim=1)
        output_softmax_neg = F.softmax(output_neg, dim=1)

        if target_cls is None:
            target_cls = torch.argmax(output_softmax, dim=1).item()

        baseline_prob = output_softmax[0, target_cls].item()
        baseline_prob_pos = output_softmax_pos[0, target_cls].item()
        baseline_prob_neg = output_softmax_neg[0, 1-target_cls].item()

    importance_map_3d = np.zeros((H, W, D), dtype=np.float32)
    importance_map_3d_pos = np.zeros((H, W, D), dtype=np.float32)
    importance_map_3d_neg = np.zeros((H, W, D), dtype=np.float32)

    with torch.no_grad():
        for h_idx in range(h_steps):
            for w_idx in range(w_steps):
                for d_idx in range(d_steps):
                    h_start = h_idx * stride_H
                    w_start = w_idx * stride_W
                    d_start = d_idx * stride_D

                    h_end = min(h_start + occ_H, H)
                    w_end = min(w_start + occ_W, W)
                    d_end = min(d_start + occ_D, D)
                    h_start = max(0, h_end - occ_H)
                    w_start = max(0, w_end - occ_W)
                    d_start = max(0, d_end - occ_D)

                    center_h = h_start + center_offset_H
                    center_w = w_start + center_offset_W
                    center_d = d_start + center_offset_D
                    if center_h >= H or center_w >= W or center_d >= D:
                        continue

                    occluded_img = img_tensor.clone()
                    occluded_img[:, :, h_start:h_end, w_start:w_end, d_start:d_end] = occlusion_val

                    occl_output_pos, occl_output_neg, occl_output = model([dummy_pos, dummy_neg, occluded_img])

                    occl_output_softmax = F.softmax(occl_output, dim=1)
                    occl_output_softmax_pos = F.softmax(occl_output_pos, dim=1)
                    occl_output_softmax_neg = F.softmax(occl_output_neg, dim=1)

                    occl_prob = occl_output_softmax[0, target_cls].item()
                    occl_prob_pos = occl_output_softmax_pos[0, target_cls].item()
                    occl_prob_neg = occl_output_softmax_neg[0, 1-target_cls].item()

                    prob_drop = baseline_prob - occl_prob
                    prob_drop_pos = baseline_prob_pos - occl_prob_pos
                    prob_drop_neg = occl_prob_neg - baseline_prob_neg

                    importance_map_3d[center_h, center_w, center_d] = prob_drop
                    importance_map_3d_pos[center_h, center_w, center_d] = prob_drop_pos
                    importance_map_3d_neg[center_h, center_w, center_d] = prob_drop_neg

    if importance_map_3d.max() - importance_map_3d.min() > 1e-8:
        importance_map_3d = (importance_map_3d - importance_map_3d.min()) / (importance_map_3d.max() - importance_map_3d.min() + 1e-8)
    
    if importance_map_3d_pos.max() - importance_map_3d_pos.min() > 1e-8:
        importance_map_3d_pos = (importance_map_3d_pos - importance_map_3d_pos.min()) / (importance_map_3d_pos.max() - importance_map_3d_pos.min() + 1e-8)
    
    if importance_map_3d_neg.max() - importance_map_3d_neg.min() > 1e-8:
        importance_map_3d_neg = (importance_map_3d_neg - importance_map_3d_neg.min()) / (importance_map_3d_neg.max() - importance_map_3d_neg.min() + 1e-8)
    

    importance_map_3d = post_process_3d_heatmap(importance_map_3d, sigma=1.0)
    importance_map_3d_pos = post_process_3d_heatmap(importance_map_3d_pos, sigma=1.0)
    importance_map_3d_neg = post_process_3d_heatmap(importance_map_3d_neg, sigma=1.0)

    return [importance_map_3d,importance_map_3d_pos,importance_map_3d_neg], baseline_prob, target_cls


def post_process_3d_heatmap(heatmap_3d, sigma=1.0):
    """对3×3×1窗口生成的热力图做高斯平滑，保留精细定位的同时抗噪声"""
    import scipy.ndimage as ndimage
    heatmap_smoothed = ndimage.gaussian_filter(heatmap_3d, sigma=sigma)
    heatmap_smoothed = (heatmap_smoothed - heatmap_smoothed.min()) / (heatmap_smoothed.max() - heatmap_smoothed.min() + 1e-8)
    return heatmap_smoothed


def save_occlusion_3d_result(importance_map_3d, case_name, result_folder, 
                             original_img_tensor=None, slice_dim='D', slice_idxs=None):
    """
    保存3D遮挡法结果（包含：原始切片+热力图+叠加图），适配(3,3,1)窗口生成的精细热力图
    """
    occlusion_folder = os.path.join(result_folder, "occlusion_results")
    os.makedirs(occlusion_folder, exist_ok=True)

    npz_path = os.path.join(occlusion_folder, f"{case_name}_occlusion.npz")
    np.savez_compressed(npz_path, importance_map_3d=importance_map_3d[0], 
                        importance_map_3d_pos=importance_map_3d[1], importance_map_3d_neg=importance_map_3d[2])
    

    ns = ['importance_map_3d', 'importance_map_3d_pos', 'importance_map_3d_neg']
    for i, n in enumerate(ns):
        map_data = importance_map_3d[i]
        occlusion_save_folder = os.path.join(occlusion_folder, str(i))
        os.makedirs(occlusion_save_folder, exist_ok=True)
        for idx in slice_idxs:
            heatmap_slice = map_data[:, :, idx]
            slice_name = f"D_{idx}"
            heatmap_slice = (heatmap_slice * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_slice, cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            if original_img_tensor is not None:
                original_img_slice = extract_original_image_slice(
                    original_img_tensor=original_img_tensor,
                    slice_dim=slice_dim,
                    slice_idx=idx
                )
                overlay_img = overlay_heatmap_on_image(original_img_slice, heatmap_color)

            fig, axes = plt.subplots(1, 3 if original_img_tensor is not None else 1, figsize=(18, 6))
            if original_img_tensor is None:
                axes = [axes]
                axes[0].imshow(heatmap_color)
                axes[0].set_title(f"{case_name} - Occlusion Map ({slice_name})")
            else:
                axes[0].imshow(cv2.cvtColor(original_img_slice, cv2.COLOR_RGB2BGR))
                axes[0].set_title(f"{case_name} - Original Image ({slice_name})")
                axes[1].imshow(heatmap_color)
                axes[1].set_title(f"{case_name} - Occlusion Map ({slice_name})")
                axes[2].imshow(overlay_img)
                axes[2].set_title(f"{case_name} - Overlay Result ({slice_name})")

            for ax in axes:
                ax.axis('off')
            plt.tight_layout()
            save_path = os.path.join(occlusion_save_folder, f"{case_name}_occlusion_{slice_name}.jpg")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
    
    print(f"病例{case_name} 遮挡法结果已保存至：{occlusion_folder}")

class Tester:
    def __init__(self, data_loader, model, model_path, ref_num, result_folder, device,
                 do_occlusion_analysis=False, occlusion_num=5):
        self.model = model
        self.model_path = model_path
        self.result_folder = result_folder
        self.device = device
        self.ref_num = ref_num
        self.test_loader = data_loader
        
        self.do_occlusion = do_occlusion_analysis
        self.occlusion_num = occlusion_num
        self.occlusion_count = 0
        self.occlusion_size_3d = (3, 3, 1)
        self.occlusion_stride_3d = (1, 1, 1)
        self.occlusion_val = 0.0

    def run(self):
        self.test()

    def test(self):
        print(f'loading model: {self.model_path}')
        self.load_model(self.model_path)
        self.model.eval()
        with torch.no_grad():
            for batch_data in self.test_loader:
                pred_list, preds_pos_list, preds_neg_list = [], [], []
                for index in range(self.ref_num):
                    batch_img, batch_pos_img, batch_neg_img = (batch_data['test']["image"].to(self.device),
                                                                batch_data['pos_ref'][index]["image"].to(self.device),
                                                                batch_data["neg_ref"][index]["image"].to(self.device))
                    batch_input = [batch_pos_img, batch_neg_img, batch_img]
                    output_pos, output_neg, output = self.model(batch_input)
                    output = torch.nn.Softmax(dim=1)(output)
                    output_pos = torch.nn.Softmax(dim=1)(output_pos)
                    output_neg = torch.nn.Softmax(dim=1)(output_neg)
                    B = batch_img.shape[0]
            
                    pred = output.cpu().numpy()[:, 1]         
                    pred_pos = output_pos.cpu().numpy()[:, 1]
                    pred_neg = output_neg.cpu().numpy()[:, 1]
                    cases = batch_data['test']['case'] 
                    labels = batch_data['test']['label'].cpu().numpy()
                
                    pred_list.append(pred)
                    preds_pos_list.append(pred_pos) 
                    preds_neg_list.append(pred_neg) 
                
                pred_values = np.stack(pred_list, axis=1)
                pred_pos_values = np.stack(preds_pos_list, axis=1)
                pred_neg_values = np.stack(preds_neg_list, axis=1)

                for b_idx in range(B):
                    case = cases[b_idx]
                    label = labels[b_idx]
                    
                    if self.do_occlusion and self.occlusion_count < self.occlusion_num:
                        single_img = batch_img[b_idx:b_idx+1, :, :, :, :].clone()
                        single_pos = batch_pos_img[b_idx:b_idx+1, :, :, :, :].clone()
                        single_neg = batch_neg_img[b_idx:b_idx+1, :, :, :, :].clone()

                        importance_map_3d, _, _ = occlusion_analysis_3d(
                            model=self.model,
                            img_tensor=single_img,
                            pos_im=single_pos,
                            neg_im=single_neg,
                            occlusion_size_3d=self.occlusion_size_3d,
                            stride_3d=self.occlusion_stride_3d,
                            occlusion_val=self.occlusion_val
                        )

                        save_occlusion_3d_result(
                            importance_map_3d=importance_map_3d,
                            case_name=case,
                            result_folder=self.result_folder,
                            original_img_tensor=single_img,
                            slice_dim='D',
                            slice_idxs=list(range(16))
                        )
                        self.occlusion_count += 1

        torch.cuda.empty_cache()

    def load_model(self, model_path):
        checkpoint = torch.load(model_path)
        self.model.load_state_dict(checkpoint['model'])


def main(params, do_occlusion_analysis=True, occlusion_num=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_rg_lvt(ref_num=params['ref_num'], device=device)

    for key in params['keys']:
        test_file = os.path.join(params['label_folder'], key + '_index.csv')
        result_child_folder = os.path.join(params['result_folder'], key)
        os.makedirs(result_child_folder, exist_ok=True)

        loader = GenerateDataLoader(params["data_root"], params['label_folder'], 
                                    params["data_modes"], params["roi_modes"], 
                                    params["input_shape"], params["patch_size"], 
                                    params["ref_num"], params["batch_size"],
                                    ref_file=params["ref_file"], ref_data_folder=params["ref_data_folder"]
                                    ).get_test_loader(test_file, result_child_folder, is_get_ref=True)

        tester = Tester(loader, model, params["model_path"], params["ref_num"],
                        result_child_folder, device,
                        do_occlusion_analysis=do_occlusion_analysis,
                        occlusion_num=occlusion_num)
        tester.run()



def get_params(ref_num, ref_file, ref_data_folder, result_folder, fold=None):
    hr_index_folder = r'./data/HR_index/5_fold'
    model_path = r'./checkpoints/fold_0/best_model.pth'

    HR_params = {
            "data_root": r'./data/HR_data',
            'label_folder': os.path.join(hr_index_folder ,'fold_'+ str(fold)),
            "model_path": model_path,
            "result_folder": result_folder,
            "data_modes": 'QSMblock.nii.gz',
            "roi_modes": 'ROIblock.nii.gz',
            "input_shape": (64, 128, 32),
            "patch_size": (48, 64, 16),
            "ref_num": ref_num,
            "keys": ['test'],
            "batch_size": 1,
            "ref_file": ref_file,
            "ref_data_folder":ref_data_folder
        }

    return HR_params

if __name__ == '__main__':
    fold = 0
    ref_num = 1
    ref_data_folder = r'./data/HR_data'
    ref_file = os.path.join(r'./data/HR_index/5_fold', 'fold_' + str(fold), 'train_index.csv')

    save_folder = r'./outputs/occlusion'
    os.makedirs(save_folder, exist_ok=True)

    HR_params = get_params(ref_num, ref_file, ref_data_folder, save_folder, fold)

    main(HR_params, do_occlusion_analysis=True, occlusion_num=1)
