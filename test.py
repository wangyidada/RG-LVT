import os
from model_config import build_rg_lvt

import pandas as pd
import re
import torch
from data_loader import GenerateDataLoader
from utils.plots import plot_multi_roc, get_matrixs


class Tester:
    def __init__(self, loaders, model, model_folder, result_folder, device):
        self.model = model
        self.model_folder = model_folder
        self.result_folder = result_folder
        self.device = device
        [self.test_loader, self.ref_pos_loader, self.ref_neg_loader] = loaders

    def run(self):
        pred_results = self.test()
        self.save_results(pred_results)
        self.get_matrix()

    def test(self):
        best_model_path = self.find_best_model(self.model_folder)
        print(f'loading model: {best_model_path}')
        self.load_model(best_model_path)
        self.model.eval()
        pred_results, pred_pos_results, pred_neg_results = [], [], []

        with torch.no_grad():
            for batch_pos_data, batch_neg_data in zip(self.ref_pos_loader, self.ref_neg_loader):
                for batch_data in self.test_loader:
                    batch_img, batch_pos_img, batch_neg_img = (batch_data["image"].to(self.device),
                                                               batch_pos_data["image"].to(self.device),
                                                               batch_neg_data["image"].to(self.device))
                    batch_input = [batch_pos_img, batch_neg_img, batch_img]

                    output_pos, output_neg, output = self.model(batch_input)
                    output = torch.nn.Softmax(dim=1)(output)
                    output_pos = torch.nn.Softmax(dim=1)(output_pos)
                    output_neg = torch.nn.Softmax(dim=1)(output_neg)
                    pred = output[:, 1].cpu().numpy()[0]
                    pred_pos = output_pos[:, 1].cpu().numpy()[0]
                    pred_neg = output_neg[:, 1].cpu().numpy()[0]
                    case = batch_data['case'][0]
                    label = batch_data['label'].numpy()[0]
                    pred_results.append((case, label, pred))
                    pred_pos_results.append((case, label, pred_pos))
                    pred_neg_results.append((case, (1-label), pred_neg))

        return pred_results, pred_pos_results, pred_neg_results

    def load_model(self, model_path):
        checkpoint = torch.load(model_path)
        self.model.load_state_dict(checkpoint['model'])

    def find_best_model(self, model_path):
        models = os.listdir(model_path)
        best_models = [x for x in models if 'best_model' in x]
        epochs = [int(re.findall(r"\d+\.?\d*", y)[0]) for y in best_models]
        best_model = best_models[epochs.index(max(epochs))]
        best_model_path = os.path.join(model_path, best_model)
        return best_model_path

    def save_results(self, pred_results):
        f = pd.DataFrame(pred_results[0], columns=['ID', 'label', 'pred'])
        f.to_csv(os.path.join(self.result_folder, 'pred.csv'), index=False)
        f = pd.DataFrame(pred_results[1], columns=['ID', 'label', 'pred'])
        f.to_csv(os.path.join(self.result_folder, 'pred_pos.csv'), index=False)
        f = pd.DataFrame(pred_results[2], columns=['ID', 'label', 'pred'])
        f.to_csv(os.path.join(self.result_folder, 'pred_neg.csv'), index=False)
    
    def get_matrix(self):
        files = [os.path.join(self.result_folder, n) for n in  ['pred.csv', 'pred_pos.csv' , 'pred_neg.csv']]
        name_list = ['pred', 'pred_pos', 'pred_neg']
        plot_multi_roc(files, name_list=name_list, save_file=os.path.join(self.result_folder, 'roc.jpg'))
        for f in files:
            get_matrixs(f)


def main(params):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rg_lvt(ref_num=params['ref_num'], device=device)

    for key in ['train', 'val', 'test']:
        test_file = os.path.join(params['label_folder'], key + '_index.csv')
        result_child_folder = os.path.join(params['result_folder'], key)
        os.makedirs(result_child_folder, exist_ok=True)

        loaders = GenerateDataLoader(params["data_root"], params['label_folder'], 
                                    params["data_modes"], params["roi_modes"], 
                                    params["input_shape"], params["patch_size"], 
                                    params["ref_num"], params["batch_size"], crop_roi=None
                                    ).get_test_loader(test_file, is_get_ref=True)

        tester = Tester(loaders, model, params["weight_folder"], result_child_folder, device)
        tester.run()



if __name__ == '__main__':
    params = {
            "data_root": r'./data/HR_data',
            'label_folder': r'./data/HR_index/5_fold/fold_0',
            "weight_folder": r'./outputs/train/fold_0/model',
            "result_folder": r'./outputs/test',
            "data_modes": 'QSMblock.nii.gz', 
            "roi_modes": 'ROIblock.nii.gz',
            "input_shape": (64, 128, 32),
            "patch_size": (48, 64, 16),
            "ref_num": 5,
            "batch_size": 1
        }

    main(params)
 
