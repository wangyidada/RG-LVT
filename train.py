import os
import time
from statistics import mean

import numpy as np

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

from monai.utils import set_determinism
from losses import LossFunction, Metrics
from model_config import build_rg_lvt

import torch
from torch.utils.tensorboard import SummaryWriter
from data_loader import GenerateDataLoader
from utils.early_stopping import EarlyStopping
set_determinism(seed=6)


class Trainer:
    def __init__(self, Loaders, nets, early_stopping, save_step, log_path, max_epochs, device, weight_file=None):
        self.Loaders = Loaders
        self.model = nets['model']
        self.optimizer = nets['optimizer']
        self.loss_function = nets['loss']
        self.lr_scheduler = nets['lr_scheduler']
        self.early_stopping = early_stopping

        self.max_epochs = max_epochs
        self.log_path = log_path
        self.save_step = save_step
        self.device = device
        self.weight_file = weight_file
        self.writer = SummaryWriter(os.path.join(self.log_path, 'log_dir'))
        torch.backends.cudnn.benchmark = True
    
    def run(self):
        total_start = time.time()
        if self.weight_file is not None:
            self.load_weight()
        for epoch in range(self.max_epochs):
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.max_epochs}")

            train_loader, val_loader, ref_pos_loader, ref_neg_loader = self.Loaders.get_loader()
            train_loss, train_metric = self.train(train_loader, ref_pos_loader, ref_neg_loader, epoch)
            eval_loss, eval_metric = self.eval(val_loader, ref_pos_loader, ref_neg_loader, epoch)
            self.to_tensorborad(train_loss, train_metric, eval_loss, eval_metric, epoch)

            if self.on_epoch_end(epoch, self.early_stopping, self.save_step, loss_mean= -1 * (eval_metric['auc_pos'] + eval_metric['auc_neg'] +eval_metric['auc_pred'])):
                print('Early stopping')
                total_time = time.time() - total_start
                print(f"train completed, at epoch: {epoch+1}, total time: {total_time}.")
                break
        self.writer.close()

    def run_epoch(self, loader, ref_pos_loader, ref_neg_loader, phase, epoch):
        epoch_start = time.time()
        epoch_loss_total, epoch_pos_loss, epoch_neg_loss, epoch_pred_loss = [], [], [], []
        epoch_preds_pos, epoch_preds_neg, epoch_preds, epoch_targets = [], [], [], []
        for batch_pos_data, batch_neg_data in zip(ref_pos_loader, ref_neg_loader):
            for batch_data in loader:
                batch_img, batch_pos_img, batch_neg_img, batch_labels = (batch_data["image"].to(self.device),
                                                                        batch_pos_data["image"].to(self.device),
                                                                        batch_neg_data["image"].to(self.device),
                                                                        batch_data["label"].to(self.device))
                batch_input = [batch_pos_img, batch_neg_img, batch_img]

                if phase == 'train':
                    with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                        preds_pos, preds_neg, preds = self.model(batch_input)
                        loss_dict = self.loss_function.run(preds_pos, preds_neg, preds, batch_labels)
                        loss = loss_dict['loss_total']

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                elif phase == 'eval':
                    self.model.eval()
                    with torch.no_grad():
                        preds_pos, preds_neg, preds = self.model(batch_input)
                        loss_dict = self.loss_function.run(preds_pos, preds_neg, preds, batch_labels)
                        loss = loss_dict['loss_total']
                
                epoch_loss_total.append(loss.item())
                epoch_pos_loss.append(loss_dict['loss_pos'].item())
                epoch_neg_loss.append(loss_dict['loss_neg'].item())
                epoch_pred_loss.append(loss_dict['loss_pred'].item())


                preds_pos = preds_pos[:, 1].detach().cpu().numpy().flatten()
                preds_neg = preds_neg[:, 1].detach().cpu().numpy().flatten()
                preds = preds[:, 1].detach().cpu().numpy().flatten()
                targets = batch_labels.detach().cpu().numpy().flatten()
                
                epoch_preds_pos += list(preds_pos)
                epoch_preds_neg += list(preds_neg)
                epoch_preds += list(preds)
                epoch_targets += list(targets)


        metric_value = Metrics(epoch_preds_pos, epoch_preds_neg, epoch_preds, epoch_targets)
        loss_value = {'loss_pos':mean(epoch_pos_loss), 'loss_neg':mean(epoch_neg_loss), 
                      'loss_pred':mean(epoch_pred_loss), 'loss_total': mean(epoch_loss_total)}
        print(f'time consuming of epoch {epoch + 1} is: {(time.time() - epoch_start):.4f}, loss is {loss_value}, metric is {metric_value}')
        
        self.lr_scheduler.step()
        return loss_value, metric_value

    def train(self, loader, ref_pos_loader, ref_neg_loader, current_epoch):
        phase = 'train'
        print(f'{phase} process:')
        loss_value, metric_value = self.run_epoch(loader, ref_pos_loader, ref_neg_loader, phase, current_epoch)
        return loss_value, metric_value

    def eval(self, loader, ref_pos_loader, ref_neg_loader, current_epoch):
        phase = 'eval'
        print(f'{phase} process:')
        loss_value, metric_value = self.run_epoch(loader, ref_pos_loader, ref_neg_loader, phase, current_epoch)
        return loss_value, metric_value

    def on_epoch_end(self, current_epoch,  early_stopping, save_step, loss_mean):
        state = dict()
        state['model'] = self.model.state_dict()
        state['optimizer'] = self.optimizer.state_dict()
        model_path = os.path.join(self.log_path, 'model')
        os.makedirs(model_path, exist_ok=True)
        if (current_epoch + 1) % save_step == 0:
            file_name = os.path.join(model_path, 'epoch' + str(current_epoch + 1) + '_model.pth')
            torch.save(state, file_name)
        early_stopping(loss_mean, state, current_epoch, model_path)
        return early_stopping.early_stop

    def to_tensorborad(self, train_loss, train_metric, eval_loss, eval_metric, current_epoch):


        self.writer.add_scalars('loss', {'train_positive': train_loss['loss_pos'],
                                        'train_negative': train_loss['loss_neg'],
                                        'train_prediction': train_loss['loss_pred'],
                                        'train_total': train_loss['loss_total'],
                                        'eval_positive': eval_loss['loss_pos'],
                                        'eval_negative': eval_loss['loss_neg'],
                                        'eval_prediction': eval_loss['loss_pred'],
                                        'eval_total': eval_loss['loss_total']},
                                        current_epoch)
        
        self.writer.add_scalars('AUC', {'train_positive': train_metric['auc_pos'],
                                         'train_negative': train_metric['auc_neg'],
                                         'train_prediction': train_metric['auc_pred'],
                                         'eval_positive': eval_metric['auc_pos'],
                                         'eval_negative': eval_metric['auc_neg'],
                                         'eval_prediction': eval_metric['auc_pred']},
                                         current_epoch)

    def load_weight(self):
        checkpoint = torch.load(self.weight_file)
        network = checkpoint['model']
        self.model.load_state_dict(network)


def main(params):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rg_lvt(ref_num=params['ref_num'], device=device)

    Loaders = GenerateDataLoader(params["data_root"], params['label_folder'], 
                                 params["data_modes"], params["roi_modes"], 
                                 params["input_shape"], params["patch_size"], 
                                 params["ref_num"], params["batch_size"],
                                 crop_roi=None)
       

    loss_function = LossFunction(weights=[0.5, 0.5, 1])
    optimizer = torch.optim.Adam(model.parameters(), params["lr"], weight_decay=1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    nets = {
        'model': model,
        'optimizer': optimizer,
        'loss': loss_function,
        'lr_scheduler': lr_scheduler
    }

    early_stopping = EarlyStopping(patience=params['patience'], verbose=True)

    trainer = Trainer(Loaders, nets, 
                      early_stopping, params['save_step'], 
                      params['log_path'], params['max_epochs'], 
                      device, params['weight_file'])
    trainer.run()


if __name__ == '__main__':
    params = {
        "data_root": r'./data/HR_data',
        'weight_file': None,
        'label_folder': r'./data/HR_index/5_fold/fold_0',
        "log_path": r'./outputs/train/fold_0',
        "data_modes": 'QSMblock.nii.gz', 
        "roi_modes": 'ROIblock.nii.gz',
        "input_shape": (64, 128, 32),
        "patch_size": (48, 64, 16),
        "ref_num": 1,
        "batch_size": 64,
        "patience": 50,
        "save_step": 1,
        "max_epochs": 500,
        'lr': 1e-3 
    }

    main(params)
