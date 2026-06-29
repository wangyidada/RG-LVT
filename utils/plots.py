import matplotlib.pyplot as plt
import os
import itertools
import numpy as np
from sklearn.metrics import auc, roc_curve, accuracy_score
import pandas as pd


def get_pred_value(file, id_name='ID', pred_name='pred', label_name='label'):
    df = pd.read_csv(file)
    target = df[label_name].values
    pred = df[pred_name].values
    ids = df[id_name].values
    score = np.asarray(list(pred), dtype=np.float32)
    label = np.asarray(list(target), dtype=np.int32)
    ids = list(ids)
    return ids, label, score



def plot_multi_roc(files, name_list=None, save_file=None, pred_name='pred', label_name='label', title=None):
    # files is csv list
    data_list = []
    for file in files:
        _, label, score = get_pred_value(file, pred_name=pred_name, label_name=label_name)
        print(file)
        FPR, TPR, t = roc_curve(label, score)
        auc_value = auc(FPR, TPR)
        data_list.append([FPR, TPR, auc_value])
    plot_roc(data_list, names=name_list, save_file=save_file, dpi=500, title=title)



def plot_roc(values, names=['Training', 'Val', 'Testing'], save_file='ROC.jpg', dpi=500, title=None):
    # values = [[lFPR, TPR, auc], [FPR, TPR, auc], [FPR, TPR, auc]]
    colors_list=['blue', 'green', 'orange', 'red', 'purple', 
                  'pink', 'brown', 'cyan', 'gray', 'olive',
                  'navy', 'magenta']

    plt.figure(figsize=(8, 6))
    lw = 1.5
    size = 15
    for i in range(len(values)):
        FPR, TPR, auc = values[i][0], values[i][1], values[i][2]
        plt.plot(FPR, TPR, color=colors_list[i], lw=lw, label=names[i] +' ROC (AUC = %0.3f)' % auc)

    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1 - Specificity', size=size)
    plt.ylabel('Sensitivity', size=size)
    plt.legend(loc="lower right", fontsize=size - 2)
    if title is not None:
        plt.title(title, size=size+3)
    plt.tick_params(labelsize=size)
    plt.savefig(save_file, bbox_inches='tight', dpi=dpi)
    plt.show()


def plot_confusion_matrix(cm, classes=['NC', 'Patients'], cm_title = None, normalize=False, cmap=plt.cm.Blues, cm_file='cm.jpg'):
    plt.figure(figsize=(5, 5))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    print(cm)
    tick_marks = np.arange(len(classes))
    plt.axis("equal")
    ax = plt.gca()
    left, right = plt.xlim()
    ax.spines['left'].set_position(('data', left))
    ax.spines['right'].set_position(('data', right))
    for edge_i in ['top', 'bottom', 'right', 'left']:
        ax.spines[edge_i].set_edgecolor("white")

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        num = '{:.2f}'.format(cm[i, j]) if normalize else int(cm[i, j])
        plt.text(j, i, num,
                 verticalalignment='center',
                 horizontalalignment="center",
                 color="white" if num > thresh else "black", size=36)

    plt.tight_layout()
    plt.xticks(tick_marks, classes, size=12)
    plt.yticks(tick_marks, classes, size=12)
    if cm_title is None:
        plt.title('Confusion Matrix', size=24)
    else:
        plt.title(cm_title, size=24)

    plt.ylabel('Ground Truth', size=20)
    plt.xlabel('Prediction', size=20)
    plt.tight_layout()
    plt.savefig(cm_file, dpi=600, bbox_inches='tight')
    plt.show()


def get_matrixs(file, t_value=None):
    ids, label, pred = get_pred_value(file)
    FPR, TPR, t = roc_curve(label, pred)
    auc_value = auc(FPR, TPR)

    index = np.argmax(1 - FPR + TPR)
    pred_binary = np.zeros_like(label)
    if t_value is None:
        t_value = t[index]
    pred_binary[pred >= t_value] = 1
    acc = accuracy_score(label, pred_binary)
    print('AUC value is ', auc_value)
    print('ACC value is ', acc)
    print('t is ', t_value)
    return [ids, label, pred_binary]


def get_wrong_ids(file, t_value=None):
    ids, label, pred_binary = get_matrixs(file, t_value=t_value)
    label = np.array(label)
    pred_binary = np.array(pred_binary)
    ids = np.array(ids) 
    wrong_indices = np.where(label != pred_binary)[0] 
    wrong_ids = ids[wrong_indices].tolist()
    # print('Pred Wrong!', wrong_ids)
    return wrong_ids


def plot_Bar(metrics, models, save_file, title="Comprehensive Performance of Classification Models"):
    # 全局样式
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['grid.linewidth'] = 0.8
    
    # 数据校验与补全
    valid_models = {}
    n_metrics = len(metrics)
    for model_name, values in models.items():
        if values:
            padded_values = values + [np.nan] * (n_metrics - len(values))
            valid_models[model_name] = padded_values
    
    if not valid_models:
        print("警告：无有效模型数据，无法绘制条形图")
        return
    
    model_names = list(valid_models.keys())
    model_values = np.array(list(valid_models.values()))
    n_models = len(model_names)

    # 配色自适应
    color_palette = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#7209B7', '#F72585', '#4361EE']
    colors = [color_palette[i % len(color_palette)] for i in range(n_models)]

    # 条形图参数（保证X刻度在每组条形中心）
    bar_width = max(0.1, 0.8 / n_models)
    x = np.arange(n_metrics)  # X刻度位置 = 每组条形的中心
    x_offset = np.linspace(-(n_models-1)*bar_width/2, (n_models-1)*bar_width/2, n_models)

    # 初始化画布（加宽右侧空间放图例）
    fig, ax = plt.subplots(figsize=(max(8, n_metrics*1.5) + 2, 6))

    # 绘制分组条形
    for i, model_name in enumerate(model_names):
        if np.all(np.isnan(model_values[i])):
            continue
        ax.bar(x + x_offset[i], model_values[i], 
                      width=bar_width, 
                      color=colors[i], 
                      label=model_name,
                      alpha=0.85,
                      edgecolor='#333333',
                      linewidth=0.5)

    # ---------------------- 核心优化：X轴标签在每组条形正下方 ----------------------
    # 1. 强制X刻度位置为每组条形的中心（关键）
    ax.set_xticks(x)
    # 2. 设置X轴标签，水平居中对齐刻度（正下方核心）
    xtick_labels = ax.set_xticklabels(metrics, fontsize=14, rotation=15, ha='center')
    for label in xtick_labels:
        label.set_weight('bold')
        label.set_va('top')  # 标签顶部对齐刻度，紧贴条形底部
    
    # 3. 调整X轴刻度与标签的间距（避免重叠）
    ax.tick_params(axis='x', pad=8)  # pad控制标签与条形底部的距离
    
    # Y轴设置（从0.5开始）
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel('Performance Value', fontsize=15, color='#222222', labelpad=15)
    y_ticks = np.arange(0.5, 1.01, 0.1)
    ax.set_yticks(y_ticks)
    ytick_labels = ax.set_yticklabels([f'{v:.1f}' for v in y_ticks], fontsize=12)
    for label in ytick_labels:
        label.set_va('top')
        label.set_ha('right')
    ax.tick_params(axis='y', length=6, pad=8)
    
    # 网格线
    ax.grid(True, axis='y', linestyle='--', alpha=0.5, color='#999999')
    ax.set_axisbelow(True)
    
    # 图例（右侧）
    legend = ax.legend(loc='center left',
                       bbox_to_anchor=(1.02, 0.5),
                       ncol=1,
                       fontsize=15,
                       frameon=True,
                       fancybox=True,
                       framealpha=1.0,
                       borderpad=0.8,
                       labelspacing=1.0)
    for text in legend.get_texts():
        text.set_weight('medium')
    legend.get_frame().set_facecolor('#F8F9FA')
    legend.get_frame().set_edgecolor('#DDDDDD')
    
    # 标题
    title_obj = ax.set_title(title, fontsize=18, color='#222222', pad=20)
    title_obj.set_weight('bold')
    
    # 移除顶部/右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 保存图片
    plt.tight_layout()
    plt.savefig(save_file, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()





def plot_Spider(metrics, models, save_file, title=None):
    # 全局样式设置
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['grid.linewidth'] = 0.8
    
    n_metrics = len(metrics)
    # 6色专业配色（色盲友好）
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#7209B7']
    
    # 生成角度并闭合
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    # 初始化画布
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # 绘制模型曲线
    for i, (model_name, values) in enumerate(models.items()):
        if not values:
            continue
        values_plot = values + values[:1]
        ax.plot(angles, values_plot, 
                color=colors[i], 
                linewidth=2.5 if i == 0 else 2.0,
                label=model_name,
                alpha=0.9,
                solid_capstyle='round')
        ax.fill(angles, values_plot, color=colors[i], alpha=0.04, edgecolor='none')

    # ---------------------- 核心修复：分方向调整标签位置 ----------------------
    ax.set_xticks(angles[:-1])
    xtick_labels = ax.set_xticklabels(metrics, fontsize=15, color='#333333', weight='bold')

    # 基础pad值（所有标签的最小距离）
    base_pad = 2
    ax.tick_params(axis='x', pad=base_pad)
    
    # 关键：分角度调整标签的水平/垂直对齐，彻底避免左侧缩进
    for i, label in enumerate(xtick_labels):
        angle_rad = angles[i]
        angle_deg = np.rad2deg(angle_rad)
        
        # 分四个象限调整对齐方式
        if 0 <= angle_deg < 90:  # 右上侧
            label.set_rotation(angle_deg)
            label.set_ha('left')    # 左对齐，避免缩进
            label.set_va('bottom')
        elif 90 <= angle_deg < 180:  # 左上侧
            label.set_rotation(angle_deg)
            label.set_ha('right')   # 右对齐，核心解决左侧缩进！
            label.set_va('bottom')
        elif 180 <= angle_deg < 270:  # 左下侧
            label.set_rotation(angle_deg + 180)  # 文字正向
            label.set_ha('right')   # 右对齐，避免缩进
            label.set_va('top')
        else:  # 270 <= angle_deg < 360，右下侧
            label.set_rotation(angle_deg + 180)  # 文字正向
            label.set_ha('left')    # 左对齐
            label.set_va('top')

    # 径向轴优化
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ytick_labels = ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], 
                                      fontsize=12, color='#666666', weight='normal')
    ax.set_rlabel_position(30)  # 径向标签移到30度，避开左侧标签

    # 网格线与边框
    ax.grid(True, linestyle='--', alpha=0.5, color='#999999')
    ax.spines['polar'].set_color('#666666')

    # 图例优化（进一步右移，避开左侧标签）
    legend = ax.legend(loc='center left', 
                       bbox_to_anchor=(1.25, 0.5),  
                       fontsize=16,
                       frameon=True,
                       fancybox=True,
                       framealpha=1.0,
                       borderpad=1.0,
                       labelspacing=1.2)
    for text in legend.get_texts():
        text.set_weight('medium')
    legend.get_frame().set_facecolor('#F8F9FA')
    legend.get_frame().set_edgecolor('#DDDDDD')

    # 标题
    if title:
        ax.set_title(title, fontsize=18, color='#222222', pad=30, weight='bold')

    # 保存（确保标签完整）
    plt.tight_layout()
    plt.savefig(save_file, dpi=600, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()


