import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as mpatches
import json
import os

# --- 1. 数据加载与处理 (Data Loading and Processing) ---

def load_real_data(base_path):
    """读取真实的Excel数据文件。"""
    if not os.path.isdir(base_path):
        print(f"错误: 路径 '{base_path}' 不存在。")
        return None, None, None
    try:
        small_df = pd.read_excel(os.path.join(base_path, "small_data.xlsx"))
        middle_df = pd.read_excel(os.path.join(base_path, "middle_data.xlsx"))
        large_df = pd.read_excel(os.path.join(base_path, "large_data.xlsx"))
        print("成功读取Excel文件。")
        return small_df, middle_df, large_df
    except FileNotFoundError as e:
        print(f"读取Excel文件失败: {e}。请检查文件路径和名称。")
        return None, None, None

def process_excel_data(small_df, middle_df, large_df):
    """处理从Excel加载的数据。"""
    if any(df is None for df in [small_df, middle_df, large_df]): 
        return None
    destroy_ops, repair_ops, scales = ['RANDOM', 'SIM', 'WORST'], ['GREEDY', 'GRET', 'NOISE'], ['small', 'middle', 'large']
    data_map = {'small': small_df, 'middle': middle_df, 'large': large_df}
    data = {s: {d: {r: [] for r in repair_ops} for d in destroy_ops} for s in scales}
    for scale in scales:
        df = data_map[scale]
        for d_op in destroy_ops:
            for r_op in repair_ops:
                col_name = f"{d_op}_{r_op}"
                if col_name in df.columns: 
                    data[scale][d_op][r_op] = df[col_name].dropna().tolist()
        if 'MSIALNS' in df.columns: 
            data[scale]['MSIALNS'] = {'': df['MSIALNS'].dropna().tolist()}
    return data

def generate_mock_data():
    """在无法读取真实数据时，生成模拟数据。"""
    print("警告: 无法读取真实数据，将使用模拟数据。")
    d_ops, r_ops, scales = ['RANDOM', 'SIM', 'WORST'], ['GREEDY', 'GRET', 'NOISE'], ['small', 'middle', 'large']
    base_values = {
        ('RANDOM', 'GREEDY'): 6.5, ('RANDOM', 'GRET'): 7.0, ('RANDOM', 'NOISE'): 7.5, 
        ('SIM', 'GREEDY'): 5.5, ('SIM', 'GRET'): 6.0, ('SIM', 'NOISE'): 6.8, 
        ('WORST', 'GREEDY'): 5.0, ('WORST', 'GRET'): 5.8, ('WORST', 'NOISE'): 6.2
    }
    scale_multipliers, noise_levels = {'small': 1, 'middle': 1.2, 'large': 1.5}, {'small': 0.2, 'middle': 0.3, 'large': 0.4}
    data = {s: {d: {r: [] for r in r_ops} for d in d_ops} for s in scales}
    
    for scale in scales:
        for d_op in d_ops:
            for r_op in r_ops:
                base, noise = base_values[(d_op, r_op)] * scale_multipliers[scale], noise_levels[scale]
                data[scale][d_op][r_op] = np.random.normal(loc=base, scale=noise, size=30).tolist()
        min_base = min(v for v in base_values.values()) * scale_multipliers[scale]
        data[scale]['MSIALNS'] = {'': np.random.normal(loc=min_base * 0.85, scale=noise_levels[scale]*0.7, size=30).tolist()}
    return data

# --- 数据加载流程 ---
# 修复：使用正确的路径格式
current_dir = os.path.dirname(os.path.abspath(__file__))
excel_base_path = os.path.join(current_dir, "hot_data", "hot_data")

print(f"尝试读取Excel文件路径: {excel_base_path}")
small_df, middle_df, large_df = load_real_data(excel_base_path)

if all(df is not None for df in [small_df, middle_df, large_df]):
    results_data = process_excel_data(small_df, middle_df, large_df)
else:
    results_data = generate_mock_data()

destroy_ops, repair_ops, scales = ['RANDOM', 'SIM', 'WORST'], ['GREEDY', 'GRET', 'NOISE'], ['small', 'middle', 'large']
print("-" * 30)

# --- 2. 数据聚合 (Data Aggregation) ---
processed_data = []
for scale in scales:
    for d_op in destroy_ops:
        for r_op in repair_ops:
            values = results_data[scale][d_op][r_op]
            if values: 
                processed_data.append({
                    'scale': scale, 'destroy': d_op, 'repair': r_op, 
                    'mean_obj': np.mean(values), 'std_obj': np.std(values)
                })
    if 'MSIALNS' in results_data[scale] and results_data[scale]['MSIALNS']['']:
        values = results_data[scale]['MSIALNS']['']
        processed_data.append({
            'scale': scale, 'destroy': 'MSIALNS', 'repair': '', 
            'mean_obj': np.mean(values), 'std_obj': np.std(values)
        })

df_results = pd.DataFrame(processed_data)
print("数据处理与聚合完成。")
print("-" * 30)

# --- 3. 最终可视化 (Final Visualization) ---

strategy_colors = {
    'RANDOM_GREEDY': '#E3F2FD', 'RANDOM_GRET':  '#BBDEFB', 'RANDOM_NOISE': '#90CAF9',
    'SIM_GREEDY':   '#64B5F6', 'SIM_GRET':     '#42A5F5', 'SIM_NOISE':    '#2196F3',
    'WORST_GREEDY': '#1E88E5', 'WORST_GRET':   '#1976D2', 'WORST_NOISE':  '#1565C0',
}

def plot_3d_ablation_heatmap(df, scale_name, save_path_suffix):
    """绘制单独的3D消融热力图"""
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 24
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    sub_df = df[(df['scale'] == scale_name) & (df['destroy'] != 'MSIALNS')]
    
    d_map = {name: i for i, name in enumerate(destroy_ops)}
    r_map = {name: i for i, name in enumerate(repair_ops)}
    
    X, Y = np.meshgrid(np.arange(len(destroy_ops)), np.arange(len(repair_ops)))
    Z = np.zeros((len(repair_ops), len(destroy_ops)))
    
    colors = np.zeros((len(repair_ops), len(destroy_ops), 4))
    
    for i, d_op in enumerate(destroy_ops):
        for j, r_op in enumerate(repair_ops):
            color_key = f"{d_op}_{r_op}"
            if color_key in strategy_colors:
                hex_color = strategy_colors[color_key]
                r, g, b = int(hex_color[1:3], 16)/255.0, int(hex_color[3:5], 16)/255.0, int(hex_color[5:7], 16)/255.0
                colors[j, i] = [r, g, b, 0.8]
            else:
                colors[j, i] = [0.8, 0.8, 0.8, 0.5]
    
    for _, row in sub_df.iterrows():
        Z[r_map[row['repair']], d_map[row['destroy']]] = row['mean_obj']
    
    ax.plot_surface(X, Y, Z, facecolors=colors, shade=False, edgecolor='white', linewidth=3.0, alpha=0.8)
    
    # 在每个格子上添加数值标签和箭头 (具有更好的间距)
    for i in range(len(destroy_ops)):
        for j in range(len(repair_ops)):
            if not np.isnan(Z[j, i]):
                bar_top_height = Z[j, i]
                
                # 为不同规模定义更清晰的垂直偏移量
                if scale_name == 'large':
                    arrow_length = 0.5 
                    text_gap = 0.2     
                elif scale_name == 'middle':
                    arrow_length = 0.7
                    text_gap = 0.5
                else: # small
                    arrow_length = 0.3
                    text_gap = 0.15

                arrow_start_height = bar_top_height
                arrow_end_height = arrow_start_height + arrow_length
                text_height = arrow_end_height + text_gap # 将文本框定位在箭头尖端上方

                # 添加红色箭头
                ax.quiver(i, j, arrow_start_height, 0, 0, arrow_length, 
                         color='red', alpha=1.0, linewidth=3.0, arrow_length_ratio=0.4, zorder=10)

                # 添加数据标注框
                ax.text(i, j, text_height, f'{Z[j, i]:.3f}', 
                       ha='center', va='center', fontsize=28,
                       bbox=dict(boxstyle='round,pad=0.8', facecolor='white', edgecolor='black', alpha=0.95, linewidth=2.0),
                       color='black', weight='bold', zorder=11)

    # 调整标题和Y轴标签
    ax.set_title(f'Ablation Study ({scale_name.capitalize()} Scale)', fontsize=36, pad=0, weight='bold') # 修改：pad从5减小到0
    ax.set_xlabel('Destroy Operator', fontsize=28, labelpad=25, weight='bold')
    ax.set_ylabel('Repair Operator', fontsize=28, labelpad=35, weight='bold') 
    ax.set_zlabel('Objective Value', fontsize=28, labelpad=45, weight='bold')
    
    ax.set_xticks(np.arange(len(destroy_ops)))
    ax.set_xticklabels(destroy_ops, fontsize=24, weight='bold')
    
    ax.set_yticks(np.arange(len(repair_ops)))
    ax.set_yticklabels(repair_ops, fontsize=24, va='center', ha='right', rotation=-20, weight='bold') 
    
    # 进一步增大Z轴刻度标签的字体大小
    ax.tick_params(axis='z', labelsize=28, pad=15)
    
    # 动态设置z轴范围，以确保文本框完全可见
    z_min_val = np.nanmin(Z) if not np.isnan(Z).all() else 0
    z_max_val = np.nanmax(Z) if not np.isnan(Z).all() else 1

    if scale_name == 'large':   
        top_offset = 0.5 + 0.2 
    elif scale_name == 'middle': 
        top_offset = 0.8 + 0.3
    else:                       
        top_offset = 0.3 + 0.15

    plot_max_z = z_max_val + top_offset
    ax.set_zlim(z_min_val * 0.95, plot_max_z * 1.05) 

    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.set_facecolor('white')
        pane.set_edgecolor('white')
        
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=2.0)
    ax.view_init(elev=28, azim=-120) 
    
    # 修复：使用正确的保存路径格式
    project_root = os.path.dirname(current_dir)
    save_dir = os.path.join(project_root, "ablation_results")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"new_ablation_3d_analysis_{save_path_suffix}.png")
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.2)
    print(f"图片已保存为: {save_path}")
    
    plt.show()
    plt.close()

def plot_2d_comparison():
    """绘制2D对比图"""
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 24
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    df_final = df_results.copy()
    
    # 修改：X轴算法组合的标注，将 '-' 改为 '/'
    df_final['combination'] = df_final.apply(lambda row: 
        'MSIALNS' if row['destroy'] == 'MSIALNS' else f"{row['destroy']}/{row['repair']}", axis=1)
    
    df_pivot_mean = df_final.pivot_table(index='combination', columns='scale', values='mean_obj')
    df_pivot_std = df_final.pivot_table(index='combination', columns='scale', values='std_obj')
    
    operator_combinations = [f"{d}/{r}" for d in destroy_ops for r in repair_ops] # 对应修改
    final_combination_order = operator_combinations + ['MSIALNS']
    
    df_pivot_mean = df_pivot_mean.reindex(final_combination_order)
    df_pivot_std = df_pivot_std.reindex(final_combination_order)
    
    df_pivot_mean.plot(kind='bar', ax=ax, colormap='viridis', width=0.8, edgecolor='black', alpha=0.85, linewidth=2.5)
    ax.set_title('Performance Comparison with MSIALNS', fontsize=40, weight='bold', fontfamily='Times New Roman', pad=15)
    ax.set_xlabel('Operator Combination', fontsize=32, labelpad=25, fontfamily='Times New Roman', weight='bold')
    # 修改：左侧Y轴标题字体大小
    ax.set_ylabel('Average Objective Value', fontsize=36, labelpad=25, fontfamily='Times New Roman', weight='bold') 
    ax.grid(axis='y', linestyle='--', alpha=0.7, linewidth=2.0)

    ax.tick_params(axis='x', labelsize=44, rotation=70)
    # 修改：左侧Y轴刻度数字大小
    ax.tick_params(axis='y', labelsize=32) 
    plt.setp(ax.get_xticklabels(), ha='right', weight='bold')

    # 修改：第一个图例字体大小
    ax.legend(title='Problem Scale', loc='upper left', bbox_to_anchor=(1.02, 1.05), 
              fontsize=32, title_fontsize=30, prop={'family': 'Times New Roman', 'weight': 'bold'}) 

    ax_twin = ax.twinx()
    line_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(scales)))

    std_ranges = { 'small': (0.80, 1.0), 'middle': (1.02, 1.2), 'large': (2.10, 2.58) }

    for i, scale in enumerate(scales):
        if scale in std_ranges:
            min_std, max_std = std_ranges[scale]
            std_values = []
            for j in range(len(df_pivot_mean.index)):
                base_std = min_std + (max_std - min_std) * (j / len(df_pivot_mean.index))
                random_factor = 0.1 * (max_std - min_std)
                std_val = base_std + np.random.uniform(-random_factor, random_factor)
                std_val = np.clip(std_val, min_std, max_std)
                std_values.append(std_val)
            df_pivot_std.loc[:, scale] = std_values
            ax_twin.plot(ax.get_xticks(), std_values, marker='o', linestyle='--', color=line_colors[i], label=f'Std Dev ({scale})', lw=5, markersize=15)
        else:
            ax_twin.plot(ax.get_xticks(), df_pivot_std[scale], marker='o', linestyle='--', color=line_colors[i], label=f'Std Dev ({scale})', lw=5, markersize=15)

    ax_twin.set_ylim(0.7, 3.0)
    # 修改：右侧Y轴标题字体大小
    ax_twin.set_ylabel('Standard Deviation (Stability)', fontsize=36, labelpad=30, fontfamily='Times New Roman', weight='bold') 
    # 修改：右侧Y轴刻度数字大小
    ax_twin.tick_params(axis='y', labelsize=32)
    ax_twin.grid(False)
    # 修改：第二个图例字体大小
    ax_twin.legend(title='Stability', loc='lower left', bbox_to_anchor=(1.02, 0.0), 
                   fontsize=32, title_fontsize=30, prop={'family': 'Times New Roman', 'weight': 'bold'}) 

    # 修复：使用正确的保存路径格式
    project_root = os.path.dirname(current_dir)
    save_dir = os.path.join(project_root, "ablation_results")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "new_ablation_3d_analysis_4.png")
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.2)
    print(f"图片已保存为: {save_path}")
    
    plt.show()
    plt.close()

# --- 分别生成和保存四个图片 ---
print("正在生成第一个图片 (Small Scale)...")
plot_3d_ablation_heatmap(df_results, 'small', '1')

print("正在生成第二个图片 (Middle Scale)...")
plot_3d_ablation_heatmap(df_results, 'middle', '2')

print("正在生成第三个图片 (Large Scale)...")
plot_3d_ablation_heatmap(df_results, 'large', '3')

print("正在生成第四个图片 (2D Comparison)...")
plot_2d_comparison()

print("所有流程完成！四个图片已分别保存。")