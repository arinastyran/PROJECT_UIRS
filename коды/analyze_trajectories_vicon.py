import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


RAW_DIR = Path(r"C:\UIRS\surface-classification\data\train_set\raw")
KE_OMEGA_CSV = Path(r"C:\UIRS\surface-classification\data_with_ke_omega.csv")  # файл с Ke и omega
OUTPUT_DIR = Path(r"C:\UIRS\surface-classification\trajectory_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

BIMODAL_SURFACES = ['eva_foam_tiles', 'linoleum', 'long_carpet']
REFERENCE_SURFACE = 'ceramic_tiles'

print(" Загрузка данных с Ke и omega...")
df_ke = pd.read_csv(KE_OMEGA_CSV)
print(f" Загружено: {len(df_ke):,} строк")

# Функция для чтения сырых Vicon данных
def load_raw_vicon(surface, number):
    """Загружает полные сырые данные Vicon для эксперимента."""
    vicon_path = RAW_DIR / surface / "4W" / str(number) / "vicon-turtlebot_burger.csv"
    if not vicon_path.exists():
        return None
    
    df = pd.read_csv(vicon_path)
    # Нормализуем время
    df['Time'] = df['Time'] - df['Time'].min()
    return df[['Time', 'position.x', 'position.y', 'position.z']].rename(columns={
        'position.x': 'vicon_x',
        'position.y': 'vicon_y',
        'position.z': 'vicon_z'
    })

# Функция для расчёта метрик траектории
def calculate_trajectory_metrics(x, y):
    distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    total_path = distances.sum()
    
    if len(x) > 2:
        dx = np.diff(x)
        dy = np.diff(y)
        angles = np.arctan2(dy, dx)
        angle_changes = np.abs(np.diff(angles))
        angle_changes = np.where(angle_changes > np.pi, 2*np.pi - angle_changes, angle_changes)
        sharp_turns = (angle_changes > np.pi/4).sum()
    else:
        sharp_turns = 0
    
    area = (x.max() - x.min()) * (y.max() - y.min())
    jerkiness = sharp_turns / total_path if total_path > 0 else 0
    
    return {
        'total_path': total_path,
        'sharp_turns': sharp_turns,
        'area': area,
        'jerkiness': jerkiness,
        'x_range': x.max() - x.min(),
        'y_range': y.max() - y.min()
    }

# Анализ для каждой поверхности
print("\n Анализ траекторий (с полными данными Vicon)...")

for surface in BIMODAL_SURFACES + [REFERENCE_SURFACE]:
    print(f" {surface}")
    
    d_ke = df_ke[df_ke['surface'] == surface].copy()
    
    # Считаем средний Ke для каждого эксперимента
    exp_stats = d_ke.groupby('number_exper').agg({'Ke': 'mean'}).reset_index()
    
    if surface in BIMODAL_SURFACES:
        median_ke = exp_stats['Ke'].median()
        low_exps = exp_stats[exp_stats['Ke'] < median_ke]
        high_exps = exp_stats[exp_stats['Ke'] >= median_ke]
        
        print(f"\nLOW-Ke эксперименты (Ke < {median_ke:.2f}): {len(low_exps)}")
        print(f"HIGH-Ke эксперименты (Ke >= {median_ke:.2f}): {len(high_exps)}")
        
        if len(low_exps) > 0 and len(high_exps) > 0:
            low_exp = int(low_exps.iloc[0]['number_exper'])
            high_exp = int(high_exps.iloc[0]['number_exper'])
            
            # Загружаем ПОЛНЫЕ сырые данные Vicon
            vicon_low = load_raw_vicon(surface, low_exp)
            vicon_high = load_raw_vicon(surface, high_exp)
            
            if vicon_low is not None and vicon_high is not None:
                fig, axes = plt.subplots(1, 2, figsize=(14, 7))
                
                for idx, (vicon_df, exp_num, label, color) in enumerate([
                    (vicon_low, low_exp, f'LOW-Ke #{low_exp}', 'blue'),
                    (vicon_high, high_exp, f'HIGH-Ke #{high_exp}', 'orange')
                ]):
                    axes[idx].plot(vicon_df['vicon_x'], vicon_df['vicon_y'], 
                                  color=color, linewidth=1.5, alpha=0.8, label=label)
                    axes[idx].plot(vicon_df['vicon_x'].iloc[0], vicon_df['vicon_y'].iloc[0], 
                                  'go', markersize=12, label='Старт', zorder=5)
                    axes[idx].plot(vicon_df['vicon_x'].iloc[-1], vicon_df['vicon_y'].iloc[-1], 
                                  'rs', markersize=12, label='Финиш', zorder=5)
                    
                    metrics = calculate_trajectory_metrics(
                        vicon_df['vicon_x'].values, 
                        vicon_df['vicon_y'].values
                    )
                    
                    # Получаем Ke из df_ke
                    ke_mean = d_ke[d_ke['number_exper'] == exp_num]['Ke'].mean()
                    
                    axes[idx].set_title(f'{label}\nKe={ke_mean:.2f}\n'
                                       f'Путь: {metrics["total_path"]:.2f}м, '
                                       f'Повороты: {metrics["sharp_turns"]}', 
                                       fontsize=11, fontweight='bold')
                    axes[idx].set_xlabel('X, м')
                    axes[idx].set_ylabel('Y, м')
                    axes[idx].legend()
                    axes[idx].grid(True, alpha=0.3)
                    axes[idx].axis('equal')
                
                plt.tight_layout()
                filename = OUTPUT_DIR / f'trajectories_{surface}_full.png'
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.close()
                print(f" Сохранено: {filename}")
    
    else:
        # Эталонная поверхность
        if len(exp_stats) > 0:
            ref_exp = int(exp_stats.iloc[0]['number_exper'])
            vicon_ref = load_raw_vicon(surface, ref_exp)
            
            if vicon_ref is not None:
                fig, ax = plt.subplots(figsize=(7, 7))
                ax.plot(vicon_ref['vicon_x'], vicon_ref['vicon_y'], 
                       'green', linewidth=1.5, alpha=0.8, label=f'Эталон #{ref_exp}')
                ax.plot(vicon_ref['vicon_x'].iloc[0], vicon_ref['vicon_y'].iloc[0], 
                       'go', markersize=12, label='Старт', zorder=5)
                ax.plot(vicon_ref['vicon_x'].iloc[-1], vicon_ref['vicon_y'].iloc[-1], 
                       'rs', markersize=12, label='Финиш', zorder=5)
                
                metrics = calculate_trajectory_metrics(
                    vicon_ref['vicon_x'].values, 
                    vicon_ref['vicon_y'].values
                )
                
                ke_mean = d_ke[d_ke['number_exper'] == ref_exp]['Ke'].mean()
                
                ax.set_title(f'Эталон: {surface} #{ref_exp}\nKe={ke_mean:.2f}\n'
                            f'Путь: {metrics["total_path"]:.2f}м, '
                            f'Повороты: {metrics["sharp_turns"]}', 
                            fontsize=11, fontweight='bold')
                ax.set_xlabel('X, м')
                ax.set_ylabel('Y, м')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.axis('equal')
                
                plt.tight_layout()
                filename = OUTPUT_DIR / f'trajectory_{surface}_reference_full.png'
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.close()
                print(f" Сохранено: {filename}")

print("\n Анализ завершён! Результаты в папке:", OUTPUT_DIR)