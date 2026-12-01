import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

vicon_path = Path(r"C:\UIRS\surface-classification\data\train_set\raw\artificial_grass\4W\5\vicon-turtlebot_burger.csv")

print(" Проверяем файл vicon-turtlebot_burger.csv...")
df = pd.read_csv(vicon_path)

print(f"\nРазмер таблицы: {df.shape}")
print(f" Столбцы: {df.columns.tolist()}")

if all(col in df.columns for col in ['position.x', 'position.y']):
    x_range = df['position.x'].max() - df['position.x'].min()
    y_range = df['position.y'].max() - df['position.y'].min()
    print(f"\nДиапазон движения:")
    print(f"   X: {df['position.x'].min():.3f} — {df['position.x'].max():.3f} (размах {x_range:.3f} м)")
    print(f"   Y: {df['position.y'].min():.3f} — {df['position.y'].max():.3f} (размах {y_range:.3f} м)")
    
    if x_range < 0.1 and y_range < 0.1:
        print(" Робот почти не двигался")
    else:
        print(" Робот реально двигался.")

# Строим траекторию из Vicon
if all(col in df.columns for col in ['position.x', 'position.y', 'position.z']):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Траектория X-Y
    axes[0].plot(df['position.x'], df['position.y'], 'b-', linewidth=1, alpha=0.7, label='Vicon траектория')
    axes[0].plot(df['position.x'].iloc[0], df['position.y'].iloc[0], 'go', markersize=10, label='Старт')
    axes[0].plot(df['position.x'].iloc[-1], df['position.y'].iloc[-1], 'rs', markersize=10, label='Финиш')
    axes[0].set_title('Траектория робота по данным Vicon')
    axes[0].set_xlabel('X, м')
    axes[0].set_ylabel('Y, м')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axis('equal')
    
    # Высота Z во времени
    axes[1].plot(df['position.z'], 'g-', linewidth=1)
    axes[1].set_title('Высота Z во времени')
    axes[1].set_xlabel('Кадр')
    axes[1].set_ylabel('Z, м')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('vicon_data_check.png', dpi=300)
    plt.show()
    print("\n График сохранён: vicon_data_check.png")

odom_path = Path(r"C:\UIRS\surface-classification\data\train_set\raw\artificial_grass\4W\5\odom.csv")
if odom_path.exists():
    print(f"\n Сравниваем с одометрией из {odom_path.name}...")
    df_odom = pd.read_csv(odom_path)
    print(f"   Столбцы одометрии: {df_odom.columns.tolist()[:10]}...")
    
    # Если в одометрии есть позиция
    if 'pose.pose.position.x' in df_odom.columns:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(df['position.x'], df['position.y'], 'b-', linewidth=2, label='Vicon', alpha=0.7)
        ax.plot(df_odom['pose.pose.position.x'], df_odom['pose.pose.position.y'], 
                'r--', linewidth=2, label='Одометрия', alpha=0.7)
        ax.set_title('Сравнение Vicon и одометрии')
        ax.set_xlabel('X, м')
        ax.set_ylabel('Y, м')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        plt.tight_layout()
        plt.savefig('vicon_vs_odom.png', dpi=300)
        plt.show()
        print("График сравнения сохранён: vicon_vs_odom.png")