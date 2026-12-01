import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Загрузка данных
df = pd.read_csv(r"C:\UIRS\surface-classification\combined_processed_4W.csv")

# Суммарная нагрузка
df['total_load'] = df['wheel_load.1'] + df['wheel_load.2'] + df['wheel_load.3'] + df['wheel_load.4']

N_NOMINAL = 0.11
R = 0.031
w1 = df['wheel_angular_velocity.1']
w2 = df['wheel_angular_velocity.2']
w3 = df['wheel_angular_velocity.3']
w4 = df['wheel_angular_velocity.4']

numerator = (
    df['wheel_load.1'] * w1 +
    df['wheel_load.2'] * w2 +
    df['wheel_load.3'] * w3 +
    df['wheel_load.4'] * w4
)
denominator = N_NOMINAL * (w1.abs() + w2.abs() + w3.abs() + w4.abs())
denominator = denominator.replace(0, np.nan)
df['Ke'] = (numerator / denominator).replace([np.inf, -np.inf], np.nan).fillna(0)

# Линейная скорость
df['v_abs'] = (R * (w1 + w2 + w3 + w4) / 4.0).abs()

BIMODAL_SURFACES = ['eva_foam_tiles', 'linoleum', 'long_carpet']
REFERENCE_SURFACE = 'ceramic_tiles'

fig, axes = plt.subplots(len(BIMODAL_SURFACES) + 1, 2, figsize=(14, 4 * (len(BIMODAL_SURFACES) + 1)))

surfaces_to_plot = BIMODAL_SURFACES + [REFERENCE_SURFACE]
for row, surf in enumerate(surfaces_to_plot):
    d = df[df['surface'] == surf]
    label = surf + ('  (эталон)' if surf == REFERENCE_SURFACE else '')
    
    # Нагрузка
    axes[row, 0].hist(d['total_load'].dropna(), bins=60, color='purple', alpha=0.8)
    axes[row, 0].set_title(f'{label}: суммарная нагрузка')
    axes[row, 0].set_xlabel('total_load')
    
    # Ke
    axes[row, 1].hist(d['Ke'].dropna(), bins=60, color='steelblue', alpha=0.8)
    axes[row, 1].set_title(f'{label}: Ke')
    axes[row, 1].set_xlabel('Ke')

plt.tight_layout()
plt.savefig(r"C:\UIRS\surface-classification\distributions_load_and_ke.png", dpi=300)
plt.show()

fig, ax = plt.subplots(figsize=(10, 7))

for surf in BIMODAL_SURFACES:
    d = df[df['surface'] == surf]
    ax.scatter(d['total_load'], d['Ke'], s=2, alpha=0.4, label=surf)

ax.set_xlabel('Суммарная нагрузка')
ax.set_ylabel('Ke')
ax.set_title('Ke vs суммарная нагрузка')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(r"C:\UIRS\surface-classification\ke_vs_load.png", dpi=300)
plt.show()

# === 3. СРАВНЕНИЕ LOW-KE И HIGH-KE ПО НАГРУЗКЕ ===
print("\n Сравнение LOW-Ke и HIGH-Ke экспериментов по нагрузке")
for surf in BIMODAL_SURFACES:
    d = df[df['surface'] == surf]
    median_ke = d['Ke'].median()
    
    low_exp = d[d['Ke'] < median_ke]
    high_exp = d[d['Ke'] >= median_ke]
    
    print(f"\n{surf}:")
    print(f"  LOW-Ke:  load_avg={low_exp['total_load'].mean():.3f}, Ke_avg={low_exp['Ke'].mean():.3f}")
    print(f"  HIGH-Ke: load_avg={high_exp['total_load'].mean():.3f}, Ke_avg={high_exp['Ke'].mean():.3f}")
    print(f"  Разница нагрузки: {(high_exp['total_load'].mean() / low_exp['total_load'].mean() - 1) * 100:.1f}%")