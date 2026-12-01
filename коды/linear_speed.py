import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

N_NOMINAL = 0.11  # номинальная нагрузка
R = 0.031         # радиус колеса, м
L = 0.159         # база робота, м

CSV_PATH = r"C:\UIRS\surface-classification\combined_processed_4W.csv"
BIMODAL_SURFACES = ['eva_foam_tiles', 'linoleum', 'long_carpet']
REFERENCE_SURFACE = 'ceramic_tiles'  # эталон с одним облаком Ke

print("Загрузка данных...")
df = pd.read_csv(CSV_PATH)
print(f"Загружено: {len(df):,} строк")

# Скорости колёс (рад/с)
w1 = df['wheel_angular_velocity.1']
w2 = df['wheel_angular_velocity.2']
w3 = df['wheel_angular_velocity.3']
w4 = df['wheel_angular_velocity.4']

# Линейная скорость робота (м/с) — поступательное движение
df['v_linear'] = R * (w1 + w2 + w3 + w4) / 4.0
df['v_abs'] = df['v_linear'].abs()  # модуль скорости

# Угловая скорость поворота (рад/с)
v_left = R * (w1 + w4) / 2.0
v_right = R * (w2 + w3) / 2.0
df['omega_robot'] = (v_left - v_right) / L

# Ke
numerator = (
    df['wheel_load.1'] * w1 +
    df['wheel_load.2'] * w2 +
    df['wheel_load.3'] * w3 +
    df['wheel_load.4'] * w4
)
denominator = N_NOMINAL * (w1.abs() + w2.abs() + w3.abs() + w4.abs())
denominator = denominator.replace(0, np.nan)
df['Ke'] = (numerator / denominator).replace([np.inf, -np.inf], np.nan).fillna(0)

print(f"  Рассчитаны: v_linear, omega_robot, Ke")
print(f"   Диапазон v_abs: {df['v_abs'].min():.3f} — {df['v_abs'].max():.3f} м/с")
print(f"   Диапазон omega: {df['omega_robot'].min():.3f} — {df['omega_robot'].max():.3f} рад/с")
print(f"   Диапазон Ke: {df['Ke'].min():.3f} — {df['Ke'].max():.3f}")

fig, axes = plt.subplots(len(BIMODAL_SURFACES) + 1, 3, figsize=(15, 4 * (len(BIMODAL_SURFACES) + 1)))

surfaces_to_plot = BIMODAL_SURFACES + [REFERENCE_SURFACE]
for row, surf in enumerate(surfaces_to_plot):
    d = df[df['surface'] == surf]
    label = surf + ('  (эталон)' if surf == REFERENCE_SURFACE else '')
    
    # Ke
    axes[row, 0].hist(d['Ke'].dropna(), bins=60, color='steelblue', alpha=0.8)
    axes[row, 0].set_title(f'{label}: Ke')
    axes[row, 0].set_xlabel('Ke')
    
    # omega_robot (угловая скорость поворота)
    axes[row, 1].hist(d['omega_robot'].dropna(), bins=60, color='seagreen', alpha=0.8)
    axes[row, 1].set_title(f'{label}: omega_robot (поворот)')
    axes[row, 1].set_xlabel('рад/с')
    
    # v_abs (линейная скорость)
    axes[row, 2].hist(d['v_abs'].dropna(), bins=60, color='indianred', alpha=0.8)
    axes[row, 2].set_title(f'{label}: |v| (линейная скорость)')
    axes[row, 2].set_xlabel('м/с')

plt.tight_layout()
plt.savefig(r"C:\UIRS\surface-classification\distributions_v_omega_ke.png", dpi=300)
plt.show()
print("\n Сохранено: distributions_v_omega_ke.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for surf in BIMODAL_SURFACES:
    d = df[df['surface'] == surf]
    axes[0].scatter(d['Ke'], d['v_abs'], s=2, alpha=0.4, label=surf)
    axes[1].scatter(d['Ke'], d['omega_robot'], s=2, alpha=0.4, label=surf)

axes[0].set_xlabel('Ke')
axes[0].set_ylabel('|v|, м/с')
axes[0].set_title('Ke vs линейная скорость')
axes[0].axhline(0.05, color='k', ls='--', lw=1, label='порог "стоит"')
axes[0].legend(fontsize=9)

axes[1].set_xlabel('Ke')
axes[1].set_ylabel('omega_robot, рад/с')
axes[1].set_title('Ke vs угловая скорость (поворот)')
axes[1].axvline(0.0, color='gray', ls=':', lw=1)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(r"C:\UIRS\surface-classification\ke_vs_v_and_omega.png", dpi=300)
plt.show()
print(" Сохранено: ke_vs_v_and_omega.png")

STOP_THRESHOLD_V = 0.05  # м/с — ниже этого считаем "стоит"
STOP_THRESHOLD_OMEGA = 0.05  # рад/с — ниже этого считаем "не поворачивает"
STOP_THRESHOLD_KE = 0.1  # Ke ≈ 0

print(f"\n Доля времени с остановкой (|v| < {STOP_THRESHOLD_V} м/с) ")
print(f"{'Поверхность':<25} | {'|v|<0.05':<10} | {'|omega|<0.05':<12} | {'Ke<0.1':<10}")

for surf in BIMODAL_SURFACES + [REFERENCE_SURFACE]:
    d = df[df['surface'] == surf]
    stop_frac = (d['v_abs'] < STOP_THRESHOLD_V).mean()
    zero_omega_frac = (d['omega_robot'].abs() < STOP_THRESHOLD_OMEGA).mean()
    zero_ke_frac = (d['Ke'].abs() < STOP_THRESHOLD_KE).mean()
    print(f"{surf:<25} | {stop_frac:<10.1%} | {zero_omega_frac:<12.1%} | {zero_ke_frac:<10.1%}")

print(f"\nСравнение LOW-Ke и HIGH-Ke экспериментов ")
for surf in BIMODAL_SURFACES:
    d = df[df['surface'] == surf]
    median_ke = d['Ke'].median()
    
    low_exp = d[d['Ke'] < median_ke]
    high_exp = d[d['Ke'] >= median_ke]
    
    print(f"\n{surf}:")
    print(f"  LOW-Ke:  v_avg={low_exp['v_abs'].mean():.3f}, omega_avg={low_exp['omega_robot'].abs().mean():.3f}, Ke_avg={low_exp['Ke'].mean():.3f}")
    print(f"  HIGH-Ke: v_avg={high_exp['v_abs'].mean():.3f}, omega_avg={high_exp['omega_robot'].abs().mean():.3f}, Ke_avg={high_exp['Ke'].mean():.3f}")
    
    # Доля остановок в каждой группе
    low_stop = (low_exp['v_abs'] < STOP_THRESHOLD_V).mean()
    high_stop = (high_exp['v_abs'] < STOP_THRESHOLD_V).mean()
    print(f"  Доля остановок: LOW={low_stop:.1%}, HIGH={high_stop:.1%}")