import pandas as pd
import matplotlib.pyplot as plt
import re
from pathlib import Path

# Путь к сырому файлу с отдельными маркерами 
vicon_raw_path = Path(r"C:\UIRS\surface-classification\data\train_set\raw\artificial_grass\4W\5\vicon-unlabeled_markers.csv")

print("Читаем файл маркеров...")
df_markers = pd.read_csv(vicon_raw_path)

# Берем первую строку (один момент времени)
row_text = df_markers['markers'].iloc[0]

# Извлекаем все координаты X и Y с помощью регулярных выражений
xs = [float(x) for x in re.findall(r'x:\s*([-\d.eE+]+)', row_text)]
ys = [float(y) for y in re.findall(r'y:\s*([-\d.eE+]+)', row_text)]

print(f"Найдено маркеров: {len(xs)}")
print(f"Координаты X: {xs}")
print(f"Координаты Y: {ys}")

# Строим график
if len(xs) >= 3:
    plt.figure(figsize=(6, 6))
    plt.scatter(xs, ys, s=200, c='red', zorder=5)
    
    # Соединяем точки, чтобы было видно фигуру
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            plt.plot([xs[i], xs[j]], [ys[i], ys[j]], 'b-', alpha=0.5)
            
    # Подписываем маркеры
    for i, (x, y) in enumerate(zip(xs, ys)):
        plt.annotate(f'M{i+1}', (x, y), textcoords="offset points", xytext=(5,5), fontsize=12)

    plt.title('Расположение маркеров Vicon на роботе (вид сверху)')
    plt.xlabel('X, м')
    plt.ylabel('Y, м')
    plt.grid(True)
    plt.axis('equal') # Чтобы треугольник не был сплюснут
    plt.tight_layout()
    plt.savefig('vicon_triangle_check.png', dpi=300)
    plt.show()
    print(" График сохранен: vicon_triangle_check.png")
else:
    print(" Не удалось найти координаты маркеров")