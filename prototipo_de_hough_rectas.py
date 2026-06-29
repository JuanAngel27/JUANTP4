import cv2
import numpy as np
import matplotlib.pyplot as plt

def ejecutar_hough():
    # 1. Crear una imagen sencilla de 300x300 con una recta
    img = np.zeros((300, 300), dtype=np.uint8)
    # Dibujamos una línea blanca (valor 255) desde (50, 250) hasta (250, 50)
    cv2.line(img, (50, 250), (250, 50), 255, 2)

    # 2. Detección de bordes usando el operador Canny
    # Canny es necesario para que Hough solo procese los píxeles de los bordes
    edges = cv2.Canny(img, 50, 150)

    # 3. Aplicar la Transformada de Hough (HoughLines)
    # rho = 1: resolución de 1 píxel
    # theta = np.pi/180: resolución de 1 grado
    # threshold = 50: número mínimo de votos para considerar una recta
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 50)

    # 4. Visualización de resultados
    plt.figure(figsize=(10, 5))
    
    # Mostrar bordes detectados
    plt.subplot(121)
    plt.imshow(edges, cmap='gray')
    plt.title('Bordes (Canny)')
    plt.axis('off')

    # Mostrar imagen original con la recta detectada superpuesta
    plt.subplot(122)
    plt.imshow(img, cmap='gray')
    plt.title('Recta Detectada (Hough)')
    plt.axis('off')

    if lines is not None:
        for rho, theta in lines[:, 0]:
            # Convertir coordenadas polares a cartesianas para graficar
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            # Proyectar puntos lejanos para dibujar la línea
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            plt.plot([x1, x2], [y1, y2], 'r', lw=2)
            
    plt.tight_layout()
    plt.show()

# Ejecutar la función
if __name__ == "__main__":
    ejecutar_hough()