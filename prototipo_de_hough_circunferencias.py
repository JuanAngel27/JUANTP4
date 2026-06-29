import cv2
import numpy as np
import matplotlib.pyplot as plt

def ejecutar_hough_circulos():
    # 1. Crear una imagen negra de 400x400
    img = np.zeros((400, 400), dtype=np.uint8)
    # Dibujar una circunferencia (centro 200,200, radio 50, color blanco)
    cv2.circle(img, (200, 200), 50, 255, 2)
    
    # 2. Aplicar un filtro gaussiano para reducir ruido antes de procesar
    img_blur = cv2.medianBlur(img, 5)

    # 3. Aplicar Transformada de Hough para circunferencias
    # dp=1: resolución del acumulador (1 es igual a la resolución de la imagen)
    # minDist=100: distancia mínima entre centros de círculos detectados
    # param1=50: umbral alto para el detector de bordes Canny interno
    # param2=30: umbral del acumulador (a menor valor, más falsos positivos)
    circles = cv2.HoughCircles(img_blur, cv2.HOUGH_GRADIENT, dp=1, minDist=100,
                               param1=50, param2=30, minRadius=20, maxRadius=100)

    # 4. Visualización
    plt.figure(figsize=(6, 6))
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            # Dibujar el contorno del círculo
            cv2.circle(img_color, (i[0], i[1]), i[2], (0, 255, 0), 2)
            # Dibujar el centro
            cv2.circle(img_color, (i[0], i[1]), 2, (0, 0, 255), 3)

    plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
    plt.title('Circunferencia Detectada')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    ejecutar_hough_circulos()