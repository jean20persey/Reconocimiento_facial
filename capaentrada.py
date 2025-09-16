import cv2 as cv
import os
import imutils

# Nombre del modelo y ruta donde se guardarán las imágenes
modelo = 'Faiber'
ruta1 = r'C:\Users\Acer\Desktop\Proyecto ASPERSAX'
rutacompleta = ruta1 + '/' + modelo

# Crear el directorio si no existe
if not os.path.exists(rutacompleta):
    os.makedirs(rutacompleta)

# Inicializar la cámara (índice 1)
camara = cv.VideoCapture(1)

# Cargar el clasificador en cascada para detección de rostros
ruidos = cv.CascadeClassifier(r'C:\Users\Acer\Desktop\Proyecto ASPERSAX\reconocimiento_facial\entrenamientos opencv ruidos\opencv-master\data\haarcascades\haarcascade_frontalface_default.xml')

# Contador de imágenes capturadas
id = 0

# Bucle para capturar imágenes de la cámara
while True:
    # Leer un cuadro de la cámara
    respuesta, captura = camara.read()
    if respuesta == False:
        break
    
    # Redimensionar la imagen
    captura = imutils.resize(captura, width=640)

    # Convertir la imagen a escala de grises
    grises = cv.cvtColor(captura, cv.COLOR_BGR2GRAY)
    idcaptura = captura.copy()

    # Detectar rostros en la imagen
    cara = ruidos.detectMultiScale(grises, 1.3, 5)

    # Procesar cada rostro detectado
    for (x, y, e1, e2) in cara:
        # Dibujar un rectángulo alrededor del rostro
        cv.rectangle(captura, (x, y), (x + e1, y + e2), (0, 255, 0), 2)
        
        # Capturar la región del rostro
        rostrocapturado = idcaptura[y:y + e2, x:x + e1]
        # Redimensionar el rostro capturado
        rostrocapturado = cv.resize(rostrocapturado, (160, 160), interpolation=cv.INTER_CUBIC)
        
        # Guardar la imagen del rostro
        cv.imwrite(rutacompleta + '/imagen_{}.jpg'.format(id), rostrocapturado)
        id = id + 1
    
    # Mostrar el resultado en una ventana
    cv.imshow("Resultado rostro", captura)

    # Detener la captura después de 350 imágenes
    if id == 350:
        break

# Liberar la cámara y cerrar ventanas
camara.release()
cv.destroyAllWindows()