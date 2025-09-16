import cv2 as cv
import os
import imutils

# Ruta donde se encuentran los datos de entrenamiento
dataRuta = r'C:\Users\Acer\Desktop\Proyecto ASPERSAX\reconocimiento_facial\reconocimientofacial1\Data'

# Listar todos los directorios (identidades) en la ruta de datos
listaData = os.listdir(dataRuta)

# Crear el reconocedor EigenFace y cargar el modelo previamente entrenado
entrenamientoEigenFaceRecognizer = cv.face.EigenFaceRecognizer_create()
entrenamientoEigenFaceRecognizer.read('EntrenamientoEigenFaceRecognizer.xml')

# Cargar el clasificador en cascada para la detección de rostros
ruidos = cv.CascadeClassifier(r'C:\Users\Acer\Desktop\Proyecto ASPERSAX\reconocimiento_facial\entrenamientos opencv ruidos\opencv-master\data\haarcascades\haarcascade_frontalface_default.xml')

# Inicializar la cámara para captura de video
camara = cv.VideoCapture('1')

# Bucle principal para capturar video
while True:
    respuesta, captura = camara.read()  # Leer un frame de la cámara
    if respuesta == False:
        break  # Salir si no se puede leer el frame
    
    # Redimensionar la imagen para un procesamiento más eficiente
    captura = imutils.resize(captura, width=640)
    
    # Convertir la imagen a escala de grises
    grises = cv.cvtColor(captura, cv.COLOR_BGR2GRAY)
    idcaptura = grises.copy()  # Copia de la imagen en escala de grises para procesamiento posterior

    # Detectar rostros en la imagen
    cara = ruidos.detectMultiScale(grises, 1.3, 5)
    
    # Procesar cada rostro detectado
    for (x, y, e1, e2) in cara:
        # Extraer la región del rostro capturado
        rostrocapturado = idcaptura[y:y + e2, x:x + e1]
        
        # Redimensionar el rostro para el modelo de reconocimiento
        rostrocapturado = cv.resize(rostrocapturado, (160, 160), interpolation=cv.INTER_CUBIC)
        
        # Predecir el ID del rostro utilizando el modelo
        resultado = entrenamientoEigenFaceRecognizer.predict(rostrocapturado)
        
        # Mostrar el resultado en la imagen
        cv.putText(captura, '{}'.format(resultado), (x, y - 5), 1, 1.3, (0, 255, 0), 1, cv.LINE_AA)

        # Si la confianza de la predicción es baja, mostrar el ID de la persona
        if resultado[1] < 8000:
            cv.putText(captura, '{}'.format(listaData[resultado[0]]), (x, y - 20), 2, 1.1, (0, 255, 0), 1, cv.LINE_AA)
            cv.rectangle(captura, (x, y), (x + e1, y + e2), (255, 0, 0), 2)  # Dibujar un rectángulo alrededor del rostro
        else:
            cv.putText(captura, "No encontrado", (x, y - 20), 2, 0.7, (0, 255, 0), 1, cv.LINE_AA)
            cv.rectangle(captura, (x, y), (x + e1, y + e2), (255, 0, 0), 2)  # Rectángulo alrededor del rostro

    # Mostrar la imagen procesada
    cv.imshow("Resultados", captura)
    
    # Salir del bucle si se presiona la tecla 's'
    if cv.waitKey(1) == ord('s'):
        break

# Liberar la cámara y cerrar todas las ventanas
camara.release()
cv.destroyAllWindows()

