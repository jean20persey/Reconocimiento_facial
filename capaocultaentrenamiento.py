import cv2 as cv
import os
import numpy as np
from time import time
import os
import cv2 as cv
import numpy as np

# Ruta donde se encuentran los datos de entrenamiento
dataRuta = r'C:\Users\Acer\Desktop\Proyecto ASPERSAX\reconocimiento_facial\entrenamientos opencv ruidos\opencv-master\data\haarcascades'

# Listar todos los directorios (identidades) en la ruta de datos
listaData = os.listdir(dataRuta)
# Inicializar listas para almacenar IDs y datos de rostros
ids = []
rostrosData = []

# Variable para llevar el control de los IDs
id = 0

# Registro del tiempo inicial para calcular el tiempo de lectura
tiempoInicial = time()

# Recorrer cada directorio de identidad
for fila in listaData:
    rutacompleta = dataRuta + '/' + fila
    print('Iniciando lectura...')
    
    # Leer cada imagen dentro del directorio de la identidad
    for archivo in os.listdir(rutacompleta):
        print('Imagenes: ', fila + '/' + archivo)
        
        # Agregar el ID y la imagen leída (convertida a escala de grises) a las listas
        ids.append(id)
        rostrosData.append(cv.imread(rutacompleta + '/' + archivo, 0))  

    # Incrementar el ID para la siguiente identidad
    id = id + 1
    
    # Calcular y mostrar el tiempo total de lectura hasta ahora
    tiempofinalLectura = time()
    tiempoTotalLectura = tiempofinalLectura - tiempoInicial
    print('Tiempo total lectura: ', tiempoTotalLectura)

# Crear un modelo de reconocimiento facial usando Eigenfaces
entrenamientoEigenFaceRecognizer = cv.face.EigenFaceRecognizer_create()
print('Iniciando el entrenamiento...espere')

# Entrenar el modelo con los datos de rostros y sus respectivos IDs
entrenamientoEigenFaceRecognizer.train(rostrosData, np.array(ids))

# Calcular el tiempo final de entrenamiento
TiempofinalEntrenamiento = time()
tiempoTotalEntrenamiento = TiempofinalEntrenamiento - tiempoTotalLectura

# Mostrar el tiempo total de entrenamiento
print('Tiempo entrenamiento total: ', tiempoTotalEntrenamiento)

# Guardar el modelo entrenado en un archivo XML
entrenamientoEigenFaceRecognizer.write('EntrenamientoEigenFaceRecognizer.xml')
print('Entrenamiento concluido')