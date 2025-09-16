"""
Módulo mejorado para entrenamiento del modelo de reconocimiento facial
Versión mejorada de capaocultaentrenamiento.py con mejor manejo de errores y configuración centralizada
"""
import cv2 as cv
import os
import numpy as np
import logging
from time import time
from config import Config
from utils import ImageUtils

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceTrainer:
    def __init__(self):
        self.face_data = []
        self.labels = []
        self.label_names = []
        self.recognizer = None
        
    def load_training_data(self):
        """Cargar datos de entrenamiento desde el directorio de datos"""
        try:
            Config.ensure_directories()
            
            if not os.path.exists(Config.DATA_PATH):
                raise FileNotFoundError(f"Directorio de datos no encontrado: {Config.DATA_PATH}")
            
            # Obtener lista de personas (directorios)
            person_dirs = [d for d in os.listdir(Config.DATA_PATH) 
                          if os.path.isdir(os.path.join(Config.DATA_PATH, d))]
            
            if not person_dirs:
                raise ValueError("No se encontraron directorios de personas en los datos de entrenamiento")
            
            logger.info(f"Personas encontradas: {person_dirs}")
            
            start_time = time()
            total_images = 0
            
            # Procesar cada persona
            for label_id, person_name in enumerate(person_dirs):
                person_path = os.path.join(Config.DATA_PATH, person_name)
                self.label_names.append(person_name)
                
                logger.info(f"Procesando persona: {person_name} (ID: {label_id})")
                
                # Obtener todas las imágenes de la persona
                image_files = [f for f in os.listdir(person_path) 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                if not image_files:
                    logger.warning(f"No se encontraron imágenes para {person_name}")
                    continue
                
                person_images = 0
                
                # Procesar cada imagen
                for image_file in image_files:
                    image_path = os.path.join(person_path, image_file)
                    
                    try:
                        # Leer imagen en escala de grises
                        image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
                        
                        if image is None:
                            logger.warning(f"No se pudo leer la imagen: {image_path}")
                            continue
                        
                        # Preprocesar imagen si es necesario
                        if image.shape != Config.FACE_SIZE:
                            image = cv.resize(image, Config.FACE_SIZE, interpolation=cv.INTER_CUBIC)
                        
                        # Aplicar preprocesamiento adicional
                        image = ImageUtils.preprocess_face(image)
                        
                        # Agregar a los datos de entrenamiento
                        self.face_data.append(image)
                        self.labels.append(label_id)
                        person_images += 1
                        total_images += 1
                        
                    except Exception as e:
                        logger.error(f"Error procesando imagen {image_path}: {e}")
                        continue
                
                logger.info(f"Imágenes cargadas para {person_name}: {person_images}")
            
            loading_time = time() - start_time
            logger.info(f"Carga de datos completada en {loading_time:.2f} segundos")
            logger.info(f"Total de imágenes cargadas: {total_images}")
            logger.info(f"Total de personas: {len(self.label_names)}")
            
            if not self.face_data:
                raise ValueError("No se cargaron datos de entrenamiento válidos")
            
            return True
            
        except Exception as e:
            logger.error(f"Error cargando datos de entrenamiento: {e}")
            return False
    
    def train_model(self):
        """Entrenar el modelo de reconocimiento facial"""
        try:
            if not self.face_data or not self.labels:
                raise ValueError("No hay datos de entrenamiento cargados")
            
            logger.info("Iniciando entrenamiento del modelo...")
            start_time = time()
            
            # Crear reconocedor EigenFace
            self.recognizer = cv.face.EigenFaceRecognizer_create()
            
            # Convertir datos a arrays de numpy
            face_array = np.array(self.face_data)
            labels_array = np.array(self.labels)
            
            logger.info(f"Forma de los datos: {face_array.shape}")
            logger.info(f"Etiquetas únicas: {np.unique(labels_array)}")
            
            # Entrenar el modelo
            self.recognizer.train(face_array, labels_array)
            
            training_time = time() - start_time
            logger.info(f"Entrenamiento completado en {training_time:.2f} segundos")
            
            return True
            
        except Exception as e:
            logger.error(f"Error durante el entrenamiento: {e}")
            return False
    
    def save_model(self):
        """Guardar el modelo entrenado"""
        try:
            if self.recognizer is None:
                raise ValueError("No hay modelo entrenado para guardar")
            
            model_path = Config.get_model_path()
            self.recognizer.write(model_path)
            
            # Guardar también los nombres de las etiquetas
            labels_path = os.path.join(Config.MODELS_PATH, 'label_names.txt')
            with open(labels_path, 'w', encoding='utf-8') as f:
                for name in self.label_names:
                    f.write(f"{name}\n")
            
            logger.info(f"Modelo guardado en: {model_path}")
            logger.info(f"Nombres de etiquetas guardados en: {labels_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error guardando el modelo: {e}")
            return False
    
    def get_training_summary(self):
        """Obtener resumen del entrenamiento"""
        return {
            'total_images': len(self.face_data),
            'total_people': len(self.label_names),
            'people_names': self.label_names,
            'images_per_person': {name: self.labels.count(i) for i, name in enumerate(self.label_names)}
        }

def main():
    """Función principal"""
    logger.info("=== ENTRENAMIENTO DE MODELO DE RECONOCIMIENTO FACIAL ===")
    
    # Crear instancia del entrenador
    trainer = FaceTrainer()
    
    # Cargar datos de entrenamiento
    logger.info("Paso 1: Cargando datos de entrenamiento...")
    if not trainer.load_training_data():
        print("Error: No se pudieron cargar los datos de entrenamiento")
        return
    
    # Mostrar resumen de datos
    summary = trainer.get_training_summary()
    print(f"\n=== RESUMEN DE DATOS ===")
    print(f"Total de personas: {summary['total_people']}")
    print(f"Total de imágenes: {summary['total_images']}")
    print(f"Personas: {', '.join(summary['people_names'])}")
    print(f"\nImágenes por persona:")
    for person, count in summary['images_per_person'].items():
        print(f"  - {person}: {count} imágenes")
    
    # Confirmar entrenamiento
    response = input("\n¿Desea continuar con el entrenamiento? (s/n): ").strip().lower()
    if response != 's':
        print("Entrenamiento cancelado")
        return
    
    # Entrenar modelo
    logger.info("Paso 2: Entrenando modelo...")
    if not trainer.train_model():
        print("Error: Fallo durante el entrenamiento del modelo")
        return
    
    # Guardar modelo
    logger.info("Paso 3: Guardando modelo...")
    if not trainer.save_model():
        print("Error: No se pudo guardar el modelo")
        return
    
    print("\n¡Entrenamiento completado exitosamente!")
    print(f"Modelo guardado en: {Config.get_model_path()}")
    print("Ahora puede usar el sistema de reconocimiento facial.")

if __name__ == "__main__":
    main()
