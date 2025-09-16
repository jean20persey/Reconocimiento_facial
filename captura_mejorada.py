"""
Módulo mejorado para captura de imágenes de entrenamiento
Versión mejorada de capaentrada.py con mejor manejo de errores y configuración centralizada
"""
import cv2 as cv
import imutils
import logging
from config import Config
from utils import FaceDetectionUtils, CameraUtils, ImageUtils, FileUtils

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceCapture:
    def __init__(self, person_name):
        self.person_name = person_name
        self.face_detector = None
        self.camera = None
        self.person_path = None
        self.image_count = 0
        
    def initialize(self):
        """Inicializar todos los componentes necesarios"""
        try:
            # Asegurar que existan los directorios necesarios
            Config.ensure_directories()
            
            # Crear directorio para la persona
            self.person_path = FileUtils.ensure_person_directory(self.person_name)
            
            # Obtener el siguiente ID de imagen
            self.image_count = FileUtils.get_next_image_id(self.person_path)
            
            # Inicializar detector de rostros
            self.face_detector = FaceDetectionUtils()
            
            # Inicializar cámara
            self.camera = CameraUtils.initialize_camera()
            
            logger.info(f"Sistema inicializado para capturar imágenes de: {self.person_name}")
            logger.info(f"Comenzando desde imagen ID: {self.image_count}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error en inicialización: {e}")
            self.cleanup()
            return False
    
    def capture_training_images(self):
        """Capturar imágenes de entrenamiento"""
        if not self.camera or not self.face_detector:
            logger.error("Sistema no inicializado correctamente")
            return False
        
        logger.info(f"Iniciando captura de imágenes. Objetivo: {Config.MAX_TRAINING_IMAGES} imágenes")
        logger.info("Presiona 'q' para salir antes de completar la captura")
        
        try:
            while self.image_count < Config.MAX_TRAINING_IMAGES:
                # Leer frame de la cámara
                ret, frame = self.camera.read()
                if not ret:
                    logger.error("No se pudo leer frame de la cámara")
                    break
                
                # Redimensionar frame
                frame = imutils.resize(frame, width=Config.CAPTURE_WIDTH)
                
                # Convertir a escala de grises
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                frame_copy = frame.copy()
                
                # Detectar rostros
                faces = self.face_detector.detect_faces(gray)
                
                # Procesar cada rostro detectado
                for (x, y, w, h) in faces:
                    # Dibujar rectángulo alrededor del rostro
                    cv.rectangle(frame, (x, y), (x + w, y + h), Config.COLOR_GREEN, 2)
                    
                    # Extraer región del rostro
                    face_roi = gray[y:y + h, x:x + w]
                    
                    # Preprocesar rostro
                    processed_face = ImageUtils.preprocess_face(face_roi)
                    
                    # Guardar imagen
                    filename = f"imagen_{self.image_count}.jpg"
                    filepath = f"{self.person_path}/{filename}"
                    
                    success = cv.imwrite(filepath, processed_face)
                    if success:
                        self.image_count += 1
                        logger.info(f"Imagen guardada: {filename} ({self.image_count}/{Config.MAX_TRAINING_IMAGES})")
                    else:
                        logger.error(f"Error al guardar imagen: {filename}")
                
                # Mostrar información en pantalla
                info_text = f"Persona: {self.person_name} | Imagenes: {self.image_count}/{Config.MAX_TRAINING_IMAGES}"
                cv.putText(frame, info_text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, Config.COLOR_BLUE, 2)
                cv.putText(frame, "Presiona 'q' para salir", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, Config.COLOR_BLUE, 1)
                
                # Mostrar frame
                cv.imshow("Captura de Rostros - Entrenamiento", frame)
                
                # Verificar tecla presionada
                key = cv.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Captura interrumpida por el usuario")
                    break
            
            logger.info(f"Captura completada. Total de imágenes: {self.image_count}")
            return True
            
        except Exception as e:
            logger.error(f"Error durante la captura: {e}")
            return False
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Limpiar recursos"""
        if self.camera:
            self.camera.release()
            logger.info("Cámara liberada")
        
        cv.destroyAllWindows()
        logger.info("Ventanas cerradas")

def main():
    """Función principal"""
    # Solicitar nombre de la persona
    person_name = input("Ingrese el nombre de la persona para el entrenamiento: ").strip()
    
    if not person_name:
        print("Error: Debe ingresar un nombre válido")
        return
    
    # Crear instancia del capturador
    face_capture = FaceCapture(person_name)
    
    # Inicializar sistema
    if not face_capture.initialize():
        print("Error: No se pudo inicializar el sistema")
        return
    
    # Capturar imágenes
    success = face_capture.capture_training_images()
    
    if success:
        print(f"\n¡Captura completada exitosamente para {person_name}!")
        print(f"Total de imágenes capturadas: {face_capture.image_count}")
        print("Ahora puede proceder con el entrenamiento del modelo.")
    else:
        print("\nError durante la captura de imágenes.")

if __name__ == "__main__":
    main()
