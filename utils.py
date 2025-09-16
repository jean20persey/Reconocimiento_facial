"""
Utilidades y funciones auxiliares para el sistema de reconocimiento facial
"""
import cv2 as cv
import os
import logging
from config import Config

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceDetectionUtils:
    def __init__(self):
        self.face_cascade = None
        self.load_cascade()
    
    def load_cascade(self):
        """Cargar el clasificador Haar Cascade"""
        try:
            Config.validate_paths()
            self.face_cascade = cv.CascadeClassifier(Config.HAARCASCADE_PATH)
            if self.face_cascade.empty():
                raise ValueError("No se pudo cargar el clasificador Haar Cascade")
            logger.info("Clasificador Haar Cascade cargado exitosamente")
        except Exception as e:
            logger.error(f"Error al cargar Haar Cascade: {e}")
            raise
    
    def detect_faces(self, gray_image):
        """Detectar rostros en una imagen en escala de grises"""
        if self.face_cascade is None:
            raise ValueError("Clasificador no inicializado")
        
        faces = self.face_cascade.detectMultiScale(
            gray_image, 
            scaleFactor=Config.SCALE_FACTOR,
            minNeighbors=Config.MIN_NEIGHBORS
        )
        return faces

class CameraUtils:
    @staticmethod
    def initialize_camera():
        """Inicializar la cámara con manejo de errores"""
        camera = None
        
        # Intentar con la cámara principal
        try:
            camera = cv.VideoCapture(Config.CAMERA_INDEX)
            if not camera.isOpened():
                raise ValueError(f"No se pudo abrir la cámara {Config.CAMERA_INDEX}")
            
            # Verificar si la cámara funciona leyendo un frame
            ret, _ = camera.read()
            if not ret:
                camera.release()
                raise ValueError(f"La cámara {Config.CAMERA_INDEX} no produce frames")
            
            logger.info(f"Cámara {Config.CAMERA_INDEX} inicializada correctamente")
            return camera
            
        except Exception as e:
            logger.warning(f"Error con cámara principal: {e}")
            
            # Intentar con cámara de respaldo
            try:
                if camera:
                    camera.release()
                camera = cv.VideoCapture(Config.BACKUP_CAMERA_INDEX)
                if not camera.isOpened():
                    raise ValueError(f"No se pudo abrir la cámara de respaldo {Config.BACKUP_CAMERA_INDEX}")
                
                ret, _ = camera.read()
                if not ret:
                    camera.release()
                    raise ValueError(f"La cámara de respaldo {Config.BACKUP_CAMERA_INDEX} no produce frames")
                
                logger.info(f"Cámara de respaldo {Config.BACKUP_CAMERA_INDEX} inicializada")
                return camera
                
            except Exception as backup_error:
                logger.error(f"Error con cámara de respaldo: {backup_error}")
                if camera:
                    camera.release()
                raise ValueError("No se pudo inicializar ninguna cámara")

class ImageUtils:
    @staticmethod
    def preprocess_face(face_roi):
        """Preprocesar región de rostro para mejorar el reconocimiento"""
        # Redimensionar
        face_resized = cv.resize(face_roi, Config.FACE_SIZE, interpolation=cv.INTER_CUBIC)
        
        # Normalización del histograma para mejorar el contraste
        face_normalized = cv.equalizeHist(face_resized)
        
        # Aplicar filtro Gaussiano para reducir ruido
        face_filtered = cv.GaussianBlur(face_normalized, (3, 3), 0)
        
        return face_filtered
    
    @staticmethod
    def draw_face_rectangle(image, x, y, w, h, label="", confidence=None, color=None):
        """Dibujar rectángulo y etiqueta en el rostro detectado"""
        if color is None:
            color = Config.COLOR_GREEN if confidence and confidence < Config.CONFIDENCE_THRESHOLD else Config.COLOR_RED
        
        # Dibujar rectángulo
        cv.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        # Agregar etiqueta si se proporciona
        if label:
            cv.putText(image, label, (x, y - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Agregar confianza si se proporciona
        if confidence is not None:
            confidence_text = f"Conf: {confidence:.0f}"
            cv.putText(image, confidence_text, (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

class FileUtils:
    @staticmethod
    def ensure_person_directory(person_name):
        """Crear directorio para una persona específica"""
        person_path = os.path.join(Config.DATA_PATH, person_name)
        if not os.path.exists(person_path):
            os.makedirs(person_path)
            logger.info(f"Directorio creado para {person_name}: {person_path}")
        return person_path
    
    @staticmethod
    def get_next_image_id(person_path):
        """Obtener el siguiente ID de imagen para una persona"""
        existing_files = [f for f in os.listdir(person_path) if f.endswith('.jpg')]
        if not existing_files:
            return 0
        
        # Extraer números de los nombres de archivo
        ids = []
        for filename in existing_files:
            try:
                # Asumir formato: imagen_X.jpg
                id_str = filename.split('_')[1].split('.')[0]
                ids.append(int(id_str))
            except (IndexError, ValueError):
                continue
        
        return max(ids) + 1 if ids else 0
