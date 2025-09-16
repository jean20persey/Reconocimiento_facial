"""
Configuración centralizada para el sistema de reconocimiento facial
"""
import os

class Config:
    # Rutas base del proyecto
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_PATH))
    
    # Rutas de datos y modelos
    DATA_PATH = os.path.join(BASE_PATH, 'Data')
    MODELS_PATH = os.path.join(BASE_PATH, 'models')
    HAARCASCADE_PATH = os.path.join(PROJECT_ROOT, 'entrenamientos opencv ruidos', 'opencv-master', 'data', 'haarcascades', 'haarcascade_frontalface_default.xml')
    
    # Configuración de captura
    CAMERA_INDEX = 1
    BACKUP_CAMERA_INDEX = 0  # Cámara de respaldo
    CAPTURE_WIDTH = 640
    FACE_SIZE = (160, 160)
    MAX_TRAINING_IMAGES = 350
    
    # Configuración de reconocimiento
    CONFIDENCE_THRESHOLD = 8000
    SCALE_FACTOR = 1.3
    MIN_NEIGHBORS = 5
    
    # Configuración de entrenamiento
    MODEL_FILE = 'EntrenamientoEigenFaceRecognizer.xml'
    
    # Colores para la interfaz (BGR)
    COLOR_GREEN = (0, 255, 0)
    COLOR_BLUE = (255, 0, 0)
    COLOR_RED = (0, 0, 255)
    
    @classmethod
    def ensure_directories(cls):
        """Crear directorios necesarios si no existen"""
        directories = [cls.DATA_PATH, cls.MODELS_PATH]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"Directorio creado: {directory}")
    
    @classmethod
    def get_model_path(cls):
        """Obtener la ruta completa del archivo del modelo"""
        return os.path.join(cls.MODELS_PATH, cls.MODEL_FILE)
    
    @classmethod
    def validate_paths(cls):
        """Validar que las rutas críticas existan"""
        if not os.path.exists(cls.HAARCASCADE_PATH):
            raise FileNotFoundError(f"Archivo Haar Cascade no encontrado: {cls.HAARCASCADE_PATH}")
        return True
