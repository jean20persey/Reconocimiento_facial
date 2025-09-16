"""
Módulo mejorado para reconocimiento facial en tiempo real
Versión mejorada de capasalidarecfacial.py con mejor manejo de errores y configuración centralizada
"""
import cv2 as cv
import os
import imutils
import logging
import numpy as np
from config import Config
from utils import FaceDetectionUtils, CameraUtils, ImageUtils

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceRecognizer:
    def __init__(self):
        self.recognizer = None
        self.face_detector = None
        self.camera = None
        self.label_names = []
        self.confidence_threshold = Config.CONFIDENCE_THRESHOLD
        
    def initialize(self):
        """Inicializar todos los componentes del sistema"""
        try:
            # Cargar modelo entrenado
            if not self.load_model():
                return False
            
            # Cargar nombres de etiquetas
            if not self.load_label_names():
                return False
            
            # Inicializar detector de rostros
            self.face_detector = FaceDetectionUtils()
            
            # Inicializar cámara
            self.camera = CameraUtils.initialize_camera()
            
            logger.info("Sistema de reconocimiento inicializado correctamente")
            return True
            
        except Exception as e:
            logger.error(f"Error en inicialización: {e}")
            self.cleanup()
            return False
    
    def load_model(self):
        """Cargar modelo de reconocimiento entrenado"""
        try:
            model_path = Config.get_model_path()
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
            
            self.recognizer = cv.face.EigenFaceRecognizer_create()
            self.recognizer.read(model_path)
            
            logger.info(f"Modelo cargado desde: {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error cargando modelo: {e}")
            return False
    
    def load_label_names(self):
        """Cargar nombres de las etiquetas"""
        try:
            labels_path = os.path.join(Config.MODELS_PATH, 'label_names.txt')
            
            if os.path.exists(labels_path):
                with open(labels_path, 'r', encoding='utf-8') as f:
                    self.label_names = [line.strip() for line in f.readlines()]
                logger.info(f"Nombres de etiquetas cargados: {self.label_names}")
            else:
                # Fallback: usar nombres genéricos basados en IDs
                logger.warning("Archivo de nombres no encontrado, usando IDs genéricos")
                self.label_names = [f"Persona_{i}" for i in range(10)]  # Asumir máximo 10 personas
            
            return True
            
        except Exception as e:
            logger.error(f"Error cargando nombres de etiquetas: {e}")
            return False
    
    def set_confidence_threshold(self, threshold):
        """Ajustar umbral de confianza dinámicamente"""
        self.confidence_threshold = threshold
        logger.info(f"Umbral de confianza ajustado a: {threshold}")
    
    def recognize_faces(self, frame):
        """Reconocer rostros en un frame"""
        # Convertir a escala de grises
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        
        # Detectar rostros
        faces = self.face_detector.detect_faces(gray)
        
        results = []
        
        # Procesar cada rostro detectado
        for (x, y, w, h) in faces:
            # Extraer región del rostro
            face_roi = gray[y:y + h, x:x + w]
            
            # Preprocesar rostro
            processed_face = ImageUtils.preprocess_face(face_roi)
            
            # Realizar predicción
            label_id, confidence = self.recognizer.predict(processed_face)
            
            # Determinar si el rostro es reconocido
            if confidence < self.confidence_threshold and label_id < len(self.label_names):
                person_name = self.label_names[label_id]
                is_recognized = True
            else:
                person_name = "Desconocido"
                is_recognized = False
            
            results.append({
                'bbox': (x, y, w, h),
                'name': person_name,
                'confidence': confidence,
                'recognized': is_recognized,
                'label_id': label_id
            })
        
        return results
    
    def draw_results(self, frame, results):
        """Dibujar resultados del reconocimiento en el frame"""
        for result in results:
            x, y, w, h = result['bbox']
            name = result['name']
            confidence = result['confidence']
            recognized = result['recognized']
            
            # Elegir color basado en si fue reconocido
            color = Config.COLOR_GREEN if recognized else Config.COLOR_RED
            
            # Dibujar rectángulo
            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Dibujar nombre
            cv.putText(frame, name, (x, y - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Dibujar confianza
            confidence_text = f"Conf: {confidence:.0f}"
            cv.putText(frame, confidence_text, (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
    
    def run_recognition(self):
        """Ejecutar reconocimiento facial en tiempo real"""
        if not self.camera or not self.recognizer or not self.face_detector:
            logger.error("Sistema no inicializado correctamente")
            return False
        
        logger.info("Iniciando reconocimiento facial en tiempo real")
        logger.info("Controles:")
        logger.info("  'q' - Salir")
        logger.info("  '+' - Aumentar umbral de confianza")
        logger.info("  '-' - Disminuir umbral de confianza")
        logger.info("  'r' - Restablecer umbral por defecto")
        
        frame_count = 0
        
        try:
            while True:
                # Leer frame de la cámara
                ret, frame = self.camera.read()
                if not ret:
                    logger.error("No se pudo leer frame de la cámara")
                    break
                
                # Redimensionar frame
                frame = imutils.resize(frame, width=Config.CAPTURE_WIDTH)
                
                # Reconocer rostros
                results = self.recognize_faces(frame)
                
                # Dibujar resultados
                frame = self.draw_results(frame, results)
                
                # Agregar información del sistema
                info_y = 30
                cv.putText(frame, f"Umbral: {self.confidence_threshold}", (10, info_y), 
                          cv.FONT_HERSHEY_SIMPLEX, 0.6, Config.COLOR_BLUE, 2)
                
                cv.putText(frame, f"Rostros: {len(results)}", (10, info_y + 25), 
                          cv.FONT_HERSHEY_SIMPLEX, 0.6, Config.COLOR_BLUE, 2)
                
                cv.putText(frame, "q:Salir +/-:Umbral r:Reset", (10, frame.shape[0] - 10), 
                          cv.FONT_HERSHEY_SIMPLEX, 0.5, Config.COLOR_BLUE, 1)
                
                # Mostrar frame
                cv.imshow("Reconocimiento Facial - ASPERSAX", frame)
                
                # Manejar teclas
                key = cv.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    logger.info("Saliendo del reconocimiento...")
                    break
                elif key == ord('+') or key == ord('='):
                    self.set_confidence_threshold(self.confidence_threshold + 500)
                elif key == ord('-'):
                    self.set_confidence_threshold(max(1000, self.confidence_threshold - 500))
                elif key == ord('r'):
                    self.set_confidence_threshold(Config.CONFIDENCE_THRESHOLD)
                
                frame_count += 1
                
                # Log cada 100 frames
                if frame_count % 100 == 0:
                    logger.info(f"Frames procesados: {frame_count}")
            
            logger.info(f"Reconocimiento completado. Total de frames: {frame_count}")
            return True
            
        except Exception as e:
            logger.error(f"Error durante el reconocimiento: {e}")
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
    logger.info("=== SISTEMA DE RECONOCIMIENTO FACIAL ASPERSAX ===")
    
    # Verificar que existe el modelo entrenado
    model_path = Config.get_model_path()
    if not os.path.exists(model_path):
        print(f"Error: No se encontró el modelo entrenado en: {model_path}")
        print("Por favor, ejecute primero el entrenamiento del modelo.")
        return
    
    # Crear instancia del reconocedor
    recognizer = FaceRecognizer()
    
    # Inicializar sistema
    if not recognizer.initialize():
        print("Error: No se pudo inicializar el sistema de reconocimiento")
        return
    
    print(f"\nSistema inicializado correctamente")
    print(f"Personas registradas: {', '.join(recognizer.label_names)}")
    print(f"Umbral de confianza: {recognizer.confidence_threshold}")
    
    # Ejecutar reconocimiento
    success = recognizer.run_recognition()
    
    if success:
        print("\nReconocimiento facial completado exitosamente")
    else:
        print("\nError durante el reconocimiento facial")

if __name__ == "__main__":
    main()
