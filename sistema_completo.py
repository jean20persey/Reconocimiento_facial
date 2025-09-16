"""
Sistema completo de reconocimiento facial con interfaz unificada
Integra todos los módulos mejorados en una sola aplicación
"""
import cv2 as cv
import os
import sys
import logging
from config import Config
from detector_avanzado import AdvancedFaceDetector
from metricas_rendimiento import PerformanceMetrics, SystemMonitor
from utils import CameraUtils, ImageUtils
import imutils

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceRecognitionSystem:
    def __init__(self):
        self.recognizer = None
        self.face_detector = None
        self.camera = None
        self.label_names = []
        self.confidence_threshold = Config.CONFIDENCE_THRESHOLD
        self.metrics = PerformanceMetrics()
        self.system_monitor = SystemMonitor()
        self.show_metrics = False
        
    def initialize(self):
        """Inicializar sistema completo"""
        try:
            Config.ensure_directories()
            
            # Cargar modelo
            if not self._load_model():
                return False
            
            # Cargar nombres
            if not self._load_label_names():
                return False
            
            # Inicializar detector avanzado
            self.face_detector = AdvancedFaceDetector()
            
            # Inicializar cámara
            self.camera = CameraUtils.initialize_camera()
            
            logger.info("Sistema completo inicializado")
            return True
            
        except Exception as e:
            logger.error(f"Error en inicialización: {e}")
            return False
    
    def _load_model(self):
        """Cargar modelo de reconocimiento"""
        try:
            model_path = Config.get_model_path()
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
            
            self.recognizer = cv.face.EigenFaceRecognizer_create()
            self.recognizer.read(model_path)
            logger.info("Modelo cargado exitosamente")
            return True
        except Exception as e:
            logger.error(f"Error cargando modelo: {e}")
            return False
    
    def _load_label_names(self):
        """Cargar nombres de etiquetas"""
        try:
            labels_path = os.path.join(Config.MODELS_PATH, 'label_names.txt')
            if os.path.exists(labels_path):
                with open(labels_path, 'r', encoding='utf-8') as f:
                    self.label_names = [line.strip() for line in f.readlines()]
            else:
                self.label_names = [f"Persona_{i}" for i in range(10)]
            return True
        except Exception as e:
            logger.error(f"Error cargando nombres: {e}")
            return False
    
    def process_frame(self, frame):
        """Procesar un frame completo"""
        # Timing para detección
        detection_start = self.metrics.start_frame_timing()
        
        # Convertir a escala de grises
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        
        # Detectar rostros
        faces = self.face_detector.detect_faces(gray)
        detection_time = self.metrics.end_frame_timing(detection_start) - detection_start
        
        # Registrar detección
        self.metrics.record_detection(faces, detection_time)
        
        # Timing para reconocimiento
        recognition_start = self.metrics.start_frame_timing()
        
        results = []
        for (x, y, w, h) in faces:
            # Extraer y preprocesar rostro
            face_roi = gray[y:y + h, x:x + w]
            processed_face = ImageUtils.preprocess_face(face_roi)
            
            # Reconocer
            label_id, confidence = self.recognizer.predict(processed_face)
            
            # Determinar resultado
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
        
        recognition_time = self.metrics.end_frame_timing(recognition_start) - recognition_start
        
        # Registrar reconocimiento
        self.metrics.record_recognition(results, recognition_time)
        
        return results
    
    def draw_interface(self, frame, results):
        """Dibujar interfaz completa"""
        # Dibujar resultados de reconocimiento
        for result in results:
            x, y, w, h = result['bbox']
            name = result['name']
            confidence = result['confidence']
            recognized = result['recognized']
            
            color = Config.COLOR_GREEN if recognized else Config.COLOR_RED
            
            # Rectángulo y texto
            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv.putText(frame, name, (x, y - 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv.putText(frame, f"Conf: {confidence:.0f}", (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Panel de información
        self._draw_info_panel(frame)
        
        # Métricas si están habilitadas
        if self.show_metrics:
            self._draw_metrics_panel(frame)
        
        return frame
    
    def _draw_info_panel(self, frame):
        """Dibujar panel de información"""
        h, w = frame.shape[:2]
        
        # Fondo semi-transparente
        overlay = frame.copy()
        cv.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Información del sistema
        info_lines = [
            f"Umbral: {self.confidence_threshold}",
            f"Detector: {self.face_detector.detection_method}",
            f"FPS: {self.metrics.get_fps():.1f}",
            f"Rostros: {len(self.metrics.detection_history)}"
        ]
        
        for i, line in enumerate(info_lines):
            y = 30 + i * 20
            cv.putText(frame, line, (15, y), cv.FONT_HERSHEY_SIMPLEX, 0.5, Config.COLOR_GREEN, 1)
    
    def _draw_metrics_panel(self, frame):
        """Dibujar panel de métricas detalladas"""
        h, w = frame.shape[:2]
        
        # Panel en la esquina superior derecha
        overlay = frame.copy()
        cv.rectangle(overlay, (w-300, 10), (w-10, 200), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Obtener estadísticas
        system_stats = self.metrics.get_system_stats()
        detection_stats = self.metrics.get_detection_stats()
        
        metrics_lines = [
            f"Frames: {system_stats['total_frames']}",
            f"FPS Avg: {system_stats['average_fps']:.1f}",
            f"Detecciones: {system_stats['total_detections']}",
            f"Reconocimientos: {system_stats['successful_recognitions']}"
        ]
        
        if detection_stats:
            metrics_lines.append(f"Det Time: {detection_stats['avg_detection_time']*1000:.1f}ms")
        
        for i, line in enumerate(metrics_lines):
            y = 30 + i * 20
            cv.putText(frame, line, (w-295, y), cv.FONT_HERSHEY_SIMPLEX, 0.4, Config.COLOR_BLUE, 1)
    
    def run(self):
        """Ejecutar sistema principal"""
        if not self.camera or not self.recognizer:
            logger.error("Sistema no inicializado")
            return False
        
        logger.info("=== SISTEMA DE RECONOCIMIENTO FACIAL ASPERSAX ===")
        logger.info("Controles:")
        logger.info("  'q' - Salir")
        logger.info("  '+/-' - Ajustar umbral de confianza")
        logger.info("  'h/l/e' - Cambiar detector (Haar/LBP/Ensemble)")
        logger.info("  'm' - Toggle métricas")
        logger.info("  's' - Guardar reporte")
        logger.info("  'r' - Reset métricas")
        
        try:
            while True:
                # Leer frame
                ret, frame = self.camera.read()
                if not ret:
                    logger.error("Error leyendo cámara")
                    break
                
                # Redimensionar
                frame = imutils.resize(frame, width=Config.CAPTURE_WIDTH)
                
                # Procesar frame
                results = self.process_frame(frame)
                
                # Dibujar interfaz
                frame = self.draw_interface(frame, results)
                
                # Mostrar
                cv.imshow("ASPERSAX - Reconocimiento Facial Avanzado", frame)
                
                # Manejar controles
                key = cv.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('+') or key == ord('='):
                    self.confidence_threshold = min(15000, self.confidence_threshold + 500)
                    logger.info(f"Umbral: {self.confidence_threshold}")
                elif key == ord('-'):
                    self.confidence_threshold = max(1000, self.confidence_threshold - 500)
                    logger.info(f"Umbral: {self.confidence_threshold}")
                elif key == ord('h'):
                    self.face_detector.set_detection_method('haar')
                elif key == ord('l'):
                    self.face_detector.set_detection_method('lbp')
                elif key == ord('e'):
                    self.face_detector.set_detection_method('ensemble')
                elif key == ord('m'):
                    self.show_metrics = not self.show_metrics
                    logger.info(f"Métricas: {'ON' if self.show_metrics else 'OFF'}")
                elif key == ord('s'):
                    report_path = self.metrics.save_report()
                    if report_path:
                        logger.info(f"Reporte guardado: {report_path}")
                elif key == ord('r'):
                    self.metrics.reset_metrics()
                    logger.info("Métricas reiniciadas")
            
            return True
            
        except Exception as e:
            logger.error(f"Error durante ejecución: {e}")
            return False
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Limpiar recursos"""
        if self.camera:
            self.camera.release()
        cv.destroyAllWindows()
        
        # Mostrar reporte final
        self.metrics.print_live_stats()

def main():
    """Función principal"""
    # Verificar modelo
    if not os.path.exists(Config.get_model_path()):
        print("Error: Modelo no encontrado. Ejecute primero el entrenamiento.")
        return
    
    # Crear y ejecutar sistema
    system = FaceRecognitionSystem()
    
    if not system.initialize():
        print("Error: No se pudo inicializar el sistema")
        return
    
    print("Sistema inicializado correctamente")
    print(f"Personas registradas: {', '.join(system.label_names)}")
    
    success = system.run()
    
    if success:
        print("Sistema ejecutado exitosamente")
    else:
        print("Error durante la ejecución")

if __name__ == "__main__":
    main()
