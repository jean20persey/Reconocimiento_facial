"""
Detector de rostros avanzado con múltiples algoritmos y optimizaciones
"""
import cv2 as cv
import numpy as np
import logging
from config import Config

logger = logging.getLogger(__name__)

class AdvancedFaceDetector:
    def __init__(self):
        self.haar_cascade = None
        self.lbp_cascade = None
        self.dnn_net = None
        self.detection_method = 'haar'  # 'haar', 'lbp', 'dnn', 'ensemble'
        self.confidence_threshold = 0.5
        self.load_detectors()
    
    def load_detectors(self):
        """Cargar todos los detectores disponibles"""
        try:
            # Cargar Haar Cascade
            self.haar_cascade = cv.CascadeClassifier(Config.HAARCASCADE_PATH)
            if not self.haar_cascade.empty():
                logger.info("Haar Cascade cargado exitosamente")
            
            # Intentar cargar LBP Cascade (si está disponible)
            try:
                lbp_path = Config.HAARCASCADE_PATH.replace('haarcascade_frontalface_default.xml', 
                                                          'lbpcascade_frontalface_improved.xml')
                self.lbp_cascade = cv.CascadeClassifier(lbp_path)
                if not self.lbp_cascade.empty():
                    logger.info("LBP Cascade cargado exitosamente")
            except:
                logger.info("LBP Cascade no disponible")
            
            # Intentar cargar DNN (si está disponible)
            try:
                # Nota: Esto requeriría descargar modelos DNN específicos
                # Por ahora, dejamos esta funcionalidad preparada para futuras implementaciones
                logger.info("DNN no configurado (requiere modelos adicionales)")
            except:
                logger.info("DNN no disponible")
                
        except Exception as e:
            logger.error(f"Error cargando detectores: {e}")
    
    def detect_with_haar(self, gray_image):
        """Detección usando Haar Cascade"""
        if self.haar_cascade is None or self.haar_cascade.empty():
            return []
        
        faces = self.haar_cascade.detectMultiScale(
            gray_image,
            scaleFactor=Config.SCALE_FACTOR,
            minNeighbors=Config.MIN_NEIGHBORS,
            minSize=(30, 30),
            flags=cv.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def detect_with_lbp(self, gray_image):
        """Detección usando LBP Cascade (más rápido pero menos preciso)"""
        if self.lbp_cascade is None or self.lbp_cascade.empty():
            return []
        
        faces = self.lbp_cascade.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(30, 30)
        )
        return faces
    
    def detect_with_ensemble(self, gray_image):
        """Detección usando múltiples algoritmos y combinando resultados"""
        all_faces = []
        
        # Detectar con Haar
        haar_faces = self.detect_with_haar(gray_image)
        if len(haar_faces) > 0:
            all_faces.extend([(face, 'haar', 0.8) for face in haar_faces])
        
        # Detectar con LBP si está disponible
        if self.lbp_cascade and not self.lbp_cascade.empty():
            lbp_faces = self.detect_with_lbp(gray_image)
            if len(lbp_faces) > 0:
                all_faces.extend([(face, 'lbp', 0.6) for face in lbp_faces])
        
        # Combinar y filtrar detecciones superpuestas
        if not all_faces:
            return []
        
        # Aplicar Non-Maximum Suppression para eliminar detecciones duplicadas
        faces_only = [face[0] for face in all_faces]
        weights = [face[2] for face in all_faces]
        
        # Convertir a formato requerido por NMS
        boxes = []
        confidences = []
        
        for i, (x, y, w, h) in enumerate(faces_only):
            boxes.append([x, y, x + w, y + h])
            confidences.append(weights[i])
        
        if boxes:
            # Aplicar NMS
            indices = cv.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
            
            if len(indices) > 0:
                final_faces = []
                for i in indices.flatten():
                    x1, y1, x2, y2 = boxes[i]
                    final_faces.append((x1, y1, x2 - x1, y2 - y1))
                return np.array(final_faces)
        
        return np.array(faces_only)
    
    def enhance_detection(self, gray_image):
        """Mejorar la imagen antes de la detección"""
        # Ecualización del histograma
        enhanced = cv.equalizeHist(gray_image)
        
        # Reducción de ruido
        enhanced = cv.bilateralFilter(enhanced, 9, 75, 75)
        
        return enhanced
    
    def detect_faces(self, gray_image, enhance=True):
        """Detectar rostros usando el método seleccionado"""
        if enhance:
            processed_image = self.enhance_detection(gray_image)
        else:
            processed_image = gray_image
        
        if self.detection_method == 'haar':
            return self.detect_with_haar(processed_image)
        elif self.detection_method == 'lbp':
            return self.detect_with_lbp(processed_image)
        elif self.detection_method == 'ensemble':
            return self.detect_with_ensemble(processed_image)
        else:
            # Fallback a Haar
            return self.detect_with_haar(processed_image)
    
    def set_detection_method(self, method):
        """Cambiar método de detección"""
        valid_methods = ['haar', 'lbp', 'ensemble']
        if method in valid_methods:
            self.detection_method = method
            logger.info(f"Método de detección cambiado a: {method}")
        else:
            logger.warning(f"Método inválido: {method}. Métodos válidos: {valid_methods}")
    
    def get_detection_info(self):
        """Obtener información sobre detectores disponibles"""
        info = {
            'haar_available': self.haar_cascade is not None and not self.haar_cascade.empty(),
            'lbp_available': self.lbp_cascade is not None and not self.lbp_cascade.empty(),
            'dnn_available': self.dnn_net is not None,
            'current_method': self.detection_method
        }
        return info
