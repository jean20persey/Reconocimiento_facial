"""
Sistema de métricas y evaluación de rendimiento para reconocimiento facial
"""
import time
import cv2 as cv
import numpy as np
import logging
from collections import defaultdict, deque
import json
import os
from config import Config

logger = logging.getLogger(__name__)

class PerformanceMetrics:
    def __init__(self):
        self.reset_metrics()
        self.frame_times = deque(maxlen=100)  # Últimos 100 frames
        self.detection_history = deque(maxlen=1000)  # Últimas 1000 detecciones
        
    def reset_metrics(self):
        """Reiniciar todas las métricas"""
        self.start_time = time.time()
        self.frame_count = 0
        self.detection_count = 0
        self.recognition_count = 0
        self.false_positives = 0
        self.processing_times = {
            'detection': [],
            'recognition': [],
            'total': []
        }
        self.confidence_scores = []
        self.face_sizes = []
        
    def start_frame_timing(self):
        """Iniciar medición de tiempo para un frame"""
        return time.time()
    
    def end_frame_timing(self, start_time):
        """Finalizar medición de tiempo para un frame"""
        frame_time = time.time() - start_time
        self.frame_times.append(frame_time)
        self.frame_count += 1
        return frame_time
    
    def record_detection(self, faces_detected, detection_time):
        """Registrar detección de rostros"""
        self.detection_count += len(faces_detected)
        self.processing_times['detection'].append(detection_time)
        
        # Registrar tamaños de rostros
        for (x, y, w, h) in faces_detected:
            face_area = w * h
            self.face_sizes.append(face_area)
    
    def record_recognition(self, recognition_results, recognition_time):
        """Registrar resultados de reconocimiento"""
        self.processing_times['recognition'].append(recognition_time)
        
        for result in recognition_results:
            if result['recognized']:
                self.recognition_count += 1
                self.confidence_scores.append(result['confidence'])
            else:
                self.false_positives += 1
            
            # Guardar en historial
            self.detection_history.append({
                'timestamp': time.time(),
                'name': result['name'],
                'confidence': result['confidence'],
                'recognized': result['recognized']
            })
    
    def get_fps(self):
        """Calcular FPS actual"""
        if len(self.frame_times) < 2:
            return 0
        
        recent_times = list(self.frame_times)[-10:]  # Últimos 10 frames
        avg_time = sum(recent_times) / len(recent_times)
        return 1.0 / avg_time if avg_time > 0 else 0
    
    def get_average_fps(self):
        """Calcular FPS promedio desde el inicio"""
        elapsed_time = time.time() - self.start_time
        return self.frame_count / elapsed_time if elapsed_time > 0 else 0
    
    def get_detection_stats(self):
        """Obtener estadísticas de detección"""
        if not self.processing_times['detection']:
            return {}
        
        detection_times = self.processing_times['detection']
        return {
            'avg_detection_time': np.mean(detection_times),
            'min_detection_time': np.min(detection_times),
            'max_detection_time': np.max(detection_times),
            'total_detections': self.detection_count,
            'detections_per_frame': self.detection_count / max(1, self.frame_count)
        }
    
    def get_recognition_stats(self):
        """Obtener estadísticas de reconocimiento"""
        if not self.confidence_scores:
            return {}
        
        recognition_times = self.processing_times['recognition']
        return {
            'avg_recognition_time': np.mean(recognition_times) if recognition_times else 0,
            'recognition_accuracy': self.recognition_count / max(1, self.detection_count),
            'avg_confidence': np.mean(self.confidence_scores),
            'min_confidence': np.min(self.confidence_scores),
            'max_confidence': np.max(self.confidence_scores),
            'false_positive_rate': self.false_positives / max(1, self.detection_count)
        }
    
    def get_system_stats(self):
        """Obtener estadísticas generales del sistema"""
        elapsed_time = time.time() - self.start_time
        
        return {
            'runtime_seconds': elapsed_time,
            'total_frames': self.frame_count,
            'current_fps': self.get_fps(),
            'average_fps': self.get_average_fps(),
            'total_detections': self.detection_count,
            'successful_recognitions': self.recognition_count,
            'false_positives': self.false_positives
        }
    
    def get_face_size_stats(self):
        """Obtener estadísticas de tamaños de rostros"""
        if not self.face_sizes:
            return {}
        
        return {
            'avg_face_size': np.mean(self.face_sizes),
            'min_face_size': np.min(self.face_sizes),
            'max_face_size': np.max(self.face_sizes),
            'face_size_std': np.std(self.face_sizes)
        }
    
    def get_comprehensive_report(self):
        """Generar reporte completo de rendimiento"""
        return {
            'system': self.get_system_stats(),
            'detection': self.get_detection_stats(),
            'recognition': self.get_recognition_stats(),
            'face_sizes': self.get_face_size_stats(),
            'timestamp': time.time()
        }
    
    def save_report(self, filepath=None):
        """Guardar reporte en archivo JSON"""
        if filepath is None:
            timestamp = int(time.time())
            filepath = os.path.join(Config.MODELS_PATH, f'performance_report_{timestamp}.json')
        
        report = self.get_comprehensive_report()
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            logger.info(f"Reporte guardado en: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Error guardando reporte: {e}")
            return None
    
    def print_live_stats(self):
        """Imprimir estadísticas en tiempo real"""
        system_stats = self.get_system_stats()
        detection_stats = self.get_detection_stats()
        recognition_stats = self.get_recognition_stats()
        
        print(f"\n=== ESTADÍSTICAS EN TIEMPO REAL ===")
        print(f"FPS Actual: {system_stats['current_fps']:.1f}")
        print(f"FPS Promedio: {system_stats['average_fps']:.1f}")
        print(f"Frames Procesados: {system_stats['total_frames']}")
        print(f"Detecciones: {system_stats['total_detections']}")
        print(f"Reconocimientos Exitosos: {system_stats['successful_recognitions']}")
        
        if detection_stats:
            print(f"Tiempo Promedio Detección: {detection_stats['avg_detection_time']*1000:.1f}ms")
        
        if recognition_stats:
            print(f"Precisión Reconocimiento: {recognition_stats['recognition_accuracy']*100:.1f}%")
            print(f"Confianza Promedio: {recognition_stats['avg_confidence']:.0f}")

class SystemMonitor:
    def __init__(self):
        self.cpu_usage = []
        self.memory_usage = []
        self.gpu_usage = []
        
    def get_system_resources(self):
        """Obtener uso de recursos del sistema (requiere psutil)"""
        try:
            import psutil
            
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            
            self.cpu_usage.append(cpu_percent)
            self.memory_usage.append(memory.percent)
            
            return {
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_available_gb': memory.available / (1024**3)
            }
        except ImportError:
            logger.warning("psutil no disponible para monitoreo de sistema")
            return {}
        except Exception as e:
            logger.error(f"Error obteniendo recursos del sistema: {e}")
            return {}
    
    def get_average_resources(self):
        """Obtener promedio de uso de recursos"""
        return {
            'avg_cpu': np.mean(self.cpu_usage) if self.cpu_usage else 0,
            'avg_memory': np.mean(self.memory_usage) if self.memory_usage else 0,
            'max_cpu': np.max(self.cpu_usage) if self.cpu_usage else 0,
            'max_memory': np.max(self.memory_usage) if self.memory_usage else 0
        }
