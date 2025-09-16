# Sistema de Reconocimiento Facial ASPERSAX - Versión Mejorada

## Descripción
Sistema avanzado de reconocimiento facial con múltiples algoritmos de detección, métricas de rendimiento en tiempo real y interfaz de usuario mejorada.

## Características Principales

### ✨ Mejoras Implementadas
- **Configuración Centralizada**: Eliminación de rutas hardcodeadas
- **Manejo Robusto de Errores**: Validaciones y recuperación automática
- **Múltiples Algoritmos de Detección**: Haar Cascade, LBP, y modo Ensemble
- **Preprocesamiento Avanzado**: Normalización de histograma y filtros de ruido
- **Métricas en Tiempo Real**: FPS, precisión, confianza y uso de recursos
- **Interfaz Interactiva**: Controles dinámicos durante la ejecución
- **Sistema de Logging**: Registro detallado de eventos y errores

### 🎯 Funcionalidades
1. **Captura de Imágenes**: Recolección automática de datos de entrenamiento
2. **Entrenamiento del Modelo**: Procesamiento optimizado con EigenFaces
3. **Reconocimiento en Tiempo Real**: Detección y reconocimiento simultáneo
4. **Sistema Completo**: Aplicación unificada con todas las funciones

## Estructura del Proyecto

```
reconocimientofacial1/
├── config.py                    # Configuración centralizada
├── utils.py                     # Utilidades y funciones auxiliares
├── detector_avanzado.py         # Detector multi-algoritmo
├── metricas_rendimiento.py      # Sistema de métricas
├── captura_mejorada.py          # Captura de imágenes mejorada
├── entrenamiento_mejorado.py    # Entrenamiento optimizado
├── reconocimiento_mejorado.py   # Reconocimiento avanzado
├── sistema_completo.py          # Aplicación principal unificada
├── Data/                        # Datos de entrenamiento (por persona)
├── models/                      # Modelos entrenados
└── README.md                    # Este archivo
```

## Instalación y Configuración

### Requisitos
- Python 3.7+
- OpenCV 4.0+
- NumPy
- imutils
- psutil (opcional, para métricas de sistema)

### Instalación de Dependencias
```bash
pip install opencv-python opencv-contrib-python numpy imutils psutil
```

## Uso del Sistema

### 1. Captura de Imágenes de Entrenamiento
```bash
python captura_mejorada.py
```
- Ingrese el nombre de la persona
- El sistema capturará automáticamente 350 imágenes
- Presione 'q' para salir antes de completar

### 2. Entrenamiento del Modelo
```bash
python entrenamiento_mejorado.py
```
- El sistema cargará automáticamente todas las personas en `/Data`
- Mostrará un resumen antes del entrenamiento
- Guardará el modelo en `/models`

### 3. Reconocimiento Facial
```bash
python reconocimiento_mejorado.py
```
O para la versión completa con todas las funciones:
```bash
python sistema_completo.py
```

## Controles Interactivos

### Durante el Reconocimiento
- **'q'**: Salir del sistema
- **'+/-'**: Ajustar umbral de confianza
- **'h'**: Usar detector Haar Cascade
- **'l'**: Usar detector LBP
- **'e'**: Usar modo Ensemble (múltiples detectores)
- **'m'**: Mostrar/ocultar métricas detalladas
- **'s'**: Guardar reporte de rendimiento
- **'r'**: Reiniciar métricas

## Configuración Avanzada

### Archivo `config.py`
Modifique los siguientes parámetros según sus necesidades:

```python
# Configuración de cámara
CAMERA_INDEX = 1                 # Índice de cámara principal
BACKUP_CAMERA_INDEX = 0          # Cámara de respaldo

# Configuración de reconocimiento
CONFIDENCE_THRESHOLD = 8000      # Umbral de confianza
FACE_SIZE = (160, 160)          # Tamaño de rostros procesados
MAX_TRAINING_IMAGES = 350        # Imágenes por persona

# Configuración de detección
SCALE_FACTOR = 1.3              # Factor de escala para detección
MIN_NEIGHBORS = 5               # Mínimos vecinos para validación
```

## Métricas y Rendimiento

### Métricas Disponibles
- **FPS**: Frames por segundo (actual y promedio)
- **Tiempo de Detección**: Tiempo promedio de detección de rostros
- **Tiempo de Reconocimiento**: Tiempo promedio de reconocimiento
- **Precisión**: Porcentaje de reconocimientos exitosos
- **Confianza**: Valores de confianza promedio, mínimo y máximo
- **Uso de Recursos**: CPU y memoria (si psutil está instalado)

### Reportes
Los reportes se guardan automáticamente en formato JSON en la carpeta `/models` con timestamp.

## Solución de Problemas

### Problemas Comunes

1. **Error: "No se pudo abrir la cámara"**
   - Verifique que la cámara esté conectada
   - Cambie `CAMERA_INDEX` en `config.py`
   - Pruebe con `BACKUP_CAMERA_INDEX = 0`

2. **Error: "Modelo no encontrado"**
   - Ejecute primero `entrenamiento_mejorado.py`
   - Verifique que existan datos en la carpeta `/Data`

3. **Baja precisión de reconocimiento**
   - Aumente el número de imágenes de entrenamiento
   - Mejore la iluminación durante la captura
   - Ajuste el umbral de confianza con '+/-'

4. **Rendimiento lento**
   - Use detector LBP ('l') para mayor velocidad
   - Reduzca `CAPTURE_WIDTH` en config.py
   - Cierre otras aplicaciones que usen la cámara

### Logs y Depuración
Los logs se muestran en consola con timestamps. Para mayor detalle, cambie el nivel de logging en cada archivo:
```python
logging.basicConfig(level=logging.DEBUG)
```

## Comparación con Versión Original

| Característica | Original | Mejorado |
|----------------|----------|----------|
| Rutas | Hardcodeadas | Configurables |
| Manejo de Errores | Básico | Robusto |
| Detectores | Solo Haar | Múltiples |
| Métricas | Ninguna | Completas |
| Interfaz | Básica | Interactiva |
| Preprocesamiento | Mínimo | Avanzado |
| Logging | Ninguno | Detallado |
| Configuración | Fija | Dinámica |

## Contribuciones y Mejoras Futuras

### Posibles Mejoras
- Integración con detectores DNN (MTCNN, RetinaFace)
- Soporte para múltiples modelos de reconocimiento
- Base de datos para gestión de personas
- API REST para integración con otros sistemas
- Interfaz gráfica con Tkinter o PyQt

## Licencia
Este proyecto es una mejora del sistema original de reconocimiento facial desarrollado para ASPERSAX.

## Contacto
Para soporte técnico o consultas sobre el sistema, consulte la documentación o logs del sistema.
