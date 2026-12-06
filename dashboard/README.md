# Tablero de Unidad III
Autor: Nolberto Garcia Valdez.

Modelo LightGBM reestimado con 9 247 sesiones de entrenamiento, semilla 2026. El tablero muestra la prueba reservada y permite explorar umbrales, importancia SHAP y un escenario individual. Prueba local automatizada: sin excepciones; con 0,09 sensibilidad 93,3 % y 1442 falsas alarmas; con 0,50 sensibilidad 10,3 % y 53 falsas alarmas.

Ejecutar `streamlit run dashboard/app.py` desde la raíz. Para despliegue, usar Python 3.12 y este archivo como entrada. El enlace público se registra después de verificar el despliegue en Streamlit Community Cloud. No usar en operación real.
