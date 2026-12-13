# Análisis exploratorio y modelado predictivo de la intención de compra en plataformas de comercio electrónico mediante técnicas de ciencia de datos

**Proyecto de investigación — Ciencia de Datos e IA Aplicada**  
**Responsable de la organización del repositorio:** Nolberto García Valdez  
**Datos:** [Online Shoppers Purchasing Intention — UCI Machine Learning Repository](https://doi.org/10.24432/C5F88Q)

Este repositorio independiente reúne la preparación, la exploración y la comparación predictiva desarrolladas durante las Unidades I y II. La Unidad III (interpretabilidad, artículo y tablero) se incorpora solo conforme cada archivo y ejecución se verifique. No debe confundirse el análisis exploratorio con una validación de despliegue en producción.

## Artículo científico final

- [ARTICULO FINAL.docx](ARTICULO%20FINAL.docx): manuscrito final revisado de los autores, incluida la ficha de equidad, las consideraciones éticas y la declaración de IA.
- Versión reproducible [v2.0.0](https://github.com/nolbertogarcia1799-svg/articulo-online-shoppers/releases/tag/v2.0.0), archivada en Zenodo: [10.5281/zenodo.25139674](https://doi.org/10.5281/zenodo.25139674). El Word de la rama `main` incorpora el DOI de la versión archivada.

## Organización

| Ruta | Contenido |
|---|---|
| `data/raw/` | CSV público original de UCI, sin modificación |
| `data/processed/` | Dataset derivado mediante el script de preparación |
| `docs/` | Diccionario y documentación |
| `scripts/` | Preparación reproducible en R y documentación en Python |
| `reports/` | Fuente Quarto y HTML generado de la Unidad I |
| `notebooks/` | Cuaderno de comparación y redes neuronales (Unidad II) |
| `figures/` | Gráficos y figuras para el artículo cuando se publiquen |
| `dashboard/` | Aplicación Streamlit cuando esté verificada |

## Procedencia y reproducibilidad

Los datos utilizados corresponden al repositorio UCI (12 330 sesiones, 18 columnas originales). La respuesta `Revenue` indica la conversión en compra. El dataset procesado añade características derivadas; no reemplaza al original.

Los archivos de las Unidades I y II se copiaron del [repositorio académico anterior](https://github.com/nolbertogarcia1799-svg/big-data-upeu/tree/main/unidad1-online-shoppers). **No se borraron ni modificaron los originales.** En el nuevo repositorio, las rutas del cuaderno se actualizaron para utilizar estos archivos locales.

Para regenerar los archivos de la Unidad I desde la raíz del repositorio:

```bash
Rscript scripts/01_preparacion.R
python scripts/02_generar_diccionario.py
quarto render reports/reporte_unidad_1.qmd --to html
```

El cuaderno `notebooks/S56_red_con_mis_datos.ipynb` se puede abrir en Google Colab. Los resultados históricos del informe proceden de ejecuciones anteriores y el cuaderno debe volver a ejecutarse antes de afirmar su reproducción.

## Estado de publicación

- **Unidad I:** CSV original y curado, diccionario, script y Quarto disponibles.
- **Unidad II:** modelos clásicos y red neuronal reestimados en Python 3.12.16; resultados verificados en `results_u3/`.
- **Unidad III:** TreeSHAP, LIME formal, contrafactual, validación cruzada y tablero probado localmente. Pendiente la URL pública de Streamlit.
- **Zenodo:** integración activa; DOI de v2.0.0: [10.5281/zenodo.25139674](https://doi.org/10.5281/zenodo.25139674). DOI de todas las versiones: [10.5281/zenodo.24884665](https://doi.org/10.5281/zenodo.24884665).

**Precaución:** `PageValues` se excluyó del modelo principal de la Unidad II por el riesgo de disponer de información próxima al desenlace. Los resultados corresponden a un dataset observacional y no prueban causalidad.

## Cómo citar los datos

Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository. <https://doi.org/10.24432/C5F88Q>

## Licencias y atribución

- **Código original del proyecto:** [MIT](LICENSE). La licencia permite reutilizar el código, con conservación del aviso de derechos y de la licencia.
- **Datos originales de UCI:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); deben conservarse la atribución y las condiciones de la fuente.
- **Manuscrito científico y material de terceros:** la licencia MIT no se extiende al artículo ni a obras ajenas; conservan sus respectivos derechos.

## Unidad III — reproducción

Responsable del repositorio: Nolberto Garcia Valdez. Semilla: 2026. Python 3.12.16.

```bash
python -m pip install -r requirements.txt
python analysis_u3.py
python neural.py
quarto render articulo_unidad_III.qmd --to html
streamlit run dashboard/app.py
```

El cuaderno `notebooks/Taller_Avance_Unidad_III_con_mis_datos.ipynb` ejecuta los scripts anteriores. Las salidas verificadas de la ejecución por scripts están en `results_u3/`; no se declara una ejecución interactiva del wrapper ni un render de Quarto que no se haya realizado. LightGBM: AUC 0,7868, AP 0,3753; umbral elegido por F2 fuera de fold: 0,09; sensibilidad 0,9329, 32 falsos negativos y 1442 falsos positivos. Red regularizada 32–16: AUC 0,7545. El tablero pasó pruebas locales automatizadas con umbrales 0,09 y 0,50.

Datos originales: Sakar, C., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. Licencia CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.

La [versión v1.0.0](https://github.com/nolbertogarcia1799-svg/articulo-online-shoppers/releases/tag/v1.0.0) fue publicada tras activar la integración con Zenodo. DOI histórico de v1.0.0: https://doi.org/10.5281/zenodo.24884666. La versión v2.0.0 está archivada con DOI https://doi.org/10.5281/zenodo.25139674. El tablero requiere despliegue en Streamlit Community Cloud.
