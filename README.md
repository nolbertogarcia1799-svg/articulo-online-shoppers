# Análisis exploratorio y modelado predictivo de la intención de compra en plataformas de comercio electrónico mediante técnicas de ciencia de datos

**Proyecto de investigación — Ciencia de Datos e IA Aplicada**  
**Responsable de la organización del repositorio:** Nolberto García Valdez  
**Datos:** [Online Shoppers Purchasing Intention — UCI Machine Learning Repository](https://doi.org/10.24432/C5F88Q)

Este repositorio independiente reúne la preparación, la exploración y la comparación predictiva desarrolladas durante las Unidades I y II. La Unidad III (interpretabilidad, artículo y tablero) se incorpora solo conforme cada archivo y ejecución se verifique. No debe confundirse el análisis exploratorio con una validación de despliegue en producción.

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
- **Unidad II:** cuaderno fuente de redes neuronales disponible; ejecución independiente de Colab aún por comprobar.
- **Unidad III:** SHAP, LIME formal, contrafactual, tablero público y DOI de Zenodo **no están todavía verificados en este repositorio**.
- **Zenodo:** pendiente de activar la integración y emitir un DOI propio. No debe utilizarse el DOI de UCI como DOI del presente proyecto.

**Precaución:** `PageValues` se excluyó del modelo principal de la Unidad II por el riesgo de disponer de información próxima al desenlace. Los resultados corresponden a un dataset observacional y no prueban causalidad.

## Cómo citar los datos

Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository. <https://doi.org/10.24432/C5F88Q>

## Licencias y atribución

El acceso público a los datos no altera las condiciones de atribución de la fuente. La licencia para el código propio puede especificarse antes de emitir una versión citable en Zenodo.
