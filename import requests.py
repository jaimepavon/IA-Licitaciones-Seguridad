import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
import csv
import time
import json
import io
import re
from pypdf import PdfReader

# --- CONFIGURACIÓN ---
# Asegúrate de usar tu clave de API válida
API_KEY = "AIzaSy..." 
genai.configure(api_key=API_KEY)

# Selección de modelo (Flash es ideal por su velocidad y gran ventana de contexto)
model = genai.GenerativeModel('gemini-1.5-flash')

def extraer_texto_pdf(url):
    """Descarga un PDF y extrae el texto plano."""
    try:
        response = requests.get(url, timeout=15)
        with io.BytesIO(response.content) as f:
            reader = PdfReader(f)
            texto = ""
            # Leemos las primeras 15 páginas (suele estar ahí lo importante)
            for i in range(min(len(reader.pages), 15)):
                texto += reader.pages[i].extract_text()
            return texto
    except Exception as e:
        print(f"    Error PDF: {e}")
        return None

def limpiar_json(texto_ia):
    """Limpia la respuesta de la IA para asegurar que sea un JSON puro."""
    try:
        match = re.search(r"\{.*\}", texto_ia, re.DOTALL)
        if match:
            return json.loads(match.group())
        return None
    except:
        return None

# --- ESTRUCTURA DEL DATASET ---
ARCHIVO_DATASET = "dataset_licitaciones_seguridad.csv"

def procesar_licitaciones(urls_pdf):
    with open(ARCHIVO_DATASET, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Cabecera si el archivo es nuevo
        # writer.writerow(["titulo", "presupuesto", "vigilantes", "horas", "solvencia_minima", "ubicacion", "es_viable"])

        for url in urls_pdf:
            print(f"🔍 Analizando: {url}")
            texto = extraer_texto_pdf(url)
            
            if texto and len(texto) > 200:
                # PROMPT ESPECÍFICO PARA CONVERTIR A DATASET NUMÉRICO
                prompt = f"""
                Analiza este pliego de prescripciones técnicas y cláusulas administrativas de seguridad.
                Extrae los datos necesarios para un modelo de Machine Learning.
                Responde ÚNICAMENTE con un objeto JSON con este formato:
                {{
                    "presupuesto_base": float (solo número),
                    "num_vigilantes": int (total de efectivos),
                    "horas_totales": int (suma de horas anuales),
                    "solvencia_tecnica_eur": float (facturación mínima exigida en seguridad),
                    "ubicacion_codigo": int (1: Madrid, 2: Barcelona, 3: Resto España, 4: Islas),
                    "complejidad_riesgo": int (de 1 a 5)
                }}
                Si un dato no aparece, pon 0.
                TEXTO: {texto[:10000]} 
                """
                
                try:
                    res = model.generate_content(prompt)
                    datos = limpiar_json(res.text)
                    
                    if datos:
                        # Aquí guardamos los datos ya listos para la Red Neuronal
                        writer.writerow([
                            url, 
                            datos.get('presupuesto_base'), 
                            datos.get('num_vigilantes'), 
                            datos.get('horas_totales'), 
                            datos.get('solvencia_tecnica_eur'), 
                            datos.get('ubicacion_codigo'),
                            datos.get('complejidad_riesgo')
                        ])
                        print(f"    ✅ Datos extraídos y guardados.")
                    else:
                        print(f"    ⚠️ IA no devolvió JSON válido.")
                except Exception as e:
                    print(f"    🛑 Error IA: {e}")
            
            time.sleep(2) # Respetar límites de API

# Ejemplo de ejecución con una lista de URLs (aquí pondrías los links que saque tu scraper)
lista_licitaciones = ["https://ejemplo.es/pliego1.pdf"]
# procesar_licitaciones(lista_licitaciones)