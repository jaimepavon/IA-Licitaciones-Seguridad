import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
import xml.etree.ElementTree as ET
import csv
import time
import json
import io
import re
from pypdf import PdfReader

# --- CONFIGURACIÓN ---
API_KEY = "AIzaSyAGkGDfuFDIm-qC6eb8KaxhuCiMALAPFoo"  # <--- ⚠️ VUELVE A PEGAR TU CLAVE AQUÍ
genai.configure(api_key=API_KEY)

# --- AUTO-DETECCIÓN DE MODELO ---
print("🤖 Configurando IA...")
nombre_modelo = ""

try:
    # Preguntamos a la API qué modelos están disponibles para tu clave
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            nombre_modelo = m.name
            print(f"   Modelo encontrado: {nombre_modelo}")
            # Preferimos uno que sea 'flash' o 'pro' si hay varios
            if 'flash' in nombre_modelo or 'pro' in nombre_modelo:
                break
    
    if not nombre_modelo:
        print("❌ CRÍTICO: Tu API Key es válida, pero no tiene acceso a modelos generativos.")
        exit()
        
    print(f"✅ Usando modelo: {nombre_modelo}")
    model = genai.GenerativeModel(nombre_modelo)

except Exception as e:
    print(f"❌ Error listando modelos: {e}")
    # Fallback de emergencia
    model = genai.GenerativeModel('gemini-1.5-flash')

# --- CONFIGURACIÓN SALIDA ---
ARCHIVO_SALIDA = "dataset_validado_fase1.csv"

# --- FUNCIONES ---
def limpiar_json(texto_sucio):
    try:
        match = re.search(r'\{.*\}', texto_sucio, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return None
    except:
        return None

def extraer_texto_pdf(url_pdf):
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url_pdf, headers=headers, timeout=15)
        if response.status_code == 200:
            f = io.BytesIO(response.content)
            reader = PdfReader(f)
            texto_completo = ""
            for page in reader.pages[:10]: 
                texto_completo += page.extract_text() + "\n"
            return texto_completo
    except:
        return None

def obtener_url_pdf(url_html):
    try:
        response = requests.get(url_html, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')
        pdf_link = soup.find('a', href=lambda href: href and href.endswith('.pdf'))
        if not pdf_link:
             pdf_link = soup.find('li', class_='puntoPDF')
             if pdf_link: pdf_link = pdf_link.find('a')
        if pdf_link:
            url_final = pdf_link['href']
            return "https://www.boe.es" + url_final if not url_final.startswith('http') else url_final
    except:
        pass
    return None

# --- BUCLE PRINCIPAL ---
print("\n🚀 INICIANDO ANÁLISIS INTELIGENTE (AUTO-CONFIGURADO)")
print("-----------------------------------------------------")

with open(ARCHIVO_SALIDA, mode='w', newline='', encoding='utf-8-sig') as file:
    writer = csv.writer(file, delimiter=';')
    writer.writerow(["Título", "Beneficiarios", "CNAE", "Gastos", "Cuantía", "Estado"])

    try:
        rss = requests.get("https://www.boe.es/rss/canal.php?c=ayudas").content
        items = ET.fromstring(rss).findall('.//item')[:5]

        for i, item in enumerate(items):
            titulo = item.find('title').text
            link_web = item.find('link').text
            print(f"\n🔍 [{i+1}/5] {titulo[:40]}...")
            
            url_pdf = obtener_url_pdf(link_web)
            
            if url_pdf:
                texto = extraer_texto_pdf(url_pdf)
                if texto and len(texto) > 100:
                    prompt = f"""
                    Analiza este texto legal del BOE. Responde SOLO con un JSON.
                    {{
                        "beneficiarios": "resumen breve",
                        "cnaes": "códigos o sectores",
                        "gastos": "conceptos subvencionables",
                        "cuantia": "importe máximo"
                    }}
                    TEXTO: {texto[:8000]}
                    """
                    try:
                        res = model.generate_content(prompt)
                        datos = limpiar_json(res.text)
                        
                        if datos:
                            writer.writerow([titulo, datos.get('beneficiarios'), datos.get('cnaes'), datos.get('gastos'), datos.get('cuantia'), "✅ OK"])
                            print(f"    ✅ EXTRAÍDO: {datos.get('beneficiarios')[:50]}...")
                        else:
                            print(f"    ⚠️ IA respondió sin formato JSON.")
                    except Exception as e:
                        print(f"    🛑 Error Generación: {e}")
                else:
                     print("    ⚠️ PDF vacío.")
            else:
                print("    ⚠️ No hay PDF.")
            time.sleep(2)

    except Exception as e:
        print(f"❌ Error conexión: {e}")

print(f"\n📁 Archivo listo: {ARCHIVO_SALIDA}")