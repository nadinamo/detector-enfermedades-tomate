# Esta version supera a la original, ya que ademas de buscar entre enfermedades predefinidas en el diccionario knowledge.
# toma documentos PDF  descargados y puestos en la carpeta inta_docs/.

# app.py - HUGGING FACE COMPATIBLE VERSION
import gradio as gr
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from PIL import Image
import os

# Using pypdf instead of PyMuPDF for better compatibility
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠️ pypdf no disponible. Los PDFs no se cargarán.")

# ============================================
# FUNCIONES AUXILIARES
# ============================================
def extract_text_from_pdfs(folder="inta_docs/"):
    """Extrae texto de todos los PDFs en la carpeta indicada."""
    docs = []
    if not PDF_AVAILABLE:
        print("⚠️ Librería PDF no disponible. Se omite la carga de PDFs.")
        return docs
    
    if not os.path.exists(folder):
        print(f"⚠️ Carpeta {folder} no existe. Se omite la carga de PDFs.")
        return docs
    
    for filename in os.listdir(folder):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(folder, filename)
            text = ""
            try:
                reader = PdfReader(path)
                for page in reader.pages:
                    text += page.extract_text()
                docs.append({
                    "key": filename,
                    "content": text,
                    "info": None
                })
                print(f"✅ PDF cargado: {filename}")
            except Exception as e:
                print(f"⚠️ Error al leer {filename}: {str(e)}")
    return docs

# ============================================
# CLASE PRINCIPAL
# ============================================
class TomatoDiseaseDetector:
    def __init__(self):
        print("🔄 Cargando modelos... (puede tardar ~2 minutos la primera vez)")
        
        # Vision Model
        self.vision_model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
        self.processor = AutoImageProcessor.from_pretrained(self.vision_model_name)
        self.vision_model = AutoModelForImageClassification.from_pretrained(self.vision_model_name)
        
        # Text generation
        print("📦 Cargando modelo de texto ligero...")
        self.text_generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            max_length=512,
            device=-1
        )
        
        # Embeddings
        print("🔍 Cargando embedding model...")
        self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # Knowledge base
        self.knowledge_base = self.load_knowledge_base()
        
        # Agregar documentos PDF de inta_docs
        pdf_docs = extract_text_from_pdfs(folder="inta_docs/")
        if pdf_docs:
            self.knowledge_base.extend(pdf_docs)
            print(f"✅ {len(pdf_docs)} documentos PDF añadidos a la base de conocimiento")
        
        # Construir índice FAISS
        self.index, self.documents = self.build_faiss_index()
        
        print("✅ Modelos y base de conocimiento cargados con éxito")
    
    def load_knowledge_base(self):
        """Cargar documentos predefinidos de enfermedades de tomate"""
        knowledge = {
            "Tomato___Bacterial_spot": {
                "disease": "Mancha Bacteriana",
                "cause": "Bacteria Xanthomonas",
                "symptoms": "Manchas oscuras y acuosas en hojas, tallos y frutos",
                "treatment": "Aplicar fungicidas cúpricos (oxicloruro de cobre). Eliminar plantas muy afectadas.",
                "prevention": "Usar semillas certificadas. Evitar riego por aspersión. Espaciamiento adecuado entre plantas.",
                "region": "Común en zonas húmedas del Litoral argentino durante verano"
            },
            "Tomato___Early_blight": {
                "disease": "Tizón Temprano",
                "cause": "Hongo Alternaria solani",
                "symptoms": "Manchas concéntricas ('ojo de buey') en hojas más viejas",
                "treatment": "Fungicidas: mancozeb, clorotalonil o azoxistrobina. Podar hojas afectadas.",
                "prevention": "Mulching para evitar salpicaduras. Rotación de cultivos. Riego por goteo.",
                "region": "Prevalente en NOA (Salta, Tucumán) durante primavera-verano"
            },
            "Tomato___Late_blight": {
                "disease": "Tizón Tardío",
                "cause": "Oomiceto Phytophthora infestans",
                "symptoms": "Manchas irregulares verde oscuro que se tornan marrones. Altamente destructivo.",
                "treatment": "URGENTE: Fungicidas sistémicos (metalaxil + mancozeb). Acción rápida es crucial.",
                "prevention": "Monitoreo climático (alerta con lluvia + 18-25°C). Variedades resistentes.",
                "region": "Riesgo alto en zonas templadas con lluvias frecuentes (Buenos Aires, Santa Fe)"
            },
            "Tomato___Leaf_Mold": {
                "disease": "Moho Foliar",
                "cause": "Hongo Passalora fulva (antes Cladosporium)",
                "symptoms": "Manchas amarillas en haz, moho gris-púrpura en envés",
                "treatment": "Mejorar ventilación. Fungicidas específicos (azoxistrobina, difenoconazol).",
                "prevention": "Control de humedad en invernaderos (<85%). Variedades resistentes.",
                "region": "Problema frecuente en invernaderos de Mendoza y Buenos Aires"
            },
            "Tomato___Septoria_leaf_spot": {
                "disease": "Septoriosis",
                "cause": "Hongo Septoria lycopersici",
                "symptoms": "Pequeñas manchas circulares con centro gris y puntos negros (picnidios)",
                "treatment": "Fungicidas protectantes (cobre, clorotalonil) cada 7-10 días.",
                "prevention": "Eliminar restos vegetales. Evitar mojar follaje. Rotación de 2-3 años.",
                "region": "Común en toda Argentina con condiciones húmedas"
            },
            "Tomato___Spider_mites Two-spotted_spider_mite": {
                "disease": "Arañuela Roja",
                "cause": "Ácaro Tetranychus urticae",
                "symptoms": "Punteado amarillento en hojas, telarañas finas, hojas secas",
                "treatment": "Acaricidas específicos (abamectina, spiromesifen). Jabón potásico para infestaciones leves.",
                "prevention": "Riego adecuado (ácaros prefieren sequía). Control biológico con Phytoseiulus.",
                "region": "Problema en verano seco, especialmente en Cuyo y NOA"
            },
            "Tomato___Target_Spot": {
                "disease": "Mancha Anillada",
                "cause": "Hongo Corynespora cassiicola",
                "symptoms": "Manchas circulares con anillos concéntricos, similar a tizón temprano",
                "treatment": "Fungicidas: azoxistrobina, tebuconazol. Rotar principios activos.",
                "prevention": "Ventilación adecuada. Evitar exceso de humedad. Nutrición balanceada.",
                "region": "Emergente en invernaderos del centro y norte del país"
            },
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
                "disease": "Virus de la Cuchara (TYLCV)",
                "cause": "Begomovirus transmitido por mosca blanca",
                "symptoms": "Hojas amarillas, bordes enrollados hacia arriba, enanismo",
                "treatment": "NO HAY CURA. Eliminar plantas afectadas inmediatamente.",
                "prevention": "Control riguroso de mosca blanca (Bemisia tabaci). Mallas antiáfidos en invernaderos. Variedades resistentes.",
                "region": "Presente en NOA, posible expansión con cambio climático"
            },
            "Tomato___Tomato_mosaic_virus": {
                "disease": "Virus del Mosaico del Tomate (ToMV)",
                "cause": "Tobamovirus (muy estable, transmisión mecánica)",
                "symptoms": "Mosaico verde claro/oscuro en hojas, deformación de frutos",
                "treatment": "NO HAY CURA. Eliminar plantas. Desinfectar herramientas (lejía 10%).",
                "prevention": "Usar semillas certificadas. Desinfectar manos y herramientas. Evitar fumar cerca (virus en tabaco).",
                "region": "Puede aparecer en cualquier zona productora"
            },
            "Tomato___healthy": {
                "disease": "Planta Sana",
                "cause": "No se detectaron patógenos",
                "symptoms": "Follaje verde uniforme, sin manchas ni deformaciones",
                "treatment": "Continuar con manejo preventivo. Monitoreo regular.",
                "prevention": "Mantener buenas prácticas: riego adecuado, nutrición balanceada, control preventivo.",
                "region": "¡Excelente! Mantener estas condiciones"
            }
        }
        
        docs = []
        for disease_key, info in knowledge.items():
            doc_text = f"""
ENFERMEDAD: {info['disease']}
AGENTE CAUSAL: {info['cause']}

SÍNTOMAS: {info['symptoms']}

TRATAMIENTO: {info['treatment']}

PREVENCIÓN: {info['prevention']}

CONTEXTO ARGENTINA: {info['region']}
            """.strip()
            docs.append({
                "key": disease_key,
                "disease_name": info['disease'],
                "content": doc_text,
                "info": info
            })
        return docs
    
    def build_faiss_index(self):
        """Build FAISS index for semantic search"""
        documents_text = [doc["content"] for doc in self.knowledge_base]
        embeddings = self.embedding_model.encode(documents_text, show_progress_bar=False)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        return index, documents_text
    
    def classify_image(self, image):
        """Classify disease in image"""
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.vision_model(**inputs)
        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        predicted_label = self.vision_model.config.id2label[predicted_class_idx]
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence = probabilities[predicted_class_idx].item()
        top3_prob, top3_idx = torch.topk(probabilities, 3)
        top3_predictions = [(self.vision_model.config.id2label[idx.item()], prob.item())
                            for idx, prob in zip(top3_idx, top3_prob)]
        return predicted_label, confidence, top3_predictions
    
    def retrieve_context(self, disease_key, top_k=5):
        """Retrieve context using RAG (predefined + PDFs)"""
        # 1. Exact match
        matching_docs = [doc for doc in self.knowledge_base
                         if "disease_name" in doc and doc["disease_name"].lower() == disease_key.lower()]
        if matching_docs:
            content = "\n\n".join([doc["content"] for doc in matching_docs])
            return content, matching_docs[0].get("info", None), "exact_match"
        
        # 2. Semantic search FAISS - Buscar en TODOS los documentos
        query_embedding = self.embedding_model.encode([disease_key], show_progress_bar=False)
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        retrieved_docs = [self.knowledge_base[idx] for idx in indices[0]]
        
        # Incluir información de similitud
        combined_content = ""
        for i, (doc, dist) in enumerate(zip(retrieved_docs, distances[0])):
            similarity = 1 / (1 + dist)  # Convertir distancia a similitud
            source = doc.get("key", "Desconocido")
            combined_content += f"\n\n### Documento {i+1}: {source} (Similitud: {similarity:.2%})\n\n{doc['content']}\n\n---"
        
        return combined_content, None, "semantic_search"
    
    def diagnose(self, image):
        if image is None:
            return None
        disease_key, confidence, top3 = self.classify_image(image)
        context, disease_info, search_type = self.retrieve_context(disease_key)
        return {
            "disease_key": disease_key,
            "confidence": confidence,
            "top3": top3,
            "context": context,
            "info": disease_info,
            "search_type": search_type
        }

# ============================================
# GRADIO INTERFACE
# ============================================
print("🚀 Inicializando detector de enfermedades de tomate...")
detector = TomatoDiseaseDetector()
print("✅ Listo para diagnosticar")

def process_image(image):
    if image is None:
        return "⚠️ Por favor, sube una imagen de una hoja de tomate"
    try:
        result = detector.diagnose(image)
        if result is None:
            return "❌ Error al procesar la imagen"
        info = result["info"]
        confidence = result["confidence"]
        search_type = result.get("search_type", "unknown")
        
        top3_text = "\n".join([
            f"   {i+1}. {name.replace('Tomato___','').replace('_',' ')}: {prob:.1%}"
            for i, (name, prob) in enumerate(result["top3"])
        ])
        
        # Mostrar información de búsqueda
        search_info = f"**Tipo de búsqueda:** {'Coincidencia exacta' if search_type == 'exact_match' else 'Búsqueda semántica (RAG)'}"
        
        if info:
            confidence_emoji = "🟢" if confidence > 0.8 else "🟡" if confidence > 0.6 else "🔴"
            response = f"""
## 🔬 Diagnóstico Automático

### {confidence_emoji} Enfermedad Detectada: **{info['disease']}**
**Confianza del modelo:** {confidence:.1%}

**Predicciones principales:**
{top3_text}

{search_info}

---

## 🦠 Información de la Enfermedad

{result['context']}
"""
        else:
            response = f"""
## 🔬 Resultado del Análisis

**Clasificación del modelo:** {result['disease_key']}  
**Confianza:** {confidence:.1%}

**Predicciones principales:**
{top3_text}

{search_info}

---

## 📚 Información recuperada (RAG - incluye PDFs):

{result['context']}

⚠️ **Nota:** El modelo clasificó la imagen como una enfermedad conocida, pero la búsqueda semántica también incluye documentos adicionales de los PDFs cargados.
"""
        return response
    except Exception as e:
        return f"❌ Error al procesar la imagen: {str(e)}"

with gr.Blocks(theme=gr.themes.Soft(), title="Detector de Enfermedades en Tomate") as demo:
    gr.Markdown("# 🌱 Sistema de Diagnóstico de Enfermedades en Tomate")
    gr.Markdown("### Desarrollado con IA para agricultura argentina")
    
    # Mostrar info de documentos cargados
    num_docs = len(detector.knowledge_base)
    pdf_count = sum(1 for doc in detector.knowledge_base if not doc.get("info"))
    gr.Markdown(f"**Base de conocimiento:** {num_docs} documentos totales ({num_docs - pdf_count} enfermedades predefinidas + {pdf_count} documentos PDF)")
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="📸 Sube una foto de la hoja de tomate", height=400)
            submit_btn = gr.Button("🔬 Analizar Imagen", variant="primary", size="lg")
        with gr.Column(scale=2):
            output = gr.Markdown(label="📋 Diagnóstico", value="👈 Sube una imagen para comenzar el análisis")
    
    submit_btn.click(fn=process_image, inputs=image_input, outputs=output)
    
    gr.Markdown("""
    ---
    **Nota:** Este sistema utiliza inteligencia artificial para detectar enfermedades comunes en plantas de tomate.
    Los resultados son orientativos y se recomienda confirmar con un agrónomo profesional.
    
    **🔍 Sistema RAG:** La búsqueda semántica incluye tanto la base de enfermedades predefinidas como documentos PDF adicionales cargados en `inta_docs/`.
    """)

if __name__ == "__main__":
    demo.launch()