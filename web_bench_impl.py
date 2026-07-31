import streamlit as st
import ollama
import time
import pandas as pd
import json
import os
from datetime import datetime

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Ollama Benchmark Pro",
    page_icon="🚀",
    layout="wide",
)

# --- NOUVELLE FONCTION : SAUVEGARDE DES RÉSULTATS ---
def save_results(all_results):
    """Sauvegarde les résultats dans un dossier 'results/' avec un timestamp."""
    save_dir = "results"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Génération d'un nom de fichier unique : benchmark_20231027_143005.json
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"benchmark_{timestamp}.json"
    filepath = os.path.join(save_dir, filename)

    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=4, ensure_ascii=False)
        return filepath
    except Exception as e:
        st.error(f"❌ Erreur lors de la sauvegarde : {e}")
        return None

# --- LOGIQUE MÉTIER ---
def list_available_models_safe():
    try:
        response = ollama.list()
        models = getattr(response, "models", None) or response.get("models", [])
        names = []
        for m in models:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if isinstance(m, dict):
                name = m.get("model") or m.get("name")
            if name: names.append(name)
        return names
    except Exception as e:
        st.error(f"❌ Erreur Ollama : {e}")
        return []

def run_benchmark_logic(model, prompt, num_ctx=None):
    options = {"num_ctx": num_ctx} if num_ctx else {}
    start_total = time.time()
    try:
        stream = ollama.generate(model=model, prompt=prompt, stream=True, options=options)
        first_token_time = None
        ttft = None

        for chunk in stream:
            if first_token_time is None:
                first_token_time = time.time()
                ttft = first_token_time - start_total

            if chunk.get("done", False):
                eval_count = chunk.get("eval_count", 0)
                eval_duration = chunk.get("eval_duration", 0) / 1e9
                prompt_eval_count = chunk.get("prompt_eval_count", 0)
                prompt_eval_duration = chunk.get("prompt_eval_duration", 0) / 1e9
                total_duration = chunk.get("total_duration", 0) / 1e9
                load_duration = chunk.get("load_duration", 0) / 1e9

                tok_per_sec = eval_count / eval_duration if eval_duration > 0 else 0
                prompt_tok_per_sec = (prompt_eval_count / prompt_eval_duration) if prompt_eval_duration > 0 else 0

                return {
                    "timestamp": datetime.now().isoformat(),
                    "model": model,
                    "num_ctx": num_ctx or "Default",
                    "ttft_s": round(ttft, 3) if ttft else 0,
                    "load_s": round(load_duration, 3),
                    "prompt_tokens": prompt_eval_count,
                    "prompt_tok_s": round(prompt_tok_per_sec, 2),
                    "gen_tokens": eval_count,
                    "gen_tok_s": round(tok_per_sec, 2),
                    "total_s": round(total_duration, 3)
                }

        return None
    except Exception as e:
        st.error(f"Erreur pendant le benchmark : {e}")
        return None

# --- INTERFACE UTILISATEUR (Streamlit) ---
st.title("🚀 Ollama Performance Benchmark")
st.caption("Mesurez et archivez les performances de vos modèles.")

with st.sidebar:
    st.header("⚙️ Configuration")
    models = list_available_models_safe()
    selected_model = st.selectbox("Choisir un modèle", models if models else ["Aucun modèle trouvé"])

    prompt_text = st.text_area("Prompt de test", value="Explique le fonctionnement d'un moteur.", height=150)

    st.subheader("📊 Mode Comparatif")
    ctx_input = st.text_input("Tailles de contexte (ex: 409 অত 8192)", placeholder="4096 8192")
    contexts = []
    if ctx_input:
        try:
            # Replace non-breaking space if present in user input
            clean_ctx = ctx_input.replace(' ', ' ')
            contexts = [int(x) for x in clean_ctx.split()]
        except ValueError:
            st.error("Format invalide.")

    run_btn = st.button("🚀 Lancer le Benchmark", type="primary", use_container_width=True)

# --- LOGIQUE D'EXÉCUTION ET SAUVEGARDE ---
if run_btn and selected_model != "Aucun modèle trouvé":
    all_results = []
    test_contexts = contexts if contexts else [None]

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, ctx in enumerate(test_contexts):
        status_text.info(f"⏳ Test en cours : {selected_model} (Context: {ctx if ctx else 'Default'})...")
        res = run_benchmark_logic(selected_model, prompt_text, num_ctx=ctx)
        if res:
            all_results.append(res)
        progress_bar.progress((i + 1) / len(test_contexts))

    status_text.success("✅ Benchmark terminé !")

    # --- SAUVEGARDE AUTOMATIQUE ---
    if all_results:
        saved_path = save_results(all_results)
        if saved_path:
            st.toast(f"💾 Résultat sauvegardé dans {saved_path}", icon="💾")
            st.success(f"📁 Fichier d'archive créé : `{saved_path}`")

    # --- AFFICHAGE DES RÉSULTATS ---
    if all_results:
        last_res = all_results[-1]
        st.divider()
        st.subheader(f"📈 Résultat : {selected_model}")

        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("TTFT", f"{last_res['ttft_s']}s")
        with col2: st.metric("Génération", f"{last_res['gen_tok_s']} tok/s")
        with col3: st.metric("Prompt", f"{last_res['prompt_tokens']} tokens")
        with col4: st.metric("Total", f"{last_res['total_s']}s")

        if len(all_results) > 1:
            st.subheader("⚖️ Comparaison des contextes")
            df = pd.DataFrame(all_results)
            display_df = df[["num_ctx", "ttft_s", "gen_tok_s", "prompt_tok_s", "total_s"]]
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        with st.expander("🔍 Voir les détails bruts"):
            st.json(last_res)
else:
    if selected_model == "Aucun modèle trouvé":
        st.info("Veuillez sélectionner un modèle dans la barre latérale pour commencer.")
    else:
        st.info("Prêt à tester. Cliquez sur le bouton pour lancer les calculs.")
