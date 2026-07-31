import ollama
import time
import argparse
import sys


def list_available_models():
    """Récupère la liste des modèles installés localement via l'API Ollama."""
    try:
        response = ollama.list()
    except Exception as e:
        print(f"❌ Impossible de contacter l'API Ollama : {e}")
        print("   Vérifie qu'Ollama est bien lancé (commande `ollama serve`).")
        sys.exit(1)

    # La réponse peut être un objet ListResponse (nouvelles versions du client)
    # ou un simple dict (anciennes versions) -> on gère les deux cas.
    models = getattr(response, "models", None)
    if models is None:
        models = response.get("models", [])

    names = []
    for m in models:
        name = getattr(m, "model", None) or getattr(m, "name", None)
        if name is None and isinstance(m, dict):
            name = m.get("model") or m.get("name")
        if name:
            names.append(name)

    return names


def choose_model_interactively():
    """Affiche la liste des modèles installés et laisse l'utilisateur en choisir un."""
    models = list_available_models()

    if not models:
        print("⚠️  Aucun modèle trouvé localement. Utilise `ollama pull <modele>` pour en télécharger un.")
        sys.exit(1)

    print("\n📦 Modèles Ollama disponibles :\n")
    for i, name in enumerate(models, start=1):
        print(f"  {i}. {name}")

    while True:
        choice = input(f"\nChoisis un modèle (1-{len(models)}) : ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(models):
            return models[int(choice) - 1]
        print("❌ Choix invalide, réessaie.")


def run_benchmark(model: str, prompt: str, num_ctx: int = None, verbose: bool = True):
    """Lance un benchmark sur un modèle Ollama et retourne les métriques."""

    options = {}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx

    if verbose:
        print(f"\n{'='*60}")
        print(f"Benchmarking {model}" + (f" (num_ctx={num_ctx})" if num_ctx else ""))
        print(f"{'='*60}")

    start_total = time.time()
    stream = ollama.generate(model=model, prompt=prompt, stream=True, options=options)

    first_token_time = None
    ttft = None

    for chunk in stream:
        if first_token_time is None:
            first_token_time = time.time()
            ttft = first_token_time - start_total
            if verbose:
                print(f"⏱️  Time to First Token (TTFT) : {ttft:.2f} s")

        if chunk.get("done", False):
            eval_count = chunk.get("eval_count", 0)
            eval_duration = chunk.get("eval_duration", 0) / 1e9  # génération pure
            prompt_eval_count = chunk.get("prompt_eval_count", 0)
            prompt_eval_duration = chunk.get("prompt_eval_duration", 0) / 1e9
            total_duration = chunk.get("total_duration", 0) / 1e9
            load_duration = chunk.get("load_duration", 0) / 1e9

            tok_per_sec = eval_count / eval_duration if eval_duration > 0 else 0
            prompt_tok_per_sec = (
                prompt_eval_count / prompt_eval_duration if prompt_eval_duration > 0 else 0
            )

            results = {
                "model": model,
                "num_ctx": num_ctx,
                "ttft_s": round(ttft, 3) if ttft else None,
                "load_duration_s": round(load_duration, 3),
                "prompt_tokens": prompt_eval_count,
                "prompt_eval_s": round(prompt_eval_duration, 3),
                "prompt_tok_per_sec": round(prompt_tok_per_sec, 2),
                "generated_tokens": eval_count,
                "eval_duration_s": round(eval_duration, 3),
                "generation_tok_per_sec": round(tok_per_sec, 2),
                "total_duration_s": round(total_duration, 3),
            }

            if verbose:
                print(f"📥 Prompt   : {prompt_eval_count} tokens en {prompt_eval_duration:.2f}s "
                      f"({prompt_tok_per_sec:.2f} tok/s)")
                print(f"📝 Génération : {eval_count} tokens en {eval_duration:.2f}s "
                      f"({tok_per_sec:.2f} tok/s)")
                print(f"🚀 Vitesse de génération pure : {tok_per_sec:.2f} tok/s")
                print(f"⏱️  Chargement modèle : {load_duration:.2f}s")
                print(f"⏱️  Temps total (charge+prompt+gen) : {total_duration:.2f}s")

            return results

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark simple/multi-contexte pour Ollama")
    parser.add_argument(
        "--model",
        default=None,
        help="Nom du modèle Ollama (si omis, une liste des modèles installés sera proposée)",
    )
    parser.add_argument(
        "--prompt",
        default="Explique en détail le fonctionnement d'un moteur de voiture. "
                "Fais un texte long de maximum 1000 mots.",
        help="Prompt à utiliser pour le benchmark",
    )
    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=None,
        help="Liste de valeurs num_ctx à comparer, ex: --contexts 4096 16384 32768",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Affiche simplement la liste des modèles installés et quitte",
    )
    args = parser.parse_args()

    if args.list:
        models = list_available_models()
        print("\n📦 Modèles Ollama disponibles :\n")
        for name in models:
            print(f"  - {name}")
        sys.exit(0)

    # Si aucun modèle n'est précisé en ligne de commande, on propose un choix interactif
    model = args.model or choose_model_interactively()

    if args.contexts:
        # Mode comparatif : on lance le même prompt pour chaque taille de contexte
        all_results = []
        for ctx in args.contexts:
            res = run_benchmark(model, args.prompt, num_ctx=ctx)
            if res:
                all_results.append(res)

        print(f"\n{'='*60}")
        print("RÉCAPITULATIF COMPARATIF")
        print(f"{'='*60}")
        header = f"{'num_ctx':>8} | {'TTFT (s)':>9} | {'gen tok/s':>10} | {'prompt tok/s':>13} | {'total (s)':>10}"
        print(header)
        print("-" * len(header))
        for r in all_results:
            print(f"{r['num_ctx']:>8} | {r['ttft_s']:>9} | {r['generation_tok_per_sec']:>10} | "
                  f"{r['prompt_tok_per_sec']:>13} | {r['total_duration_s']:>10}")
    else:
        # Mode simple : un seul run, contexte par défaut du modèle
        run_benchmark(model, args.prompt)